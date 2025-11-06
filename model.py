"""
GNN-Transformer Hybrid Model for Fall Detection
- Graph Neural Network for sensor spatial relationships (learnable adjacency)
- Transformer for temporal sequence modeling
- Lightweight: ~1.3M parameters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GraphConvolution(nn.Module):
    """Graph Convolution Layer for sensor relationships"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)
    
    def forward(self, x, adj):
        """
        Args:
            x: (batch, num_nodes, in_features)
            adj: (num_nodes, num_nodes) normalized adjacency
        
        Returns:
            output: (batch, num_nodes, out_features)
        """
        support = torch.matmul(x, self.weight)  # (batch, num_nodes, out_features)
        output = torch.einsum('ij,bjk->bik', adj, support)  # Apply graph structure
        return output


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding for Transformer"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class SpatioTemporalGNNTransformer(nn.Module):
    """
    Novel GNN-Transformer hybrid for fall detection
    
    Architecture:
    1. Per-timestep GNN (learns sensor relationships)
    2. Temporal CNN (extracts temporal patterns)
    3. Fusion (combines spatial + temporal features)
    4. Transformer (models long-range dependencies)
    5. Classification head
    """
    
    def __init__(self,
                 num_nodes=9,           # 9 sensor axes
                 num_timesteps=500,     # Window size
                 gnn_hidden=64,         # GNN output dim
                 transformer_dim=128,   # Transformer dim
                 num_heads=4,
                 num_layers=4,
                 dropout=0.3):
        
        super().__init__()
        
        self.num_nodes = num_nodes
        self.num_timesteps = num_timesteps
        self.gnn_hidden = gnn_hidden
        self.transformer_dim = transformer_dim
        
        # === 1. LEARNABLE ADJACENCY MATRIX ===
        # 9x9 matrix for inter-sensor dependencies
        self.adjacency = nn.Parameter(torch.randn(num_nodes, num_nodes))
        
        # === 2. GRAPH CONVOLUTION LAYERS ===
        self.graph_conv1 = GraphConvolution(1, gnn_hidden)  # Each timestep has 1 feature initially
        self.graph_conv2 = GraphConvolution(gnn_hidden, gnn_hidden)
        
        # === 3. TEMPORAL CONVOLUTION LAYERS ===
        self.temp_conv1 = nn.Conv1d(num_nodes, 64, kernel_size=3, padding=1)
        self.temp_conv2 = nn.Conv1d(64, transformer_dim, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)  # 500 → 250 timesteps
        
        # === 4. SPATIAL PROJECTION (64 → 128) ===
        self.spatial_proj = nn.Conv1d(gnn_hidden, transformer_dim, kernel_size=1)
        
        # === 5. TRANSFORMER ENCODER ===
        self.pos_encoder = PositionalEncoding(transformer_dim, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # === 6. CLASSIFICATION HEAD ===
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights for conv and linear layers"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def normalize_adjacency(self):
        """
        Normalize adjacency matrix with self-loops
        Returns: A_norm (num_nodes, num_nodes)
        """
        # Sigmoid to [0, 1]
        A = torch.sigmoid(self.adjacency)
        
        # Make symmetric
        A = (A + A.T) / 2
        
        # Add self-loops
        A = A + torch.eye(A.size(0), device=A.device)
        
        # Symmetric normalization: D^-0.5 @ A @ D^-0.5
        D = torch.sum(A, dim=1)  # Degree
        D_inv_sqrt = torch.pow(D, -0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.0
        
        D_mat = torch.diag(D_inv_sqrt)
        A_norm = D_mat @ A @ D_mat
        
        return A_norm
    
    def forward(self, x):
        """
        Args:
            x: (batch, 9 sensors, 500 timesteps)
        
        Returns:
            output: (batch, 1) probability
        """
        batch_size, num_nodes, num_timesteps = x.shape
        
        # === STEP 1: SPATIAL (Per-Timestep GNN) ===
        A_norm = self.normalize_adjacency()  # (9, 9)
        
        # Reshape for per-timestep GNN: (batch * 500, 9, 1)
        x_flat = x.permute(0, 2, 1).reshape(-1, num_nodes, 1)
        
        # Apply 2-layer GNN
        h1 = F.relu(self.graph_conv1(x_flat, A_norm))  # (batch*500, 9, 64)
        h2 = self.graph_conv2(h1, A_norm)  # (batch*500, 9, 64)
        
        # Reshape back: (batch, 500, 9, 64)
        x_spatial = h2.reshape(batch_size, num_timesteps, num_nodes, -1)
        
        # Aggregate across sensors: (batch, 500, 64)
        x_spatial = x_spatial.mean(dim=2)
        
        # === STEP 2: TEMPORAL (1D CNN) ===
        x_temp = F.relu(self.temp_conv1(x))  # (batch, 64, 500)
        x_temp = self.pool(x_temp)  # (batch, 64, 250)
        x_temp = F.relu(self.temp_conv2(x_temp))  # (batch, 128, 250)
        
        # === STEP 3: POOL SPATIAL TO MATCH TEMPORAL ===
        # x_spatial: (batch, 500, 64) → (batch, 64, 250)
        x_spatial = F.adaptive_avg_pool1d(x_spatial.permute(0, 2, 1), 250)
        
        # Project spatial features: (batch, 64, 250) → (batch, 128, 250)
        x_spatial_proj = self.spatial_proj(x_spatial)
        
        # === STEP 4: FUSION (Residual Connection) ===
        x_fused = x_temp + x_spatial_proj  # (batch, 128, 250)
        
        # === STEP 5: TRANSFORMER ===
        x_fused = x_fused.permute(0, 2, 1)  # (batch, 250, 128)
        x_fused = self.pos_encoder(x_fused)  # Add positional encoding
        x_out = self.transformer(x_fused)  # (batch, 250, 128)
        
        # === STEP 6: GLOBAL POOLING ===
        x_out = x_out.mean(dim=1)  # (batch, 128)
        
        # === STEP 7: CLASSIFICATION ===
        output = self.classifier(x_out)  # (batch, 1)
        
        return output
    
    def get_adjacency_matrix(self):
        """Return the learned adjacency matrix for visualization"""
        with torch.no_grad():
            A_norm = self.normalize_adjacency()
        return A_norm.cpu().numpy()


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test model
    print("Testing GNN-Transformer model...")
    
    model = SpatioTemporalGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=64,
        transformer_dim=128,
        num_heads=4,
        num_layers=4,
        dropout=0.3
    )
    
    # Count parameters
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # Test forward pass
    x = torch.randn(4, 9, 500)  # (batch=4, sensors=9, timesteps=500)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Check adjacency matrix
    adj = model.get_adjacency_matrix()
    print(f"Adjacency matrix shape: {adj.shape}")
    
    print("\n✅ Model test passed!")
