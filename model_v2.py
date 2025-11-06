"""
IMPROVED GNN-Transformer Model v2
- Larger capacity (2.5M params)
- Fixed GNN design (spatial aggregation first)
- Multi-scale temporal features
- Attention-based fusion
- Target: 95%+ accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GraphConvolution(nn.Module):
    """Graph Convolution Layer"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, x, adj):
        """
        Args:
            x: (batch, num_nodes, in_features)
            adj: (num_nodes, num_nodes)
        Returns:
            output: (batch, num_nodes, out_features)
        """
        support = torch.matmul(x, self.weight) + self.bias
        output = torch.einsum('ij,bjk->bik', adj, support)
        return output


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class AttentionFusion(nn.Module):
    """Attention-based fusion of spatial and temporal features"""
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = dim ** -0.5
        
    def forward(self, x1, x2):
        """
        Args:
            x1, x2: (batch, seq_len, dim)
        Returns:
            fused: (batch, seq_len, dim)
        """
        q = self.query(x1)
        k = self.key(x2)
        v = self.value(x2)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        return out + x1  # Residual


class ImprovedGNNTransformer(nn.Module):
    """
    IMPROVED GNN-Transformer v2
    
    Key improvements:
    1. Larger model (2.5M params)
    2. Fixed GNN: Apply to aggregated features, not per-timestep
    3. Multi-scale temporal CNN
    4. Attention-based fusion
    5. Deeper Transformer (6 layers)
    """
    
    def __init__(self,
                 num_nodes=9,
                 num_timesteps=500,
                 gnn_hidden=128,        # Increased from 64
                 transformer_dim=256,   # Increased from 128
                 num_heads=8,           # Increased from 4
                 num_layers=6,          # Increased from 4
                 dropout=0.4):          # Increased from 0.3
        
        super().__init__()
        
        self.num_nodes = num_nodes
        self.num_timesteps = num_timesteps
        self.gnn_hidden = gnn_hidden
        self.transformer_dim = transformer_dim
        
        # === 1. LEARNABLE ADJACENCY MATRIX ===
        self.adjacency = nn.Parameter(torch.randn(num_nodes, num_nodes))
        
        # === 2. TEMPORAL FEATURE EXTRACTION (Multi-Scale) ===
        # Scale 1: Fine-grained (kernel=3)
        self.temp_conv1_s1 = nn.Conv1d(num_nodes, 64, kernel_size=3, padding=1)
        self.temp_conv2_s1 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        
        # Scale 2: Medium (kernel=7)
        self.temp_conv1_s2 = nn.Conv1d(num_nodes, 64, kernel_size=7, padding=3)
        self.temp_conv2_s2 = nn.Conv1d(64, 128, kernel_size=7, padding=3)
        
        # Pooling
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        # Fusion of multi-scale features
        self.multi_scale_fusion = nn.Conv1d(256, transformer_dim, kernel_size=1)
        
        # === 3. SPATIAL FEATURE EXTRACTION (GNN) ===
        # Instead of per-timestep, apply GNN to aggregated features
        self.feature_proj = nn.Linear(num_timesteps, gnn_hidden)
        self.graph_conv1 = GraphConvolution(gnn_hidden, gnn_hidden)
        self.graph_conv2 = GraphConvolution(gnn_hidden, gnn_hidden)
        self.graph_conv3 = GraphConvolution(gnn_hidden, gnn_hidden)
        
        # Project GNN features to match temporal
        self.spatial_proj = nn.Linear(gnn_hidden, transformer_dim)
        
        # === 4. ATTENTION-BASED FUSION ===
        self.fusion_attention = AttentionFusion(transformer_dim)
        
        # === 5. TRANSFORMER ENCODER (Deeper) ===
        self.pos_encoder = PositionalEncoding(transformer_dim, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=1024,      # Increased from 512
            dropout=dropout,
            batch_first=True,
            activation='gelu'           # Better than ReLU
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # === 6. CLASSIFICATION HEAD ===
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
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
        """Normalize adjacency matrix with self-loops"""
        A = torch.sigmoid(self.adjacency)
        A = (A + A.T) / 2
        A = A + torch.eye(A.size(0), device=A.device)
        
        D = torch.sum(A, dim=1)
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
            output: (batch, 1)
        """
        batch_size = x.size(0)
        
        # === STEP 1: MULTI-SCALE TEMPORAL FEATURES ===
        # Scale 1: Fine-grained
        x_s1 = F.relu(self.temp_conv1_s1(x))       # (batch, 64, 500)
        x_s1 = self.pool(x_s1)                      # (batch, 64, 250)
        x_s1 = F.relu(self.temp_conv2_s1(x_s1))    # (batch, 128, 250)
        
        # Scale 2: Medium
        x_s2 = F.relu(self.temp_conv1_s2(x))       # (batch, 64, 500)
        x_s2 = self.pool(x_s2)                      # (batch, 64, 250)
        x_s2 = F.relu(self.temp_conv2_s2(x_s2))    # (batch, 128, 250)
        
        # Concatenate multi-scale
        x_multi = torch.cat([x_s1, x_s2], dim=1)   # (batch, 256, 250)
        x_temp = self.multi_scale_fusion(x_multi)  # (batch, transformer_dim, 250)
        
        # === STEP 2: SPATIAL FEATURES (GNN on aggregated features) ===
        A_norm = self.normalize_adjacency()         # (9, 9)
        
        # Project each sensor's time series
        x_spatial = self.feature_proj(x)            # (batch, 9, gnn_hidden)
        
        # Apply 3-layer GNN
        h1 = F.relu(self.graph_conv1(x_spatial, A_norm))
        h1 = F.dropout(h1, p=0.2, training=self.training)
        h2 = F.relu(self.graph_conv2(h1, A_norm))
        h2 = F.dropout(h2, p=0.2, training=self.training)
        h3 = self.graph_conv3(h2, A_norm)          # (batch, 9, gnn_hidden)
        
        # Aggregate across sensors
        h3 = h3.mean(dim=1)                         # (batch, gnn_hidden)
        
        # Project to transformer dim
        x_spatial = self.spatial_proj(h3)           # (batch, transformer_dim)
        x_spatial = x_spatial.unsqueeze(1).expand(-1, 250, -1)  # (batch, 250, transformer_dim)
        
        # === STEP 3: ATTENTION-BASED FUSION ===
        x_temp = x_temp.permute(0, 2, 1)            # (batch, 250, transformer_dim)
        x_fused = self.fusion_attention(x_temp, x_spatial)  # (batch, 250, transformer_dim)
        
        # === STEP 4: TRANSFORMER ===
        x_fused = self.pos_encoder(x_fused)
        x_out = self.transformer(x_fused)           # (batch, 250, transformer_dim)
        
        # === STEP 5: GLOBAL POOLING ===
        # Use both mean and max pooling
        x_mean = x_out.mean(dim=1)                  # (batch, transformer_dim)
        x_max = x_out.max(dim=1)[0]                 # (batch, transformer_dim)
        x_global = (x_mean + x_max) / 2             # (batch, transformer_dim)
        
        # === STEP 6: CLASSIFICATION ===
        output = self.classifier(x_global)          # (batch, 1)
        
        return output
    
    def get_adjacency_matrix(self):
        """Return learned adjacency matrix"""
        with torch.no_grad():
            A_norm = self.normalize_adjacency()
        return A_norm.cpu().numpy()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("Testing Improved GNN-Transformer v2...")
    
    model = ImprovedGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=128,
        transformer_dim=256,
        num_heads=8,
        num_layers=6,
        dropout=0.4
    )
    
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    x = torch.randn(4, 9, 500)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    adj = model.get_adjacency_matrix()
    print(f"Adjacency matrix shape: {adj.shape}")
    
    print("\n✅ Model v2 test passed!")
