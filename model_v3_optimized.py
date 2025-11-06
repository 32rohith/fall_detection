"""
OPTIMIZED GNN-Transformer v3 - Best of v1 + v2
- Sweet spot: 2M parameters (not too small, not too large)
- Fixed GNN design from v2
- Multi-scale features from v2
- NO Mixup, NO Label Smoothing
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


class OptimizedGNNTransformer(nn.Module):
    """
    OPTIMIZED v3: Best of v1 + v2
    - 2M params (sweet spot)
    - Fixed GNN + Multi-scale features
    - Simpler than v2, smarter than v1
    """
    
    def __init__(self,
                 num_nodes=9,
                 num_timesteps=500,
                 gnn_hidden=96,          # Between v1(64) and v2(128)
                 transformer_dim=192,    # Between v1(128) and v2(256)
                 num_heads=6,            # Between v1(4) and v2(8)
                 num_layers=5,           # Between v1(4) and v2(6)
                 dropout=0.35):          # Between v1(0.3) and v2(0.4)
        
        super().__init__()
        
        self.num_nodes = num_nodes
        self.num_timesteps = num_timesteps
        self.gnn_hidden = gnn_hidden
        self.transformer_dim = transformer_dim
        
        # === 1. LEARNABLE ADJACENCY ===
        self.adjacency = nn.Parameter(torch.randn(num_nodes, num_nodes))
        
        # === 2. MULTI-SCALE TEMPORAL (from v2) ===
        self.temp_conv1_s1 = nn.Conv1d(num_nodes, 64, kernel_size=3, padding=1)
        self.temp_conv2_s1 = nn.Conv1d(64, 96, kernel_size=3, padding=1)
        
        self.temp_conv1_s2 = nn.Conv1d(num_nodes, 64, kernel_size=7, padding=3)
        self.temp_conv2_s2 = nn.Conv1d(64, 96, kernel_size=7, padding=3)
        
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.multi_scale_fusion = nn.Conv1d(192, transformer_dim, kernel_size=1)
        
        # === 3. FIXED GNN (from v2) ===
        self.feature_proj = nn.Linear(num_timesteps, gnn_hidden)
        self.graph_conv1 = GraphConvolution(gnn_hidden, gnn_hidden)
        self.graph_conv2 = GraphConvolution(gnn_hidden, gnn_hidden)
        self.spatial_proj = nn.Linear(gnn_hidden, transformer_dim)
        
        # === 4. SIMPLE FUSION (learned weights) ===
        self.fusion_gate = nn.Parameter(torch.tensor([0.5]))  # Learnable weight
        
        # === 5. TRANSFORMER (optimized size) ===
        self.pos_encoder = PositionalEncoding(transformer_dim, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=768,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # === 6. CLASSIFICATION HEAD ===
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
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
        batch_size = x.size(0)
        
        # === MULTI-SCALE TEMPORAL ===
        x_s1 = F.relu(self.temp_conv1_s1(x))
        x_s1 = self.pool(x_s1)
        x_s1 = F.relu(self.temp_conv2_s1(x_s1))
        
        x_s2 = F.relu(self.temp_conv1_s2(x))
        x_s2 = self.pool(x_s2)
        x_s2 = F.relu(self.temp_conv2_s2(x_s2))
        
        x_multi = torch.cat([x_s1, x_s2], dim=1)
        x_temp = self.multi_scale_fusion(x_multi)
        
        # === SPATIAL GNN ===
        A_norm = self.normalize_adjacency()
        x_spatial = self.feature_proj(x)
        
        h1 = F.relu(self.graph_conv1(x_spatial, A_norm))
        h1 = F.dropout(h1, p=0.2, training=self.training)
        h2 = self.graph_conv2(h1, A_norm)
        
        h2 = h2.mean(dim=1)
        x_spatial = self.spatial_proj(h2)
        x_spatial = x_spatial.unsqueeze(1).expand(-1, 250, -1)
        
        # === GATED FUSION ===
        x_temp = x_temp.permute(0, 2, 1)
        gate = torch.sigmoid(self.fusion_gate)
        x_fused = gate * x_temp + (1 - gate) * x_spatial
        
        # === TRANSFORMER ===
        x_fused = self.pos_encoder(x_fused)
        x_out = self.transformer(x_fused)
        
        # === POOLING ===
        x_mean = x_out.mean(dim=1)
        x_max = x_out.max(dim=1)[0]
        x_global = (x_mean + x_max) / 2
        
        # === CLASSIFICATION ===
        output = self.classifier(x_global)
        
        return output
    
    def get_adjacency_matrix(self):
        with torch.no_grad():
            A_norm = self.normalize_adjacency()
        return A_norm.cpu().numpy()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("Testing Optimized GNN-Transformer v3...")
    
    model = OptimizedGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=96,
        transformer_dim=192,
        num_heads=6,
        num_layers=5,
        dropout=0.35
    )
    
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    x = torch.randn(4, 9, 500)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    adj = model.get_adjacency_matrix()
    print(f"Adjacency matrix shape: {adj.shape}")
    
    print("\n✅ Model v3 test passed!")
