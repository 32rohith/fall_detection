"""
Multi-Scale Temporal Graph Transformer (MST-GT)
Based on recent papers: IEEE JBHI 2023, Sensors 2024, IEEE TNSRE 2025
Target: 97%+ accuracy on SE06

Architecture:
1. Multi-Scale Temporal Convolution (1x1, 3x3, 5x5 kernels)
2. Sensor Graph Convolution (learnable 9x9 adjacency)
3. Transformer Encoder (6 layers, 8 heads)
4. Hierarchical Pooling (max, avg, last)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MultiScaleTemporalConv(nn.Module):
    """
    Multi-scale temporal feature extraction
    Uses 3 parallel branches with different receptive fields
    """
    def __init__(self, in_channels=9, out_channels=192):
        super().__init__()
        # 3 branches for different temporal scales
        branch_dim = out_channels // 3
        
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_dim, kernel_size=1),
            nn.BatchNorm1d(branch_dim),
            nn.ReLU()
        )
        
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_dim),
            nn.ReLU()
        )
        
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(branch_dim),
            nn.ReLU()
        )
        
        self.fusion = nn.Conv1d(branch_dim * 3, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)
        
    def forward(self, x):
        # x: (B, 9, 500)
        b1 = self.branch1(x)  # (B, 64, 500)
        b2 = self.branch2(x)  # (B, 64, 500)
        b3 = self.branch3(x)  # (B, 64, 500)
        
        out = torch.cat([b1, b2, b3], dim=1)  # (B, 192, 500)
        out = self.fusion(out)
        out = self.bn(out)
        return F.relu(out)


class SensorGraphConv(nn.Module):
    """
    Graph convolution over sensor topology
    Learns relationships between accelerometer and gyroscope sensors
    """
    def __init__(self, in_features=500, out_features=64):
        super().__init__()
        # Learnable adjacency matrix for 9 sensors
        self.adjacency = nn.Parameter(torch.randn(9, 9))
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        
    def normalize_adjacency(self):
        """Symmetric normalization of adjacency matrix"""
        A = torch.sigmoid(self.adjacency)
        A = (A + A.T) / 2  # Make symmetric
        A = A + torch.eye(9, device=A.device)  # Add self-loops
        
        # Degree normalization
        D = torch.sum(A, dim=1)
        D_inv_sqrt = torch.pow(D, -0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.0
        
        D_mat = torch.diag(D_inv_sqrt)
        A_norm = D_mat @ A @ D_mat
        
        return A_norm
        
    def forward(self, x):
        # x: (B, 9, 500)
        A_norm = self.normalize_adjacency()
        
        # Apply graph convolution
        support = torch.matmul(x, self.weight) + self.bias  # (B, 9, 64)
        output = torch.einsum('ij,bjk->bik', A_norm, support)  # (B, 9, 64)
        
        return output


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer"""
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MST_GT(nn.Module):
    """
    Multi-Scale Temporal Graph Transformer
    
    Target: 97%+ accuracy on SisFall SE06
    """
    def __init__(self, 
                 num_sensors=9,
                 num_timesteps=500,
                 mstc_dim=192,
                 sgc_dim=64,
                 transformer_dim=256,
                 num_heads=8,
                 num_layers=6,
                 dropout=0.3):
        
        super().__init__()
        
        # === 1. MULTI-SCALE TEMPORAL CONVOLUTION ===
        self.mstc = MultiScaleTemporalConv(num_sensors, mstc_dim)
        
        # === 2. SENSOR GRAPH CONVOLUTION ===
        self.sgc = SensorGraphConv(num_timesteps, sgc_dim)
        
        # === 3. FEATURE FUSION ===
        self.fusion_proj = nn.Linear(mstc_dim + sgc_dim, transformer_dim)
        self.fusion_norm = nn.LayerNorm(transformer_dim)
        
        # === 4. POSITIONAL ENCODING ===
        self.pos_encoding = PositionalEncoding(transformer_dim, num_timesteps)
        self.pos_dropout = nn.Dropout(dropout)
        
        # === 5. TRANSFORMER ENCODER ===
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # === 6. HIERARCHICAL POOLING ===
        # Max, Avg, Last timestep
        self.pool_max = nn.AdaptiveMaxPool1d(1)
        self.pool_avg = nn.AdaptiveAvgPool1d(1)
        
        # === 7. CLASSIFICATION HEAD ===
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim * 3, 128),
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
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # === MULTI-SCALE TEMPORAL FEATURES ===
        mstc_out = self.mstc(x)  # (B, 192, 500)
        
        # === SENSOR GRAPH FEATURES ===
        sgc_out = self.sgc(x)  # (B, 9, 64)
        # Aggregate across sensors
        sgc_out = sgc_out.mean(dim=1)  # (B, 64)
        # Expand to match temporal dimension
        sgc_out = sgc_out.unsqueeze(1).expand(-1, 500, -1)  # (B, 500, 64)
        
        # === FEATURE FUSION ===
        mstc_out = mstc_out.permute(0, 2, 1)  # (B, 500, 192)
        fused = torch.cat([mstc_out, sgc_out], dim=2)  # (B, 500, 256)
        fused = self.fusion_proj(fused)  # (B, 500, 256)
        fused = self.fusion_norm(fused)
        
        # === POSITIONAL ENCODING ===
        fused = self.pos_encoding(fused)
        fused = self.pos_dropout(fused)
        
        # === TRANSFORMER ===
        transformer_out = self.transformer(fused)  # (B, 500, 256)
        
        # === HIERARCHICAL POOLING ===
        transformer_out = transformer_out.permute(0, 2, 1)  # (B, 256, 500)
        
        max_pool = self.pool_max(transformer_out).squeeze(-1)  # (B, 256)
        avg_pool = self.pool_avg(transformer_out).squeeze(-1)  # (B, 256)
        last_pool = transformer_out[:, :, -1]  # (B, 256)
        
        pooled = torch.cat([max_pool, avg_pool, last_pool], dim=1)  # (B, 768)
        
        # === CLASSIFICATION ===
        output = self.classifier(pooled)
        
        return output
    
    def get_adjacency_matrix(self):
        """Return normalized adjacency matrix for visualization"""
        with torch.no_grad():
            A_norm = self.sgc.normalize_adjacency()
        return A_norm.cpu().numpy()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("Testing MST-GT Model...")
    
    model = MST_GT(
        num_sensors=9,
        num_timesteps=500,
        mstc_dim=192,
        sgc_dim=64,
        transformer_dim=256,
        num_heads=8,
        num_layers=6,
        dropout=0.3
    )
    
    n_params = count_parameters(model)
    print(f"Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # Test forward pass
    x = torch.randn(4, 9, 500)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test adjacency matrix
    adj = model.get_adjacency_matrix()
    print(f"Adjacency matrix shape: {adj.shape}")
    
    print("\n✅ MST-GT model test passed!")
