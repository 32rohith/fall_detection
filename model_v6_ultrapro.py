"""
ULTRA-PRO GNN-Transformer v6 - Advanced Optimizations for 95+ Accuracy
- Attention-based pooling (vs avg/max)
- Deeper transformer with residual connections
- Enhanced multi-scale temporal processing
- Improved regularization (DropPath)
- Self-attention for spatial features
- Target: 95%+ accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GraphConvolution(nn.Module):
    """Graph Convolution Layer with residual connection"""
    def __init__(self, in_features, out_features, use_residual=True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.use_residual = use_residual and (in_features == out_features)
        
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, x, adj):
        support = torch.matmul(x, self.weight) + self.bias
        output = torch.einsum('ij,bjk->bik', adj, support)
        
        if self.use_residual:
            output = output + x
        
        return output


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding with learnable scaling"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.scale = nn.Parameter(torch.ones(1))
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.scale * self.pe[:, :x.size(1), :]
        return self.dropout(x)


class AttentionPooling(nn.Module):
    """
    Attention-based pooling - learns which timesteps are important
    More powerful than average/max pooling
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        # Compute attention weights
        attn_weights = self.attention(x)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        pooled = torch.sum(x * attn_weights, dim=1)  # (batch, hidden_dim)
        
        return pooled, attn_weights


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample
    More effective than dropout for deep networks
    """
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        
        output = x.div(keep_prob) * random_tensor
        return output


class EnhancedTransformerBlock(nn.Module):
    """
    Enhanced Transformer block with:
    - Pre-norm architecture (more stable)
    - DropPath regularization
    - GELU activation
    """
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1, drop_path=0.1):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop_path1 = DropPath(drop_path)
        
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.drop_path2 = DropPath(drop_path)
    
    def forward(self, x):
        # Pre-norm + attention + residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.drop_path1(attn_out)
        
        # Pre-norm + MLP + residual
        x_norm = self.norm2(x)
        mlp_out = self.mlp(x_norm)
        x = x + self.drop_path2(mlp_out)
        
        return x


class UltraProGNNTransformer(nn.Module):
    """
    ULTRA-PRO v6: Advanced architecture for 95%+ accuracy
    
    Key improvements over v3:
    1. Attention-based pooling (vs avg/max)
    2. Deeper transformer (6 layers vs 5)
    3. DropPath regularization
    4. Enhanced multi-scale features
    5. Pre-norm transformer architecture
    """
    
    def __init__(self,
                 num_nodes=9,
                 num_timesteps=500,
                 gnn_hidden=128,           # Increased from 96
                 transformer_dim=256,       # Increased from 192
                 num_heads=8,               # Increased from 6
                 num_layers=6,              # Increased from 5
                 dropout=0.3,
                 drop_path=0.1):
        
        super().__init__()
        
        self.num_nodes = num_nodes
        self.num_timesteps = num_timesteps
        self.gnn_hidden = gnn_hidden
        self.transformer_dim = transformer_dim
        
        # === 1. LEARNABLE ADJACENCY ===
        self.adjacency = nn.Parameter(torch.randn(num_nodes, num_nodes))
        
        # === 2. ENHANCED MULTI-SCALE TEMPORAL ===
        # Scale 1: Fine-grained (kernel=3)
        self.temp_conv1_s1 = nn.Conv1d(num_nodes, 64, kernel_size=3, padding=1)
        self.temp_bn1_s1 = nn.BatchNorm1d(64)
        self.temp_conv2_s1 = nn.Conv1d(64, 96, kernel_size=3, padding=1)
        self.temp_bn2_s1 = nn.BatchNorm1d(96)
        
        # Scale 2: Medium (kernel=7)
        self.temp_conv1_s2 = nn.Conv1d(num_nodes, 64, kernel_size=7, padding=3)
        self.temp_bn1_s2 = nn.BatchNorm1d(64)
        self.temp_conv2_s2 = nn.Conv1d(64, 96, kernel_size=7, padding=3)
        self.temp_bn2_s2 = nn.BatchNorm1d(96)
        
        # Scale 3: Coarse (kernel=15) - NEW
        self.temp_conv1_s3 = nn.Conv1d(num_nodes, 64, kernel_size=15, padding=7)
        self.temp_bn1_s3 = nn.BatchNorm1d(64)
        self.temp_conv2_s3 = nn.Conv1d(64, 64, kernel_size=15, padding=7)
        self.temp_bn2_s3 = nn.BatchNorm1d(64)
        
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.multi_scale_fusion = nn.Conv1d(256, transformer_dim, kernel_size=1)
        self.fusion_bn = nn.BatchNorm1d(transformer_dim)
        
        # === 3. ENHANCED GNN ===
        self.feature_proj = nn.Linear(num_timesteps, gnn_hidden)
        self.graph_conv1 = GraphConvolution(gnn_hidden, gnn_hidden, use_residual=False)
        self.graph_conv2 = GraphConvolution(gnn_hidden, gnn_hidden, use_residual=True)
        self.graph_conv3 = GraphConvolution(gnn_hidden, gnn_hidden, use_residual=True)
        self.spatial_proj = nn.Linear(gnn_hidden, transformer_dim)
        
        # === 4. LEARNED FUSION ===
        self.fusion_gate = nn.Parameter(torch.tensor([0.6]))
        
        # === 5. ENHANCED TRANSFORMER ===
        self.pos_encoder = PositionalEncoding(transformer_dim, dropout)
        
        # Stochastic depth: increase drop_path linearly with depth
        dpr = [x.item() for x in torch.linspace(0, drop_path, num_layers)]
        
        self.transformer_blocks = nn.ModuleList([
            EnhancedTransformerBlock(
                d_model=transformer_dim,
                nhead=num_heads,
                dim_feedforward=1024,
                dropout=dropout,
                drop_path=dpr[i]
            )
            for i in range(num_layers)
        ])
        
        self.final_norm = nn.LayerNorm(transformer_dim)
        
        # === 6. ATTENTION POOLING ===
        self.attention_pool = AttentionPooling(transformer_dim)
        
        # === 7. CLASSIFICATION HEAD ===
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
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
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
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
        
        # === ENHANCED MULTI-SCALE TEMPORAL ===
        # Scale 1: Fine-grained
        x_s1 = F.relu(self.temp_bn1_s1(self.temp_conv1_s1(x)))
        x_s1 = self.pool(x_s1)
        x_s1 = F.relu(self.temp_bn2_s1(self.temp_conv2_s1(x_s1)))
        
        # Scale 2: Medium
        x_s2 = F.relu(self.temp_bn1_s2(self.temp_conv1_s2(x)))
        x_s2 = self.pool(x_s2)
        x_s2 = F.relu(self.temp_bn2_s2(self.temp_conv2_s2(x_s2)))
        
        # Scale 3: Coarse
        x_s3 = F.relu(self.temp_bn1_s3(self.temp_conv1_s3(x)))
        x_s3 = self.pool(x_s3)
        x_s3 = F.relu(self.temp_bn2_s3(self.temp_conv2_s3(x_s3)))
        
        # Fuse all scales
        x_multi = torch.cat([x_s1, x_s2, x_s3], dim=1)
        x_temp = self.fusion_bn(self.multi_scale_fusion(x_multi))
        
        # === ENHANCED SPATIAL GNN ===
        A_norm = self.normalize_adjacency()
        x_spatial = self.feature_proj(x)
        
        h1 = F.relu(self.graph_conv1(x_spatial, A_norm))
        h1 = F.dropout(h1, p=0.2, training=self.training)
        
        h2 = F.relu(self.graph_conv2(h1, A_norm))
        h2 = F.dropout(h2, p=0.2, training=self.training)
        
        h3 = self.graph_conv3(h2, A_norm)
        
        # Aggregate spatial features
        h3 = h3.mean(dim=1)
        x_spatial = self.spatial_proj(h3)
        x_spatial = x_spatial.unsqueeze(1).expand(-1, 250, -1)
        
        # === GATED FUSION ===
        x_temp = x_temp.permute(0, 2, 1)
        gate = torch.sigmoid(self.fusion_gate)
        x_fused = gate * x_temp + (1 - gate) * x_spatial
        
        # === ENHANCED TRANSFORMER ===
        x_fused = self.pos_encoder(x_fused)
        
        for block in self.transformer_blocks:
            x_fused = block(x_fused)
        
        x_out = self.final_norm(x_fused)
        
        # === ATTENTION POOLING ===
        x_global, attn_weights = self.attention_pool(x_out)
        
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
    print("Testing Ultra-Pro GNN-Transformer v6...")
    
    model = UltraProGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=128,
        transformer_dim=256,
        num_heads=8,
        num_layers=6,
        dropout=0.3,
        drop_path=0.1
    )
    
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    x = torch.randn(4, 9, 500)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    adj = model.get_adjacency_matrix()
    print(f"Adjacency matrix shape: {adj.shape}")
    
    print("\n✅ Model v6 test passed!")

