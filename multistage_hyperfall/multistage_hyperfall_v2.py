"""
MultiStage-HyperFall V2 - UPGRADED for 98%+ Accuracy
=====================================================

UPGRADES from V1 (2.38M params):
- Transformer: 192D, 6 layers, 12 heads (was: 128D, 4 layers, 8 heads)
- ST-GCN: 5 blocks with wider channels (was: 3 blocks)
- Fusion: 4-layer deep fusion (was: 3 layers)
- Statistical: Enhanced encoder (deeper)

Target: 94-95% → Path to 98%+
Total Parameters: ~6.5M (2.7x larger, strategic increase)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

from streams.statistical_features import StatisticalFeatureExtractor
from streams.virtual_skeleton_stgcn import VirtualSkeletonMapper, STGCNBlock


class UpgradedStatisticalEncoder(nn.Module):
    """
    Enhanced Statistical Encoder (deeper)
    14 → 64 → 128 → 256 → 256
    """
    def __init__(self, dropout=0.2):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(14, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 256),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.encoder(x)


class UpgradedTemporalTransformer(nn.Module):
    """
    UPGRADED Temporal Transformer
    
    Key Upgrades:
    - d_model: 192 (was 128) - 50% more capacity
    - num_layers: 6 (was 4) - 50% deeper
    - nhead: 12 (was 8) - 50% more attention
    - dim_feedforward: 768 (was 512)
    - output_dim: 384 (was 256)
    
    More capacity = better temporal pattern learning
    """
    
    def __init__(self, in_channels=9, seq_len=500, dropout=0.1):
        super().__init__()
        
        d_model = 192  # UPGRADED from 128
        
        # Input embedding
        self.input_embedding = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
        # UPGRADED Transformer: 6 layers, 12 heads
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=12,  # UPGRADED from 8
            dim_feedforward=768,  # UPGRADED from 512
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=6  # UPGRADED from 4
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        
        # Output projection to 384D (UPGRADED from 256D)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, 384),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Input embedding
        x = self.input_embedding(x)  # (batch, d_model, 500)
        
        # Transpose for transformer
        x = x.transpose(1, 2)  # (batch, 500, d_model)
        
        # Add positional encoding
        x = x + self.pe[:, :x.size(1), :]
        
        # Transformer encoding
        x = self.transformer_encoder(x)
        
        # Layer normalization
        x = self.norm(x)
        
        # Global average pooling
        x = x.mean(dim=1)
        
        # Output projection
        features = self.output_proj(x)  # (batch, 384)
        
        return features


class UpgradedVirtualSkeletonSTGCN(nn.Module):
    """
    UPGRADED Virtual Skeleton ST-GCN
    
    Key Upgrades:
    - 5 ST-GCN blocks (was 3)
    - Wider channels: [64, 128, 256, 384, 512] (was [64, 128, 256])
    - output_dim: 384 (was 256)
    
    More depth = better spatial-temporal understanding
    """
    
    def __init__(self, dropout=0.1):
        super().__init__()
        
        self.skeleton_mapper = VirtualSkeletonMapper()
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # UPGRADED: 5 ST-GCN blocks with wider channels
        self.stgcn1 = STGCNBlock(64, 128, num_nodes=5, temporal_kernel=9, stride=1)
        self.stgcn2 = STGCNBlock(128, 256, num_nodes=5, temporal_kernel=9, stride=2)
        self.stgcn3 = STGCNBlock(256, 384, num_nodes=5, temporal_kernel=9, stride=2)  # NEW
        self.stgcn4 = STGCNBlock(384, 512, num_nodes=5, temporal_kernel=9, stride=1)  # NEW
        self.stgcn5 = STGCNBlock(512, 512, num_nodes=5, temporal_kernel=9, stride=1)  # NEW
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Output projection to 384D (UPGRADED from 256D)
        self.output_proj = nn.Sequential(
            nn.Linear(512, 384),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Convert to numpy for skeleton mapping
        x_np = x.cpu().detach().numpy()
        
        # Map to virtual skeleton
        skeleton = self.skeleton_mapper.map_to_skeleton(x_np)  # (B, 5, 3, 500)
        
        # Convert back to torch
        skeleton_torch = torch.FloatTensor(skeleton).to(x.device)
        skeleton_torch = skeleton_torch.permute(0, 2, 1, 3)  # (B, 3, 5, 500)
        
        # Input projection
        x = self.input_proj(skeleton_torch)  # (B, 64, 5, 500)
        
        # 5 ST-GCN blocks (UPGRADED from 3)
        x = self.stgcn1(x)  # (B, 128, 5, 500)
        x = self.stgcn2(x)  # (B, 256, 5, 250)
        x = self.stgcn3(x)  # (B, 384, 5, 125)
        x = self.stgcn4(x)  # (B, 512, 5, 125)
        x = self.stgcn5(x)  # (B, 512, 5, 125)
        
        # Global pooling
        x = self.global_pool(x)  # (B, 512, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 512)
        
        # Output projection
        features = self.output_proj(x)  # (B, 384)
        
        return features


class UpgradedMultiStreamFusion(nn.Module):
    """
    UPGRADED Multi-Stream Fusion
    
    Input: 256 + 384 + 384 = 1024D (was 768D)
    Hidden: [1024, 512, 256, 128] - 4 layers (was 3)
    Output: 128D
    
    Deeper fusion = better feature interaction
    """
    
    def __init__(self, dropout=0.2):
        super().__init__()
        
        total_dim = 256 + 384 + 384  # 1024D
        
        # UPGRADED: 4-layer deep fusion
        self.fusion_network = nn.Sequential(
            # Layer 1: 1024 → 1024
            nn.Linear(total_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 2: 1024 → 512
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 3: 512 → 256
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 4: 256 → 128
            nn.Linear(256, 128),
            nn.ReLU()
        )
    
    def forward(self, stat_feat, trans_feat, stgcn_feat):
        # Concatenate all features
        combined = torch.cat([stat_feat, trans_feat, stgcn_feat], dim=1)  # (batch, 1024)
        
        # Deep fusion
        fused = self.fusion_network(combined)  # (batch, 128)
        
        return fused


class MultiStageHyperFallV2(nn.Module):
    """
    MultiStage-HyperFall V2 - UPGRADED Architecture
    
    Complete Pipeline:
    1. Input: (batch, 9, 500) IMU data
    2. Stream 1: Statistical → 256D (enhanced encoder)
    3. Stream 2: Transformer → 384D (192D, 6 layers, 12 heads)
    4. Stream 3: ST-GCN → 384D (5 blocks, wider channels)
    5. Fusion: 1024D → 128D (4-layer deep fusion)
    6. Classifier: 128D → 1
    
    Total Parameters: ~6.5M (2.7x larger than V1)
    Target: 94-95% → Path to 98%+
    """
    
    def __init__(self, dropout=0.2):
        super().__init__()
        
        # Stream 1: Enhanced Statistical Features
        self.stat_extractor = StatisticalFeatureExtractor()
        self.stat_encoder = UpgradedStatisticalEncoder(dropout=dropout)
        
        # Stream 2: UPGRADED Temporal Transformer
        self.transformer = UpgradedTemporalTransformer(
            in_channels=9,
            seq_len=500,
            dropout=dropout
        )
        
        # Stream 3: UPGRADED Virtual Skeleton ST-GCN
        self.stgcn = UpgradedVirtualSkeletonSTGCN(dropout=dropout)
        
        # UPGRADED Multi-Stream Fusion
        self.fusion = UpgradedMultiStreamFusion(dropout=dropout)
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    
    def forward(self, x, return_features=False):
        """
        Forward pass
        
        Args:
            x: (batch, 9, 500) IMU sensor data
            return_features: If True, return intermediate features
        
        Returns:
            logits: (batch, 1) fall probability (logits)
            features: (optional) dict of intermediate features
        """
        batch_size = x.size(0)
        
        # Stream 1: Statistical Features
        x_np = x.cpu().detach().numpy()
        stat_features_np = self.stat_extractor.extract_from_batch(x_np)
        stat_features = torch.FloatTensor(stat_features_np).to(x.device)
        stat_encoded = self.stat_encoder(stat_features)  # (batch, 256)
        
        # Stream 2: UPGRADED Temporal Transformer
        trans_features = self.transformer(x)  # (batch, 384)
        
        # Stream 3: UPGRADED Virtual Skeleton ST-GCN
        stgcn_features = self.stgcn(x)  # (batch, 384)
        
        # UPGRADED Fusion
        fused_features = self.fusion(stat_encoded, trans_features, stgcn_features)  # (batch, 128)
        
        # Classification
        logits = self.classifier(fused_features)  # (batch, 1)
        
        if return_features:
            features = {
                'statistical': stat_encoded,
                'transformer': trans_features,
                'stgcn': stgcn_features,
                'fused': fused_features
            }
            return logits, features
        
        return logits
    
    def predict(self, x, threshold=0.52):  # Use optimized threshold!
        """
        Make predictions
        
        Args:
            x: (batch, 9, 500) IMU sensor data
            threshold: Classification threshold (default: 0.52 from optimization)
        
        Returns:
            predictions: (batch,) binary predictions
            probabilities: (batch,) fall probabilities
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = torch.sigmoid(logits).squeeze()
            predictions = (probabilities > threshold).float()
        
        return predictions, probabilities


def test_v2_model():
    """Test upgraded V2 model"""
    print("="*70)
    print("TESTING MULTISTAGE-HYPERFALL V2 (UPGRADED)")
    print("="*70)
    
    # Create V2 model
    model = MultiStageHyperFallV2(dropout=0.2)
    
    print(f"\nV2 Architecture:")
    print(f"  Stream 1: Statistical → 256D (enhanced)")
    print(f"  Stream 2: Transformer → 384D (192D, 6 layers, 12 heads)")
    print(f"  Stream 3: ST-GCN → 384D (5 blocks)")
    print(f"  Fusion: 1024D → 128D (4 layers)")
    print(f"  Classifier: 128D → 1")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n  Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params*4/1024/1024:.2f} MB (FP32)")
    
    # Compare with V1
    v1_params = 2_378_052
    increase = (total_params / v1_params - 1) * 100
    print(f"\n  V1 parameters: {v1_params:,} (2.38M)")
    print(f"  V2 parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Increase: +{increase:.1f}%")
    
    # Test forward pass
    print(f"\n  Testing forward pass...")
    batch_size = 8
    x = torch.randn(batch_size, 9, 500)
    
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)
    
    print(f"  Input: {x.shape}")
    print(f"  Output: {logits.shape}")
    print(f"  Probabilities range: [{probs.min():.3f}, {probs.max():.3f}]")
    
    # Test with features
    with torch.no_grad():
        logits, features = model(x, return_features=True)
    
    print(f"\n  Intermediate Features:")
    for name, feat in features.items():
        print(f"    {name:15s}: {feat.shape}")
    
    print("\n" + "="*70)
    print("V2 MODEL READY FOR TRAINING!")
    print("="*70)
    print(f"\n  Expected Accuracy: 94-95% (from 92.72%)")
    print(f"  Training Time: ~2-3 hours")
    print(f"  Next: Train with advanced augmentation → 96-97%")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    test_v2_model()





