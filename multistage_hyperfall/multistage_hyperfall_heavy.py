"""
MultiStage-HyperFall HEAVY Model - For 98%+ Accuracy
=====================================================

HEAVY Configuration:
- NOT optimized for speed/size
- ONLY optimized for MAXIMUM accuracy
- 3x larger than standard model (~6-7M parameters)
- Deeper networks, wider channels, more capacity

Target: 98%+ Test Accuracy on SisFall
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Import all streams
from streams.statistical_features import StatisticalFeatureExtractor
from streams.temporal_transformer import TemporalTransformer
from streams.virtual_skeleton_stgcn import VirtualSkeletonSTGCN


class HeavyStatisticalEncoder(nn.Module):
    """
    Heavy Statistical Feature Encoder
    
    Much deeper than standard version for better feature extraction
    14 → 128 → 256 → 512 → 512 → 256
    """
    
    def __init__(self, dropout=0.1):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(14, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.encoder(x)


class HeavyTemporalTransformer(nn.Module):
    """
    Heavy Temporal Transformer
    
    Significantly deeper and wider:
    - d_model: 256 (was 128)
    - num_layers: 6 (was 4)
    - nhead: 16 (was 8)
    - dim_feedforward: 1024 (was 512)
    
    Output: 512D (was 256D)
    """
    
    def __init__(self, in_channels=9, seq_len=500, dropout=0.1):
        super().__init__()
        
        d_model = 256
        
        # Input embedding: Conv1D to project channels to d_model
        self.input_embedding = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        self.pos_encoder = self._create_positional_encoding(d_model, seq_len)
        
        # HEAVY Transformer encoder (6 layers, 16 heads!)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=16,
            dim_feedforward=1024,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        
        # Output projection to 512D
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.ReLU()
        )
    
    def _create_positional_encoding(self, d_model, max_len):
        """Sinusoidal positional encoding"""
        import math
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        return nn.Parameter(pe, requires_grad=False)
    
    def forward(self, x):
        # Input embedding
        x = self.input_embedding(x)  # (batch, d_model, 500)
        
        # Transpose for transformer: (batch, seq_len, d_model)
        x = x.transpose(1, 2)  # (batch, 500, d_model)
        
        # Add positional encoding
        x = x + self.pos_encoder
        
        # Transformer encoding
        x = self.transformer_encoder(x)  # (batch, 500, d_model)
        
        # Layer normalization
        x = self.norm(x)
        
        # Global average pooling over time
        x = x.mean(dim=1)  # (batch, d_model)
        
        # Output projection
        features = self.output_proj(x)  # (batch, 512)
        
        return features


class HeavyVirtualSkeletonSTGCN(nn.Module):
    """
    Heavy Virtual Skeleton ST-GCN
    
    Much deeper architecture:
    - 5 ST-GCN blocks (was 3)
    - Wider channels: [64, 128, 256, 512, 512]
    - Output: 512D (was 256D)
    """
    
    def __init__(self, dropout=0.1):
        super().__init__()
        
        # Use existing skeleton mapper
        from streams.virtual_skeleton_stgcn import VirtualSkeletonMapper, STGCNBlock
        
        self.skeleton_mapper = VirtualSkeletonMapper()
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # HEAVY ST-GCN blocks (5 layers!)
        self.stgcn1 = STGCNBlock(64, 128, num_nodes=5, temporal_kernel=9, stride=1)
        self.stgcn2 = STGCNBlock(128, 256, num_nodes=5, temporal_kernel=9, stride=2)
        self.stgcn3 = STGCNBlock(256, 512, num_nodes=5, temporal_kernel=9, stride=2)
        self.stgcn4 = STGCNBlock(512, 512, num_nodes=5, temporal_kernel=9, stride=1)
        self.stgcn5 = STGCNBlock(512, 512, num_nodes=5, temporal_kernel=9, stride=1)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Output projection to 512D
        self.output_proj = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Convert to numpy for skeleton mapping
        x_np = x.cpu().detach().numpy()
        
        # Map to virtual skeleton
        skeleton = self.skeleton_mapper.map_to_skeleton(x_np)  # (B, 5, 3, 500)
        
        # Convert back to torch and transpose to (B, C, V, T)
        skeleton_torch = torch.FloatTensor(skeleton).to(x.device)
        skeleton_torch = skeleton_torch.permute(0, 2, 1, 3)  # (B, 3, 5, 500)
        
        # Input projection
        x = self.input_proj(skeleton_torch)  # (B, 64, 5, 500)
        
        # ST-GCN blocks (5 layers for maximum capacity!)
        x = self.stgcn1(x)  # (B, 128, 5, 500)
        x = self.stgcn2(x)  # (B, 256, 5, 250)
        x = self.stgcn3(x)  # (B, 512, 5, 125)
        x = self.stgcn4(x)  # (B, 512, 5, 125)
        x = self.stgcn5(x)  # (B, 512, 5, 125)
        
        # Global pooling
        x = self.global_pool(x)  # (B, 512, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 512)
        
        # Output projection
        features = self.output_proj(x)  # (B, 512)
        
        return features


class HeavyMultiStreamFusion(nn.Module):
    """
    Heavy Multi-Stream Fusion Layer
    
    Much deeper fusion network:
    - Input: 256 + 512 + 512 = 1280D
    - Hidden: [1024, 768, 512, 256, 128]
    - Output: 128D
    
    More capacity for complex feature interactions
    """
    
    def __init__(self, dropout=0.2):
        super().__init__()
        
        # Stream attention (learnable importance weighting)
        self.stream_attention = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
            nn.Softmax(dim=1)
        )
        
        # HEAVY Fusion network (much deeper!)
        self.fusion_network = nn.Sequential(
            # Layer 1: 1280 → 1024
            nn.Linear(1280, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 2: 1024 → 768
            nn.Linear(1024, 768),
            nn.BatchNorm1d(768),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 3: 768 → 512
            nn.Linear(768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 4: 512 → 256
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 5: 256 → 128
            nn.Linear(256, 128),
            nn.ReLU()
        )
    
    def forward(self, stat_feat, trans_feat, stgcn_feat):
        # Concatenate all features
        combined = torch.cat([stat_feat, trans_feat, stgcn_feat], dim=1)  # (batch, 1280)
        
        # Compute stream attention weights
        attention_weights = self.stream_attention(combined)  # (batch, 3)
        
        # Apply attention (optional - weighted concatenation)
        # For now, just concatenate and fuse
        
        # Deep fusion
        fused = self.fusion_network(combined)  # (batch, 128)
        
        return fused


class MultiStageHyperFallHeavy(nn.Module):
    """
    HEAVY MultiStage-HyperFall Model for Maximum Accuracy
    
    Architecture:
    - Stream 1: Statistical → 256D (heavy encoder)
    - Stream 2: Transformer → 512D (6 layers, 16 heads)
    - Stream 3: ST-GCN → 512D (5 blocks)
    - Fusion: 1280D → 128D (5-layer deep fusion)
    - Classifier: 128D → 1
    
    Total: ~6-7M parameters (3x heavier than standard)
    Target: 98%+ accuracy on SisFall
    """
    
    def __init__(self, dropout=0.2):
        super().__init__()
        
        # Stream 1: Heavy Statistical Features
        self.stat_extractor = StatisticalFeatureExtractor()
        self.stat_encoder = HeavyStatisticalEncoder(dropout=dropout)
        
        # Stream 2: Heavy Temporal Transformer
        self.transformer = HeavyTemporalTransformer(
            in_channels=9,
            seq_len=500,
            dropout=dropout
        )
        
        # Stream 3: Heavy Virtual Skeleton ST-GCN
        self.stgcn = HeavyVirtualSkeletonSTGCN(dropout=dropout)
        
        # Heavy Multi-Stream Fusion
        self.fusion = HeavyMultiStreamFusion(dropout=dropout)
        
        # Heavy Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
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
        
        # Stream 2: Heavy Temporal Transformer
        trans_features = self.transformer(x)  # (batch, 512)
        
        # Stream 3: Heavy Virtual Skeleton ST-GCN
        stgcn_features = self.stgcn(x)  # (batch, 512)
        
        # Heavy Fusion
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
    
    def predict(self, x, threshold=0.5):
        """
        Make predictions
        
        Args:
            x: (batch, 9, 500) IMU sensor data
            threshold: Classification threshold
        
        Returns:
            predictions: (batch,) binary predictions
            probabilities: (batch,) fall probabilities
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = torch.sigmoid(logits).squeeze()
            predictions = (probabilities > threshold).float()
        
        return predictions, probabilities


def test_heavy_model():
    """Test heavy model"""
    print("="*70)
    print("TESTING HEAVY MULTISTAGE-HYPERFALL MODEL")
    print("="*70)
    
    # Create heavy model
    model = MultiStageHyperFallHeavy(dropout=0.2)
    
    print(f"\nHeavy Model Architecture:")
    print(f"  Stream 1 (Statistical): 14 → 256D (5 layers)")
    print(f"  Stream 2 (Transformer): 9,500 → 512D (6 layers, 16 heads)")
    print(f"  Stream 3 (ST-GCN): 9,500 → 512D (5 blocks)")
    print(f"  Fusion: 1280D → 128D (5 layers)")
    print(f"  Classifier: 128D → 1 (3 layers)")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n  Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params*4/1024/1024:.2f} MB (FP32)")
    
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
    
    print("\n" + "="*70)
    print("HEAVY MODEL READY FOR TRAINING!")
    print("="*70)
    print(f"\n  Target: 98%+ Accuracy")
    print(f"  Strategy: Maximum capacity, no compromises")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    test_heavy_model()





