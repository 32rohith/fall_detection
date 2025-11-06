"""
MultiStage-HyperFall: Complete Architecture
============================================

Complete fall detection pipeline combining:
1. Threshold Pre-Filter (optional, inference time)
2. Stream 1: Statistical Features (14 features)
3. Stream 2: Temporal Transformer (multi-head attention)
4. Stream 3: Virtual Skeleton ST-GCN (NOVEL)
5. Multi-Stream Fusion Layer
6. Classification Head

Target: 98%+ Accuracy on SisFall Dataset

Total Parameters: ~2M (accuracy-focused, not lightweight)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Import all streams
from streams.statistical_features import StatisticalFeatureExtractor, StatisticalFeatureClassifier
from streams.temporal_transformer import TemporalTransformer
from streams.virtual_skeleton_stgcn import VirtualSkeletonSTGCN


class MultiStreamFusion(nn.Module):
    """
    Multi-Stream Fusion Layer
    
    Combines features from 3 streams:
    - Statistical: 256D
    - Transformer: 256D  
    - ST-GCN: 256D
    
    Total: 768D → Fusion → 512D → 256D → 128D
    
    Uses:
    - Attention-based weighting of streams
    - Deep fusion with residual connections
    - Dropout for regularization
    """
    
    def __init__(self, 
                 stream_dims=[256, 256, 256],  # Output dims from each stream
                 fusion_dims=[512, 256, 128],
                 dropout=0.3):
        super().__init__()
        
        total_dim = sum(stream_dims)
        
        # Stream attention weights (learnable importance of each stream)
        self.stream_attention = nn.Sequential(
            nn.Linear(total_dim, len(stream_dims)),
            nn.Softmax(dim=1)
        )
        
        # Fusion network
        fusion_layers = []
        prev_dim = total_dim
        
        for i, hidden_dim in enumerate(fusion_dims):
            fusion_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.fusion_network = nn.Sequential(*fusion_layers)
    
    def forward(self, stat_feat, trans_feat, stgcn_feat):
        """
        Forward pass
        
        Args:
            stat_feat: (batch, 256) statistical features
            trans_feat: (batch, 256) transformer features
            stgcn_feat: (batch, 256) ST-GCN features
        
        Returns:
            fused: (batch, 128) fused features
        """
        # Concatenate all features
        combined = torch.cat([stat_feat, trans_feat, stgcn_feat], dim=1)  # (batch, 768)
        
        # Compute stream attention (optional, for interpretability)
        # stream_weights = self.stream_attention(combined)  # (batch, 3)
        
        # Fusion
        fused = self.fusion_network(combined)  # (batch, 128)
        
        return fused


class MultiStageHyperFall(nn.Module):
    """
    Complete MultiStage-HyperFall Model
    
    Architecture:
    1. Input: (batch, 9, 500) IMU sensor data
    2. Stream 1: Statistical Features (14 → 256D)
    3. Stream 2: Temporal Transformer (9,500 → 256D)
    4. Stream 3: Virtual Skeleton ST-GCN (9,500 → 256D) - NOVEL
    5. Fusion: 768D → 128D
    6. Classification: 128D → 1 (fall probability)
    
    Args:
        dropout: Dropout rate for regularization (default: 0.3)
    """
    
    def __init__(self, dropout=0.3):
        super().__init__()
        
        # Stream 1: Statistical Features
        self.stat_extractor = StatisticalFeatureExtractor()
        self.stat_encoder = nn.Sequential(
            nn.Linear(14, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.ReLU()
        )
        
        # Stream 2: Temporal Transformer
        self.transformer = TemporalTransformer(
            in_channels=9,
            seq_len=500,
            d_model=128,
            nhead=8,
            num_layers=4,
            dim_feedforward=512,
            dropout=0.1,
            output_dim=256
        )
        
        # Stream 3: Virtual Skeleton ST-GCN
        self.stgcn = VirtualSkeletonSTGCN(
            in_channels=3,
            num_nodes=5,
            output_dim=256
        )
        
        # Multi-Stream Fusion
        self.fusion = MultiStreamFusion(
            stream_dims=[256, 256, 256],
            fusion_dims=[512, 256, 128],
            dropout=dropout
        )
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)  # Binary classification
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
        
        # Stream 2: Temporal Transformer
        trans_features = self.transformer(x)  # (batch, 256)
        
        # Stream 3: Virtual Skeleton ST-GCN
        stgcn_features = self.stgcn(x)  # (batch, 256)
        
        # Fusion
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


def test_complete_model():
    """Test complete MultiStage-HyperFall model"""
    print("="*70)
    print("🚀 TESTING COMPLETE MULTISTAGE-HYPERFALL MODEL")
    print("="*70)
    
    # Create model
    model = MultiStageHyperFall(dropout=0.3)
    
    print(f"\n  Complete Architecture:")
    print(f"  ┌─ Input: (batch, 9, 500) IMU data")
    print(f"  ├─ Stream 1: Statistical Features (14 → 256D)")
    print(f"  ├─ Stream 2: Temporal Transformer (→ 256D)")
    print(f"  ├─ Stream 3: Virtual Skeleton ST-GCN (→ 256D) [NOVEL]")
    print(f"  ├─ Fusion: 768D → 128D")
    print(f"  └─ Classifier: 128D → 1 (fall probability)")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params*4/1024/1024:.2f} MB (FP32)")
    
    # Test forward pass
    print("\n" + "="*70)
    print("🧪 TESTING FORWARD PASS")
    print("="*70)
    
    batch_size = 8
    x = torch.randn(batch_size, 9, 500)
    
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)
    
    print(f"\n  Input: {x.shape}")
    print(f"  Output logits: {logits.shape}")
    print(f"  Output probabilities: {probs.shape}")
    print(f"  Logits range: [{logits.min():.3f}, {logits.max():.3f}]")
    print(f"  Probabilities range: [{probs.min():.3f}, {probs.max():.3f}]")
    
    # Test with features
    with torch.no_grad():
        logits, features = model(x, return_features=True)
    
    print(f"\n  Intermediate Features:")
    for name, feat in features.items():
        print(f"    {name:15s}: {feat.shape}")
    
    # Test prediction function
    predictions, probabilities = model.predict(x, threshold=0.5)
    print(f"\n  Predictions: {predictions.shape} - {predictions.cpu().numpy()}")
    print(f"  Probabilities: {probabilities.shape}")
    
    # Test with real data
    print("\n" + "="*70)
    print("📊 TESTING WITH REAL DATA")
    print("="*70)
    
    import sys
    import os
    parent_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, parent_dir)
    from sisfall_loader import SisFallLoader
    
    # Load small batch
    data_dir = 'C:/Users/rohit/Desktop/fall-detection-new/SisFall_dataset'
    loader = SisFallLoader(
        data_dir=data_dir,
        window_size=500,
        overlap=0.5,
        lowpass_cutoff=20.0
    )
    
    available_subjects = sorted([d for d in os.listdir(data_dir) 
                                if os.path.isdir(os.path.join(data_dir, d))])
    test_subjects = available_subjects[:1]  # 1 subject
    
    print(f"\n  Loading {len(test_subjects)} subjects...")
    X, y, subjects = loader.load_all_data(subjects=test_subjects)
    
    print(f"  Loaded {len(X):,} windows")
    print(f"  ADL: {(y==0).sum():,}, Fall: {(y==1).sum():,}")
    
    # Test on real data
    X_torch = torch.FloatTensor(X[:32])  # 32 windows
    y_torch = torch.FloatTensor(y[:32])
    
    with torch.no_grad():
        logits_real = model(X_torch)
        probs_real = torch.sigmoid(logits_real).squeeze()
        preds_real = (probs_real > 0.5).float()
    
    print(f"\n  Real data input: {X_torch.shape}")
    print(f"  Output probabilities: {probs_real.shape}")
    print(f"  Mean probability: {probs_real.mean():.3f}")
    print(f"  Std probability: {probs_real.std():.3f}")
    
    # Random baseline accuracy
    accuracy = (preds_real.cpu().numpy() == y_torch.numpy()).mean()
    print(f"  Random accuracy: {accuracy*100:.2f}% (untrained model)")
    
    print("\n" + "="*70)
    print("✅ COMPLETE MODEL READY FOR TRAINING!")
    print("="*70)
    print(f"\n  Model: MultiStage-HyperFall")
    print(f"  Parameters: {total_params:,}")
    print(f"  Target Accuracy: 98%+")
    print(f"  Next: Train on full dataset")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    test_complete_model()





