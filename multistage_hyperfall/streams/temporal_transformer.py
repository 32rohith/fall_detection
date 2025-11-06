"""
Temporal Transformer Stream for Fall Detection
===============================================

Stream 2 of MultiStage-HyperFall

Multi-head self-attention transformer for temporal sequence modeling:
- Sinusoidal positional encoding for temporal awareness
- Multi-head attention (8 heads) for different temporal patterns
- Layer normalization and residual connections
- 4 transformer encoder layers for deep temporal understanding

Output: 256D temporal feature vector
"""

import numpy as np
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal sequences
    
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x with positional encoding added
        """
        return x + self.pe[:, :x.size(1), :]


class TemporalTransformer(nn.Module):
    """
    Temporal Transformer for fall detection
    
    Architecture:
    - Input: (batch, 9, 500) sensor data
    - Conv1D embedding: 9 → 128 channels
    - Positional encoding
    - 4x Transformer encoder layers (128D, 8 heads)
    - Global average pooling
    - Output: 256D feature vector
    
    Args:
        in_channels: Input channels (9 for SisFall)
        seq_len: Sequence length (500 for 2.5s @ 200Hz)
        d_model: Transformer dimension (128)
        nhead: Number of attention heads (8)
        num_layers: Number of transformer layers (4)
        dim_feedforward: FFN hidden dimension (512)
        dropout: Dropout rate (0.1)
        output_dim: Output feature dimension (256)
    """
    
    def __init__(self, 
                 in_channels=9,
                 seq_len=500,
                 d_model=128,
                 nhead=8,
                 num_layers=4,
                 dim_feedforward=512,
                 dropout=0.1,
                 output_dim=256):
        super().__init__()
        
        self.d_model = d_model
        
        # Input embedding: Conv1D to project channels to d_model
        self.input_embedding = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: (batch, 9, 500) sensor data
        
        Returns:
            features: (batch, 256) temporal features
        """
        # Input embedding
        x = self.input_embedding(x)  # (batch, d_model, 500)
        
        # Transpose for transformer: (batch, seq_len, d_model)
        x = x.transpose(1, 2)  # (batch, 500, d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x)  # (batch, 500, d_model)
        
        # Layer normalization
        x = self.norm(x)
        
        # Global average pooling over time
        x = x.mean(dim=1)  # (batch, d_model)
        
        # Output projection
        features = self.output_proj(x)  # (batch, 256)
        
        return features


def test_temporal_transformer():
    """Test temporal transformer"""
    print("="*70)
    print("🧪 TESTING TEMPORAL TRANSFORMER")
    print("="*70)
    
    # Create model
    model = TemporalTransformer(
        in_channels=9,
        seq_len=500,
        d_model=128,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.1,
        output_dim=256
    )
    
    print(f"\n  Model Architecture:")
    print(f"  - Input: (batch, 9, 500)")
    print(f"  - Embedding: Conv1D 9→128")
    print(f"  - Positional Encoding: Sinusoidal")
    print(f"  - Transformer: 4 layers, 8 heads, 128D")
    print(f"  - Output: (batch, 256)")
    
    # Test forward pass
    batch_size = 32
    x = torch.randn(batch_size, 9, 500)
    
    with torch.no_grad():
        features = model(x)
    
    print(f"\n  Test Input: {x.shape}")
    print(f"  Test Output: {features.shape}")
    print(f"  Output range: [{features.min():.3f}, {features.max():.3f}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params*4/1024/1024:.2f} MB (FP32)")
    
    # Test with actual data
    print("\n" + "="*70)
    print("📊 TESTING WITH REAL DATA")
    print("="*70)
    
    import sys
    import os
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    
    # Test on real data
    X_torch = torch.FloatTensor(X[:100])  # First 100 windows
    
    with torch.no_grad():
        features_real = model(X_torch)
    
    print(f"\n  Real data shape: {X_torch.shape}")
    print(f"  Features shape: {features_real.shape}")
    print(f"  Features mean: {features_real.mean():.3f}")
    print(f"  Features std: {features_real.std():.3f}")
    
    print("\n" + "="*70)
    print("✅ TEMPORAL TRANSFORMER READY!")
    print("="*70)
    print(f"\n  Next: Build Virtual Skeleton ST-GCN")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    test_temporal_transformer()





