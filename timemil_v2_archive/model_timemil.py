"""
TimeMIL: Time-Aware Multiple Instance Learning for Fall Detection
Paper: "TimeMIL: Advancing Multivariate Time Series Classification via a Time-Aware Multiple Instance Learning" (2024)
arXiv: 2405.03140

Novel Contributions:
1. Reformulates time series classification as Multiple Instance Learning (MIL)
2. Learnable Wavelet Positional Encoding (LWPE) instead of sinusoidal
3. Automatic localization of critical fall moments
4. Outperforms 26 SOTA methods including transformers, CNNs, RNNs

Architecture:
Input: (batch, channels, timesteps) → (batch, 9, 500)
1. Channel-wise embedding
2. Temporal tokenization with overlap
3. Wavelet-based positional encoding (learnable)
4. Multi-head self-attention transformer
5. MIL aggregation (attention pooling over tokens)
6. Binary classification

Key Innovation: Each time window is a "bag", each token is an "instance"
The model learns which temporal "instances" are most indicative of falls
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class LearnableWaveletPositionalEncoding(nn.Module):
    """
    Learnable Wavelet Positional Encoding (LWPE)
    
    Instead of fixed sinusoidal encoding, uses learnable wavelet functions
    to capture multi-scale temporal patterns.
    
    Key idea: Different frequencies capture different temporal dynamics
    - High freq: Fast movements (fall impact)
    - Low freq: Slow movements (walking, standing)
    """
    def __init__(self, d_model, max_len=5000, n_wavelets=8):
        super().__init__()
        self.d_model = d_model
        self.n_wavelets = n_wavelets
        
        # Learnable wavelet parameters
        self.wavelet_scales = nn.Parameter(torch.randn(n_wavelets))
        self.wavelet_translations = nn.Parameter(torch.randn(n_wavelets))
        self.wavelet_weights = nn.Parameter(torch.randn(d_model, n_wavelets))
        
        # Position indices
        position = torch.arange(max_len).unsqueeze(1).float()
        self.register_buffer('position', position)
        
        # Learnable scaling factor
        self.scale = nn.Parameter(torch.ones(1))
    
    def morlet_wavelet(self, t, scale, translation):
        """
        Morlet wavelet: ψ(t) = exp(i*ω*t) * exp(-t²/2)
        Real part: cos(ω*t) * exp(-t²/2)
        """
        t_scaled = (t - translation) / (scale + 1e-8)
        envelope = torch.exp(-0.5 * t_scaled ** 2)
        oscillation = torch.cos(5.0 * t_scaled)  # ω=5 for Morlet
        return envelope * oscillation
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x + wavelet_encoding: (batch, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape
        
        # Generate wavelets for each position
        pos = self.position[:seq_len, :]  # (seq_len, 1)
        
        # Compute wavelet features
        wavelets = []
        for i in range(self.n_wavelets):
            scale = F.softplus(self.wavelet_scales[i])  # Ensure positive
            translation = self.wavelet_translations[i]
            wavelet = self.morlet_wavelet(pos, scale, translation)
            wavelets.append(wavelet)
        
        wavelets = torch.stack(wavelets, dim=-1)  # (seq_len, 1, n_wavelets)
        wavelets = wavelets.squeeze(1)  # (seq_len, n_wavelets)
        
        # Project wavelets to d_model dimensions
        wavelet_encoding = torch.matmul(wavelets, self.wavelet_weights.T)  # (seq_len, d_model)
        wavelet_encoding = wavelet_encoding.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Add to input with learnable scale
        return x + self.scale * wavelet_encoding


class ChannelEmbedding(nn.Module):
    """
    Embed each sensor channel independently then fuse
    
    For SisFall: 9 channels (ADXL345_XYZ, ITG3200_XYZ, MMA8451Q_XYZ)
    Each channel has unique characteristics that need separate embedding
    """
    def __init__(self, in_channels=9, embed_dim=64):
        super().__init__()
        
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        # Calculate per-channel embedding dimension
        self.per_channel_dim = 16  # Fixed dimension per channel
        
        # Independent 1D convolution for each channel
        self.channel_convs = nn.ModuleList([
            nn.Conv1d(1, self.per_channel_dim, kernel_size=7, padding=3)
            for _ in range(in_channels)
        ])
        
        # Project concatenated channels to target embed_dim
        self.projection = nn.Conv1d(in_channels * self.per_channel_dim, embed_dim, kernel_size=1)
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        """
        Args:
            x: (batch, 9, 500)
        Returns:
            embedded: (batch, 500, embed_dim)
        """
        batch_size = x.size(0)
        
        # Process each channel separately
        channel_embeddings = []
        for i, conv in enumerate(self.channel_convs):
            channel_data = x[:, i:i+1, :]  # (batch, 1, 500)
            channel_embed = F.relu(conv(channel_data))  # (batch, per_channel_dim, 500)
            channel_embeddings.append(channel_embed)
        
        # Concatenate channel embeddings
        fused = torch.cat(channel_embeddings, dim=1)  # (batch, 9*per_channel_dim, 500)
        
        # Project to target dimension
        fused = self.projection(fused)  # (batch, embed_dim, 500)
        fused = fused.permute(0, 2, 1)  # (batch, 500, embed_dim)
        
        return self.norm(fused)


class TemporalTokenizer(nn.Module):
    """
    Convert continuous time series into discrete tokens with overlap
    
    Key insight: Overlapping tokens capture transitions between states
    Example: Standing → Falling → Impact needs overlapping windows
    """
    def __init__(self, token_size=25, stride=15, embed_dim=64):
        """
        Args:
            token_size: Size of each token (25 = 0.125s at 200Hz)
            stride: Stride between tokens (15 = 0.075s, 40% overlap)
            embed_dim: Embedding dimension
        """
        super().__init__()
        self.token_size = token_size
        self.stride = stride
        
        # Token-level processing
        self.token_encoder = nn.Sequential(
            nn.Linear(token_size * embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim)
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, 500, embed_dim) - continuous embeddings
        Returns:
            tokens: (batch, num_tokens, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # Extract overlapping tokens
        tokens = []
        for i in range(0, seq_len - self.token_size + 1, self.stride):
            token = x[:, i:i+self.token_size, :]  # (batch, token_size, embed_dim)
            token = token.reshape(batch_size, -1)  # (batch, token_size * embed_dim)
            token = self.token_encoder(token)  # (batch, embed_dim)
            tokens.append(token)
        
        tokens = torch.stack(tokens, dim=1)  # (batch, num_tokens, embed_dim)
        
        return tokens


class MILAttentionPooling(nn.Module):
    """
    Multiple Instance Learning Attention Pooling
    
    Key innovation: Not all tokens are equally important
    - Fall tokens should have HIGH attention weights
    - ADL tokens should have LOW attention weights
    
    This provides INTERPRETABILITY: we can visualize which tokens triggered detection
    """
    def __init__(self, embed_dim):
        super().__init__()
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1)
        )
        
        # Gated attention (learnable focus)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Sigmoid()
        )
    
    def forward(self, tokens):
        """
        Args:
            tokens: (batch, num_tokens, embed_dim)
        Returns:
            bag_representation: (batch, embed_dim)
            attention_weights: (batch, num_tokens) - for interpretability
        """
        batch_size, num_tokens, embed_dim = tokens.shape
        
        # Compute attention scores
        attn_scores = self.attention(tokens)  # (batch, num_tokens, 1)
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, num_tokens, 1)
        
        # Compute gating
        gate_weights = self.gate(tokens)  # (batch, num_tokens, embed_dim//2)
        
        # Weighted aggregation
        # High-attention tokens contribute more to the final representation
        weighted_tokens = tokens * attn_weights  # (batch, num_tokens, embed_dim)
        bag_representation = weighted_tokens.sum(dim=1)  # (batch, embed_dim)
        
        return bag_representation, attn_weights.squeeze(-1)


class TimeMILTransformer(nn.Module):
    """
    Complete TimeMIL Architecture for Fall Detection
    
    Pipeline:
    1. Channel Embedding (9 sensors → 64-dim embeddings)
    2. Temporal Tokenization (500 timesteps → ~33 tokens)
    3. Wavelet Positional Encoding (learnable multi-scale)
    4. Transformer Encoder (capture token relationships)
    5. MIL Attention Pooling (aggregate important tokens)
    6. Classification (fall vs non-fall)
    """
    def __init__(self,
                 in_channels=9,
                 timesteps=500,
                 embed_dim=128,
                 num_heads=8,
                 num_layers=6,
                 token_size=25,
                 stride=15,
                 dropout=0.2,
                 n_wavelets=8):
        super().__init__()
        
        self.in_channels = in_channels
        self.timesteps = timesteps
        self.embed_dim = embed_dim
        
        # 1. Channel Embedding
        self.channel_embedding = ChannelEmbedding(in_channels, embed_dim)
        
        # 2. Temporal Tokenization
        self.tokenizer = TemporalTokenizer(token_size, stride, embed_dim)
        
        # Calculate number of tokens
        self.num_tokens = (timesteps - token_size) // stride + 1
        
        # 3. Learnable Wavelet Positional Encoding
        self.pos_encoding = LearnableWaveletPositionalEncoding(
            embed_dim, max_len=self.num_tokens, n_wavelets=n_wavelets
        )
        
        # 4. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 5. MIL Attention Pooling
        self.mil_pooling = MILAttentionPooling(embed_dim)
        
        # 6. Classification Head (outputs logits, not probabilities)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
            # No Sigmoid - loss function will handle it
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_attention=False):
        """
        Args:
            x: (batch, 9, 500) - raw sensor data
            return_attention: If True, return attention weights for visualization
        
        Returns:
            output: (batch, 1) - fall probability
            attention_weights (optional): (batch, num_tokens) - token importance
        """
        # 1. Channel Embedding
        embedded = self.channel_embedding(x)  # (batch, 500, embed_dim)
        
        # 2. Temporal Tokenization
        tokens = self.tokenizer(embedded)  # (batch, num_tokens, embed_dim)
        
        # 3. Wavelet Positional Encoding
        tokens = self.pos_encoding(tokens)  # (batch, num_tokens, embed_dim)
        
        # 4. Transformer Encoding
        encoded_tokens = self.transformer(tokens)  # (batch, num_tokens, embed_dim)
        
        # 5. MIL Attention Pooling
        bag_repr, attention_weights = self.mil_pooling(encoded_tokens)
        
        # 6. Classification
        output = self.classifier(bag_repr)  # (batch, 1)
        
        if return_attention:
            return output, attention_weights
        return output
    
    def localize_fall_moment(self, x):
        """
        Identify which temporal region triggered the fall detection
        
        Returns:
            fall_start_time: Start of fall (in timesteps)
            fall_end_time: End of fall (in timesteps)
            attention_scores: Importance of each token
        """
        with torch.no_grad():
            output, attention_weights = self.forward(x, return_attention=True)
            
            # Find tokens with highest attention
            attention_scores = attention_weights[0].cpu().numpy()
            
            # Threshold: tokens with >2x mean attention
            threshold = attention_scores.mean() * 2
            critical_tokens = np.where(attention_scores > threshold)[0]
            
            if len(critical_tokens) > 0:
                # Convert token indices to timesteps
                fall_start_time = critical_tokens[0] * self.tokenizer.stride
                fall_end_time = critical_tokens[-1] * self.tokenizer.stride + self.tokenizer.token_size
            else:
                fall_start_time = 0
                fall_end_time = self.timesteps
            
            return fall_start_time, fall_end_time, attention_scores


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("Testing TimeMIL for Fall Detection...")
    print("="*80)
    
    # Create model
    model = TimeMILTransformer(
        in_channels=9,
        timesteps=500,
        embed_dim=128,
        num_heads=8,
        num_layers=6,
        token_size=25,
        stride=15,
        dropout=0.2,
        n_wavelets=8
    )
    
    n_params = count_parameters(model)
    print(f"Model Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"Number of Tokens: {model.num_tokens}")
    print(f"Token Size: {25} timesteps (0.125s at 200Hz)")
    print(f"Token Overlap: 40%")
    
    # Test forward pass
    x = torch.randn(4, 9, 500)
    output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test attention visualization
    output, attention = model(x, return_attention=True)
    print(f"Attention weights shape: {attention.shape}")
    print(f"Attention weights (first sample): min={attention[0].min():.4f}, max={attention[0].max():.4f}")
    
    # Test fall localization
    fall_start, fall_end, scores = model.localize_fall_moment(x[:1])
    print(f"\nFall Localization Test:")
    print(f"  Detected fall region: timesteps {fall_start}-{fall_end}")
    print(f"  Duration: {(fall_end - fall_start) / 200:.3f} seconds")
    
    print("\n✅ TimeMIL model test passed!")
    print("="*80)

