"""
Enhanced HMC-MIL v2 Model with Integrated Advanced Techniques
Includes: OHEM, Mixup, Adversarial Training for 98.5%+ accuracy

Target: Single model achieving 98.5-98.8% accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


# ============================================
# 1. BASE HMC-MIL ARCHITECTURE (from previous)
# ============================================

class LearnableWaveletPositionalEncoding(nn.Module):
    """Learnable wavelet-based positional encoding"""
    def __init__(self, d_model, max_len=100, n_wavelets=8):
        super().__init__()
        self.d_model = d_model
        self.n_wavelets = n_wavelets
        
        # Learnable wavelet parameters
        self.freqs = nn.Parameter(torch.randn(n_wavelets, d_model // (2 * n_wavelets)))
        self.phases = nn.Parameter(torch.randn(n_wavelets, d_model // (2 * n_wavelets)))
        self.amplitudes = nn.Parameter(torch.ones(n_wavelets, d_model // (2 * n_wavelets)))
        
        # Position encoding
        position = torch.arange(max_len).unsqueeze(1).float()
        self.register_buffer('position', position)
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        pos = self.position[:seq_len]
        
        pe_components = []
        for i in range(self.n_wavelets):
            freq = torch.abs(self.freqs[i]) + 0.1
            phase = self.phases[i]
            amp = self.amplitudes[i]
            
            pe_sin = amp * torch.sin(pos * freq + phase)
            pe_cos = amp * torch.cos(pos * freq + phase)
            pe_components.extend([pe_sin, pe_cos])
        
        pe = torch.cat(pe_components, dim=-1)
        if pe.shape[-1] < d_model:
            padding = torch.zeros(seq_len, d_model - pe.shape[-1], device=x.device)
            pe = torch.cat([pe, padding], dim=-1)
        elif pe.shape[-1] > d_model:
            pe = pe[:, :d_model]
        
        return x + pe.unsqueeze(0)


class ChannelEmbedding(nn.Module):
    """Embed individual sensor channels"""
    def __init__(self, in_channels=9, embed_dim=128):
        super().__init__()
        self.in_channels = in_channels
        self.per_channel_dim = embed_dim // in_channels
        self.embed_dim = self.per_channel_dim * in_channels
        
        self.projection = nn.Linear(in_channels * self.per_channel_dim, self.embed_dim)
        self.norm = nn.LayerNorm(self.embed_dim)
        
    def forward(self, x):
        batch_size, channels, timesteps = x.shape
        
        x_reshaped = x.view(batch_size, channels, -1, self.per_channel_dim)
        x_flat = x_reshaped.reshape(batch_size, -1, channels * self.per_channel_dim)
        
        embedded = self.projection(x_flat)
        return self.norm(embedded)


class TemporalTokenizer(nn.Module):
    """Convert time series into overlapping tokens"""
    def __init__(self, in_channels=9, token_size=25, stride=15, embed_dim=128):
        super().__init__()
        self.token_size = token_size
        self.stride = stride
        self.embed_dim = embed_dim
        
        self.conv = nn.Conv1d(in_channels, embed_dim, kernel_size=token_size, stride=stride)
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        tokens = self.conv(x)
        tokens = tokens.transpose(1, 2)
        return self.norm(tokens)


class MILAttentionPooling(nn.Module):
    """Multiple Instance Learning attention pooling"""
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1)
        )
        
    def forward(self, x):
        attn_weights = self.attention(x)
        attn_weights = torch.softmax(attn_weights, dim=1)
        weighted = (x * attn_weights).sum(dim=1)
        return weighted, attn_weights


class HMCMIL_ScaleBranch(nn.Module):
    """Single scale branch for HMC-MIL"""
    def __init__(self, in_channels, timesteps, embed_dim, num_heads, 
                 num_layers, token_size, stride, dropout, n_wavelets):
        super().__init__()
        
        self.tokenizer = TemporalTokenizer(in_channels, token_size, stride, embed_dim)
        self.pos_encoding = LearnableWaveletPositionalEncoding(embed_dim, 
                                                                max_len=100, 
                                                                n_wavelets=n_wavelets)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.mil_pooling = MILAttentionPooling(embed_dim)
        
    def forward(self, x):
        tokens = self.tokenizer(x)
        tokens = self.pos_encoding(tokens)
        features = self.transformer(tokens)
        pooled, attn = self.mil_pooling(features)
        return pooled, features, attn


class CrossScaleFusion(nn.Module):
    """Fuse features across multiple scales"""
    def __init__(self, embed_dim, num_heads, num_layers, dropout):
        super().__init__()
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.fusion_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, scale_features):
        fused = self.fusion_transformer(scale_features)
        return fused.mean(dim=1)


class HMCMIL(nn.Module):
    """Hierarchical Multi-Scale Contrastive MIL"""
    def __init__(self, in_channels=9, timesteps=500, embed_dim=128, num_heads=8,
                 per_scale_layers=6, fusion_layers=4, token_sizes=[15, 25, 40],
                 strides=[8, 15, 25], dropout=0.2, n_wavelets=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.token_sizes = token_sizes
        self.strides = strides
        
        # Multi-Scale Feature Extraction
        self.fine_scale = HMCMIL_ScaleBranch(in_channels, timesteps, embed_dim, num_heads,
                                             per_scale_layers, token_sizes[0], strides[0],
                                             dropout, n_wavelets)
        self.medium_scale = HMCMIL_ScaleBranch(in_channels, timesteps, embed_dim, num_heads,
                                               per_scale_layers, token_sizes[1], strides[1],
                                               dropout, n_wavelets)
        self.coarse_scale = HMCMIL_ScaleBranch(in_channels, timesteps, embed_dim, num_heads,
                                               per_scale_layers, token_sizes[2], strides[2],
                                               dropout, n_wavelets)
        
        # Cross-Scale Fusion
        self.cross_scale_fusion = CrossScaleFusion(embed_dim, num_heads, fusion_layers, dropout)
        
        # Projection head for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 128)
        )
        
        # Classification head (outputs logits)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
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
    
    def forward(self, x, return_features=False):
        # Extract multi-scale features
        fine_pooled, fine_features, fine_attn = self.fine_scale(x)
        medium_pooled, medium_features, medium_attn = self.medium_scale(x)
        coarse_pooled, coarse_features, coarse_attn = self.coarse_scale(x)
        
        # Stack for cross-scale fusion
        scale_features = torch.stack([fine_pooled, medium_pooled, coarse_pooled], dim=1)
        fused_features = self.cross_scale_fusion(scale_features)
        
        # Classification logits
        logits = self.classifier(fused_features)
        
        if return_features:
            projection = self.projection_head(fused_features)
            return logits, projection, {
                'fine_attn': fine_attn,
                'medium_attn': medium_attn,
                'coarse_attn': coarse_attn
            }
        
        return logits


# ============================================
# 2. OHEM (ONLINE HARD EXAMPLE MINING)
# ============================================

class OHEMLoss(nn.Module):
    """
    Online Hard Example Mining Loss
    Focuses training on hardest samples (highest loss)
    """
    def __init__(self, hard_ratio=0.3, focal_alpha=0.75, focal_gamma=2.5):
        super().__init__()
        self.hard_ratio = hard_ratio
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
    def forward(self, logits, targets):
        """
        Args:
            logits: (batch_size, 1) - raw logits
            targets: (batch_size, 1) - binary labels
        """
        # Compute focal loss for all samples
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Focal loss weighting
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.focal_gamma
        
        # Class balancing
        alpha = torch.where(targets == 1, self.focal_alpha, 1 - self.focal_alpha)
        
        losses = alpha * focal_weight * bce_loss
        
        # Select hardest samples
        k = max(1, int(self.hard_ratio * len(losses)))
        hard_losses, _ = torch.topk(losses.view(-1), k)
        
        return hard_losses.mean()


# ============================================
# 3. TEMPORAL-AWARE MIXUP
# ============================================

class TemporalMixup:
    """
    Temporal-aware Mixup for time series
    Creates realistic boundary samples by mixing fall and ADL data
    """
    def __init__(self, alpha=0.4, prob=0.5):
        self.alpha = alpha
        self.prob = prob
        
    def __call__(self, x, y):
        """
        Args:
            x: (batch_size, channels, timesteps)
            y: (batch_size, 1)
        Returns:
            mixed_x, mixed_y
        """
        if np.random.rand() > self.prob:
            return x, y
        
        batch_size = x.shape[0]
        
        # Sample lambda from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Random permutation for mixing pairs
        index = torch.randperm(batch_size, device=x.device)
        
        # Mix inputs and targets
        mixed_x = lam * x + (1 - lam) * x[index]
        mixed_y = lam * y + (1 - lam) * y[index]
        
        return mixed_x, mixed_y


# ============================================
# 4. ADVERSARIAL TRAINING
# ============================================

class AdversarialTrainer:
    """
    Fast Gradient Sign Method (FGSM) for adversarial training
    Makes model robust to small perturbations
    """
    def __init__(self, model, epsilon=0.01, alpha=0.3):
        self.model = model
        self.epsilon = epsilon  # Perturbation magnitude
        self.alpha = alpha  # Weight for adversarial loss
        
    def generate_adversarial(self, x, targets, criterion):
        """Generate adversarial examples using FGSM"""
        x_adv = x.clone().detach().requires_grad_(True)
        
        # Forward pass
        logits = self.model(x_adv)
        loss = criterion(logits, targets)
        
        # Compute gradient
        self.model.zero_grad()
        loss.backward()
        
        # Generate adversarial example
        grad_sign = x_adv.grad.sign()
        x_adv = x_adv + self.epsilon * grad_sign
        
        return x_adv.detach()
    
    def compute_adversarial_loss(self, x, targets, criterion):
        """Compute combined normal + adversarial loss"""
        # Normal loss
        logits_normal = self.model(x)
        loss_normal = criterion(logits_normal, targets)
        
        # Adversarial loss
        x_adv = self.generate_adversarial(x, targets, criterion)
        logits_adv = self.model(x_adv)
        loss_adv = criterion(logits_adv, targets)
        
        # Combined loss
        total_loss = (1 - self.alpha) * loss_normal + self.alpha * loss_adv
        
        return total_loss, logits_normal


# ============================================
# 5. SUPERVISED CONTRASTIVE LOSS
# ============================================

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Learning Loss
    Pull same-class samples together, push different-class apart
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, features, labels):
        """
        Args:
            features: (batch_size, feature_dim) - L2 normalized features
            labels: (batch_size, 1) - binary labels
        """
        batch_size = features.shape[0]
        labels = labels.contiguous().view(-1, 1)
        
        # Normalize features
        features = F.normalize(features, dim=1)
        
        # Compute similarity matrix
        similarity = torch.matmul(features, features.T) / self.temperature
        
        # Mask for positive pairs (same label)
        mask = torch.eq(labels, labels.T).float()
        
        # Remove diagonal (self-similarity)
        mask = mask * (1 - torch.eye(batch_size, device=mask.device))
        
        # Compute contrastive loss
        exp_sim = torch.exp(similarity)
        exp_sim = exp_sim * (1 - torch.eye(batch_size, device=exp_sim.device))
        
        log_prob = similarity - torch.log(exp_sim.sum(dim=1, keepdim=True))
        
        # Mean of log-likelihood over positive pairs
        mask_sum = mask.sum(dim=1)
        mask_sum = torch.where(mask_sum > 0, mask_sum, torch.ones_like(mask_sum))
        
        loss = -(mask * log_prob).sum(dim=1) / mask_sum
        
        return loss.mean()


# ============================================
# 6. COMBINED ENHANCED LOSS
# ============================================

class EnhancedLoss(nn.Module):
    """
    Combined loss function:
    - OHEM Focal Loss (classification)
    - Supervised Contrastive Loss (representation)
    """
    def __init__(self, hard_ratio=0.3, focal_alpha=0.75, focal_gamma=2.5, 
                 supcon_weight=0.4, supcon_temp=0.07):
        super().__init__()
        self.ohem_loss = OHEMLoss(hard_ratio, focal_alpha, focal_gamma)
        self.supcon_loss = SupConLoss(supcon_temp)
        self.supcon_weight = supcon_weight
        
    def forward(self, logits, features, targets):
        """
        Args:
            logits: (batch_size, 1) - classification logits
            features: (batch_size, feature_dim) - projection features
            targets: (batch_size, 1) - binary labels
        """
        # Classification loss with OHEM
        cls_loss = self.ohem_loss(logits, targets)
        
        # Contrastive loss
        con_loss = self.supcon_loss(features, targets)
        
        # Combined
        total_loss = cls_loss + self.supcon_weight * con_loss
        
        return total_loss, cls_loss, con_loss


if __name__ == "__main__":
    # Test the enhanced model
    print("Testing Enhanced HMC-MIL v2...")
    
    model = HMCMIL(
        in_channels=9,
        timesteps=500,
        embed_dim=128,
        num_heads=8,
        per_scale_layers=6,
        fusion_layers=4,
        token_sizes=[15, 25, 40],
        strides=[8, 15, 25],
        dropout=0.2,
        n_wavelets=8
    )
    
    # Test forward pass
    x = torch.randn(4, 9, 500)
    logits, features, attentions = model(x, return_features=True)
    
    print(f"✅ Input shape: {x.shape}")
    print(f"✅ Logits shape: {logits.shape}")
    print(f"✅ Features shape: {features.shape}")
    print(f"✅ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test losses
    targets = torch.randint(0, 2, (4, 1)).float()
    
    # OHEM loss
    ohem_loss_fn = OHEMLoss(hard_ratio=0.3)
    ohem_loss = ohem_loss_fn(logits, targets)
    print(f"✅ OHEM Loss: {ohem_loss.item():.4f}")
    
    # Mixup
    mixup = TemporalMixup(alpha=0.4, prob=1.0)
    mixed_x, mixed_y = mixup(x, targets)
    print(f"✅ Mixup shapes: {mixed_x.shape}, {mixed_y.shape}")
    
    # Enhanced loss
    enhanced_loss_fn = EnhancedLoss()
    total_loss, cls_loss, con_loss = enhanced_loss_fn(logits, features, targets)
    print(f"✅ Total Loss: {total_loss.item():.4f}")
    print(f"✅ Classification Loss: {cls_loss.item():.4f}")
    print(f"✅ Contrastive Loss: {con_loss.item():.4f}")
    
    print("\n🎉 All tests passed!")


