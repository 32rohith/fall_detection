"""
Enhanced HMC-MIL Model with Attention Output
=============================================
Modified version that returns attention weights for uncertainty-aware ensemble
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Import the original HMCMIL
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
from hmcmil_approach.model_hmcmil import HMCMIL as BaseHMCMIL

class HMCMIL_WithAttention(BaseHMCMIL):
    """
    Enhanced HMC-MIL that can return attention weights and features
    for uncertainty-aware ensemble
    """
    
    def forward(self, x, return_features=False, return_attention=False):
        """
        Forward pass with optional attention and feature returns
        
        Args:
            x: Input tensor [batch, channels, timesteps]
            return_features: If True, return features for contrastive loss
            return_attention: If True, return attention weights for uncertainty
        
        Returns:
            logits: Predictions
            features: (optional) Feature representations
            attention_weights: (optional) Attention distribution
        """
        batch_size = x.size(0)
        
        # Learnable Wavelet Positional Encoding
        pos_encoding = self.lwpe(x)
        x = x + pos_encoding
        
        # Multi-scale processing
        scale_outputs = []
        scale_attentions = []
        
        for scale_idx, (tokenizer, transformer, attn_pool) in enumerate(zip(
            self.scale_tokenizers, self.scale_transformers, self.scale_attention_pools
        )):
            # Tokenize
            tokens = tokenizer(x)  # [batch, num_tokens, embed_dim]
            
            # Transform
            transformed = transformer(tokens)
            
            # Attention pooling (this gives us attention weights!)
            if return_attention:
                # Extract attention weights from the pooling
                attn_weights = F.softmax(attn_pool.attention(transformed), dim=1)
                scale_attentions.append(attn_weights)
            
            pooled = attn_pool(transformed)
            scale_outputs.append(pooled)
        
        # Stack scale outputs
        scale_features = torch.stack(scale_outputs, dim=1)  # [batch, num_scales, embed_dim]
        
        # Cross-scale fusion
        fused_features = self.cross_scale_fusion(scale_features)
        
        # Scale-level attention
        if return_attention:
            scale_attn = F.softmax(self.scale_attention(fused_features), dim=1)
        
        # Global aggregation
        global_features = self.global_attention(fused_features)
        
        # Projection for contrastive learning
        projected_features = self.projection_head(global_features)
        
        # Classification
        logits = self.classifier(global_features)
        
        # Return based on flags
        returns = [logits]
        
        if return_features:
            returns.append(projected_features)
        
        if return_attention:
            # Combine all attention weights
            combined_attention = {
                'token_level': scale_attentions,  # List of attention per scale
                'scale_level': scale_attn if return_attention else None,
                'global': global_features
            }
            returns.append(combined_attention)
        
        return tuple(returns) if len(returns) > 1 else returns[0]

def load_model_with_attention(checkpoint_path, device='cuda'):
    """
    Load a trained HMC-MIL model and wrap it for attention output
    
    Args:
        checkpoint_path: Path to checkpoint
        device: Device to load model on
    
    Returns:
        model: HMC-MIL model with attention output capability
    """
    model = HMCMIL_WithAttention(
        in_channels=9,
        timesteps=500,
        embed_dim=128,
        num_heads=8,
        per_scale_layers=6,
        fusion_layers=4,
        dropout=0.2,
        n_wavelets=8,
        projection_dim=128
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model





