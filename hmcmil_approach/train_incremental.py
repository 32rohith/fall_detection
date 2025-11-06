"""
Incremental Training Strategy for HMC-MIL
==========================================

Phase 1: OHEM Only (Conservative) - Target: 96.0-96.5%
- OHEM: Top 50% hardest samples (conservative)
- No Mixup
- No Adversarial
- Keep SupCon for representation learning
- Estimated time: 2 hours (30 epochs)

This incremental approach is safer and more effective than 
applying all techniques at once.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from data_preprocessing import SisFallPreprocessor
from data_augmentation import TimeSeriesAugmentation
from model_hmcmil import HMCMIL

# ============================================================
# Supervised Contrastive Loss
# ============================================================

class SupConLoss(nn.Module):
    """Supervised Contrastive Learning Loss"""
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, features, labels):
        """
        Args:
            features: [batch_size, feature_dim]
            labels: [batch_size]
        """
        device = features.device
        batch_size = features.shape[0]
        
        if batch_size < 2:
            return torch.tensor(0.0, device=device)
        
        # Normalize features
        features = F.normalize(features, dim=1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # Create mask for positive pairs
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        
        # Remove diagonal (self-similarity)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # Compute log_prob
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        
        # Compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-12)
        
        # Loss
        loss = -mean_log_prob_pos.mean()
        
        return loss

# ============================================================
# OHEM (Online Hard Example Mining) - CONSERVATIVE
# ============================================================

class OHEMSampler:
    """Conservative OHEM: Focus on top 50% hardest samples"""
    def __init__(self, keep_ratio=0.5):  # 50% instead of 30%
        self.keep_ratio = keep_ratio
    
    def sample(self, loss_per_sample):
        """Select hardest samples based on loss"""
        num_samples = loss_per_sample.size(0)
        num_keep = max(1, int(num_samples * self.keep_ratio))
        
        # Get indices of hardest samples
        _, indices = torch.topk(loss_per_sample, num_keep, largest=True)
        
        return indices

# ============================================================
# Combined Loss with OHEM
# ============================================================

class CombinedLossWithOHEM(nn.Module):
    """Classification + Contrastive Loss with OHEM"""
    def __init__(self, alpha=0.7, gamma=2.5, temperature=0.07, ohem_ratio=0.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.supcon = SupConLoss(temperature=temperature)
        self.ohem_sampler = OHEMSampler(keep_ratio=ohem_ratio)
        
    def forward(self, logits, features, targets):
        """
        Args:
            logits: [batch_size, 1]
            features: [batch_size, feature_dim]
            targets: [batch_size, 1] or [batch_size]
        """
        # Ensure correct shapes
        logits = logits.view(-1)
        targets = targets.view(-1).float()
        
        # Compute per-sample focal loss for OHEM
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        # Per-sample focal loss
        focal_loss_per_sample = focal_weight * bce_loss
        
        # Apply OHEM - select hardest samples
        hard_indices = self.ohem_sampler.sample(focal_loss_per_sample.detach())
        
        # Classification loss on hard samples only
        cls_loss = focal_loss_per_sample[hard_indices].mean()
        
        # Contrastive loss on ALL samples (for better representation)
        con_loss = self.supcon(features, targets.long())
        
        # Combined loss
        total_loss = self.alpha * cls_loss + (1 - self.alpha) * con_loss
        
        return total_loss, cls_loss.item(), con_loss.item()

# ============================================================
# Dataset with Light Augmentation
# ============================================================

class AugmentedDataset(Dataset):
    """Dataset with light augmentation"""
    def __init__(self, X, y, augment=False, aug_prob=0.3):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.augment = augment
        self.augmenter = TimeSeriesAugmentation(aug_prob=aug_prob) if augment else None
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        
        if self.augment and self.augmenter is not None:
            x_np = x.numpy()
            x_aug = self.augmenter(x_np)
            x = torch.FloatTensor(x_aug)
        
        return x, y

# ============================================================
# Incremental Trainer (Phase 1: OHEM Only)
# ============================================================

class IncrementalTrainer:
    """Phase 1: Conservative OHEM training"""
    def __init__(self, model, train_loader, val_loader, test_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        
        # Loss function with conservative OHEM (50%)
        self.criterion = CombinedLossWithOHEM(
            alpha=0.7,          # Classification weight
            gamma=2.5,          # Focal loss gamma
            temperature=0.07,   # SupCon temperature
            ohem_ratio=0.5      # Keep top 50% hardest (conservative)
        )
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=5e-5,
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )
        
        # AMP
        self.scaler = torch.amp.GradScaler('cuda')
        
        # EMA
        self.ema_model = self._create_ema_model()
        self.ema_decay = 0.999
        
        # Best metrics
        self.best_val_acc = 0
        self.best_test_acc = 0
        self.history = []
        
    def _create_ema_model(self):
        """Create EMA model"""
        ema_model = HMCMIL(
            in_channels=9,
            timesteps=500,
            embed_dim=128,
            num_heads=8,
            per_scale_layers=6,
            fusion_layers=4,
            dropout=0.2,
            n_wavelets=8,
            projection_dim=128
        ).to(self.device)
        
        ema_model.load_state_dict(self.model.state_dict())
        for param in ema_model.parameters():
            param.requires_grad = False
        
        return ema_model
    
    def _update_ema(self):
        """Update EMA model"""
        with torch.no_grad():
            for ema_param, model_param in zip(
                self.ema_model.parameters(),
                self.model.parameters()
            ):
                ema_param.data.mul_(self.ema_decay).add_(
                    model_param.data, alpha=1 - self.ema_decay
                )
    
    def train_epoch(self, epoch):
        """Train one epoch with OHEM"""
        self.model.train()
        
        all_preds = []
        all_targets = []
        all_losses = []
        all_cls_losses = []
        all_con_losses = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for data, targets in pbar:
            data = data.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with AMP
            with torch.amp.autocast('cuda'):
                logits, features = self.model(data, return_features=True)
                loss, cls_loss, con_loss = self.criterion(logits, features, targets)
            
            # Backward pass
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Update EMA
            self._update_ema()
            
            # Metrics
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy().flatten().astype(int))
            all_targets.extend(targets.cpu().numpy().flatten().astype(int))
            all_losses.append(loss.item())
            all_cls_losses.append(cls_loss)
            all_con_losses.append(con_loss)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'cls': f'{cls_loss:.4f}',
                'con': f'{con_loss:.4f}'
            })
        
        # Compute metrics
        train_loss = np.mean(all_losses)
        cls_loss_avg = np.mean(all_cls_losses)
        con_loss_avg = np.mean(all_con_losses)
        train_acc = accuracy_score(all_targets, all_preds)
        train_f1 = f1_score(all_targets, all_preds, zero_division=0)
        
        return train_loss, cls_loss_avg, con_loss_avg, train_acc, train_f1
    
    @torch.no_grad()
    def validate(self):
        """Validate using EMA model"""
        self.ema_model.eval()
        
        all_preds = []
        all_targets = []
        all_probs = []
        all_losses = []
        
        for data, targets in self.val_loader:
            data = data.to(self.device)
            targets = targets.to(self.device)
            
            with torch.amp.autocast('cuda'):
                logits, features = self.ema_model(data, return_features=True)
                loss, _, _ = self.criterion(logits, features, targets)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy().flatten().astype(int))
            all_targets.extend(targets.cpu().numpy().flatten().astype(int))
            all_probs.extend(probs.cpu().numpy().flatten().astype(float))
            all_losses.append(loss.item())
        
        val_loss = np.mean(all_losses)
        val_acc = accuracy_score(all_targets, all_preds)
        val_f1 = f1_score(all_targets, all_preds, zero_division=0)
        val_auc = roc_auc_score(all_targets, all_probs)
        
        return val_loss, val_acc, val_f1, val_auc
    
    @torch.no_grad()
    def test(self):
        """Test using EMA model"""
        self.ema_model.eval()
        
        all_preds = []
        all_targets = []
        
        for data, targets in self.test_loader:
            data = data.to(self.device)
            targets = targets.to(self.device)
            
            with torch.amp.autocast('cuda'):
                logits, _ = self.ema_model(data, return_features=True)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy().flatten().astype(int))
            all_targets.extend(targets.cpu().numpy().flatten().astype(int))
        
        test_acc = accuracy_score(all_targets, all_preds)
        test_prec = precision_score(all_targets, all_preds, zero_division=0)
        test_rec = recall_score(all_targets, all_preds, zero_division=0)
        
        return test_acc, test_prec, test_rec
    
    def train(self, num_epochs=50, patience=20):
        """Main training loop for Phase 1"""
        print("\n" + "="*60)
        print("🚀 Phase 1: Conservative OHEM Training")
        print("="*60)
        print(f"OHEM Ratio: 50% (top hardest samples)")
        print(f"No Mixup | No Adversarial")
        print(f"SupCon: Active for representation learning")
        print(f"Target: 96.0-96.5% accuracy")
        print(f"Estimated time: 2 hours (50 epochs)")
        print("="*60 + "\n")
        
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = torch.cuda.Event(enable_timing=True)
            epoch_end = torch.cuda.Event(enable_timing=True)
            epoch_start.record()
            
            # Train
            train_loss, cls_loss, con_loss, train_acc, train_f1 = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc, val_f1, val_auc = self.validate()
            
            # Test
            test_acc, test_prec, test_rec = self.test()
            
            # Scheduler step
            self.scheduler.step()
            
            epoch_end.record()
            torch.cuda.synchronize()
            epoch_time = epoch_start.elapsed_time(epoch_end) / 1000
            
            # Print metrics
            print(f"\nEpoch {epoch}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
            print(f"          Cls: {cls_loss:.4f} | Con: {con_loss:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}")
            print(f"  Test  - Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.2e}")
            
            # Save history
            self.history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'cls_loss': cls_loss,
                'con_loss': con_loss,
                'train_acc': train_acc,
                'train_f1': train_f1,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_auc': val_auc,
                'test_acc': test_acc,
                'test_prec': test_prec,
                'test_rec': test_rec,
                'lr': self.optimizer.param_groups[0]['lr']
            })
            
            # Check improvement
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_test_acc = test_acc
                patience_counter = 0
                
                # Save checkpoint
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.ema_model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'test_acc': test_acc,
                    'history': self.history
                }
                torch.save(checkpoint, 'results_phase1/best_phase1.pth')
                print(f"  ✅ New best! Val: {val_acc:.4f} | Test: {test_acc:.4f}")
            else:
                patience_counter += 1
                print(f"  ⏳ Patience: {patience_counter}/{patience}")
                
                if patience_counter >= patience:
                    print(f"\n⚠️  Early stopping triggered!")
                    break
        
        print(f"\n" + "="*60)
        print(f"🎉 Phase 1 Complete!")
        print(f"="*60)
        print(f"Best Val Acc: {self.best_val_acc:.4f}")
        print(f"Best Test Acc: {self.best_test_acc:.4f}")
        print(f"="*60 + "\n")
        
        # Save history
        df = pd.DataFrame(self.history)
        df.to_csv('results_phase1/training_history_phase1.csv', index=False)
        
        return self.best_val_acc, self.best_test_acc

# ============================================================
# Main
# ============================================================

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🔧 Using device: {device}")
    
    # Create results directory
    os.makedirs('results_phase1', exist_ok=True)
    
    # Load data
    print("\n📂 Loading SisFall dataset...")
    data_dir = '../SisFall_dataset'
    preprocessor = SisFallPreprocessor(data_dir=data_dir, window_size=500, overlap=0.5)
    
    # Load and balance
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    print(f"  Total: {len(X)} samples, Falls: {y.sum()}/{len(y)}")
    
    # Split data (70/15/15)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.176,  # 0.176 * 0.85 ≈ 0.15
        random_state=42,
        stratify=y_temp
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(X_train_flat)
    
    X_train = scaler.transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
    
    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val:   {X_val.shape[0]} samples")
    print(f"  Test:  {X_test.shape[0]} samples")
    
    # Create datasets with light augmentation
    train_dataset = AugmentedDataset(X_train, y_train, augment=True, aug_prob=0.3)
    val_dataset = AugmentedDataset(X_val, y_val, augment=False)
    test_dataset = AugmentedDataset(X_test, y_test, augment=False)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    
    # Create model
    print("\n🏗️  Creating HMC-MIL model...")
    model = HMCMIL(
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
    
    # Load checkpoint from 95.54% baseline
    checkpoint_path = 'results/best_hmcmil.pth'
    if os.path.exists(checkpoint_path):
        print(f"\n📥 Loading 95.54% baseline checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  ✅ Loaded! Starting from 95.54% accuracy")
    else:
        print(f"\n⚠️  No checkpoint found - training from scratch")
    
    # Create trainer
    trainer = IncrementalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device
    )
    
    # Train Phase 1
    best_val_acc, best_test_acc = trainer.train(num_epochs=50, patience=20)
    
    print("\n" + "="*60)
    print("🎊 PHASE 1 TRAINING COMPLETE!")
    print("="*60)
    print(f"Starting accuracy: 95.54%")
    print(f"Final accuracy:    {best_test_acc*100:.2f}%")
    print(f"Improvement:       +{(best_test_acc - 0.9554)*100:.2f}%")
    print("="*60 + "\n")
    
    if best_test_acc >= 0.965:
        print("✅ Target achieved! Ready for Phase 2 (Mixup)")
    elif best_test_acc >= 0.960:
        print("✅ Good progress! Can proceed to Phase 2")
    else:
        print("⚠️  Below target. Consider extending Phase 1")

if __name__ == '__main__':
    main()

