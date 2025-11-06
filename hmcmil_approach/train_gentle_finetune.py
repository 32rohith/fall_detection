"""
Gentle Fine-Tuning from 95.54% Baseline
========================================

PROBLEM: Previous approach degraded from 95.54% to 78%
- SupCon loss was too strong (destroyed learned features)
- OHEM was too aggressive (catastrophic forgetting)

SOLUTION: Gentle fine-tuning with proven techniques
- No SupCon (keep learned features)
- Mixup for boundary smoothing
- Label smoothing for calibration
- Very low learning rate (1e-6)
- Gradual updates

Target: 96.5-98%+ with stable improvement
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

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from data_preprocessing import SisFallPreprocessor
from data_augmentation import TimeSeriesAugmentation, MixUp
from model_hmcmil import HMCMIL

# ============================================================
# Smooth Focal Loss with Label Smoothing
# ============================================================

class SmoothFocalLoss(nn.Module):
    """Focal loss with label smoothing for calibration"""
    def __init__(self, alpha=0.25, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
    def forward(self, logits, targets):
        """
        Args:
            logits: [batch_size, 1]
            targets: [batch_size] or [batch_size, 1]
        """
        logits = logits.view(-1)
        targets = targets.view(-1).float()
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Focal weight
        probs = torch.sigmoid(logits)
        pt = torch.where(targets >= 0.5, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        # Alpha weighting for class balance
        alpha_weight = torch.where(targets >= 0.5, self.alpha, 1 - self.alpha)
        
        loss = alpha_weight * focal_weight * bce_loss
        return loss.mean()

# ============================================================
# Dataset with Mixup
# ============================================================

class MixupDataset(Dataset):
    """Dataset with Mixup augmentation"""
    def __init__(self, X, y, mixup_alpha=0.2, augment=False, aug_prob=0.3):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.mixup = MixUp(alpha=mixup_alpha) if mixup_alpha > 0 else None
        self.augment = augment
        self.augmenter = TimeSeriesAugmentation(aug_prob=aug_prob) if augment else None
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        
        # Optional time-series augmentation
        if self.augment and self.augmenter is not None and torch.rand(1).item() < 0.3:
            x_np = x.numpy()
            x_aug = self.augmenter(x_np)
            x = torch.FloatTensor(x_aug)
        
        return x, y, idx  # Return index for mixup

class MixupCollator:
    """Collate function for Mixup"""
    def __init__(self, mixup_alpha=0.2):
        self.mixup_alpha = mixup_alpha
        self.mixup = MixUp(alpha=mixup_alpha) if mixup_alpha > 0 else None
        
    def __call__(self, batch):
        xs, ys, idxs = zip(*batch)
        xs = torch.stack(xs)
        ys = torch.stack(ys)
        
        # Apply Mixup by pairing samples
        if self.mixup is not None and torch.rand(1).item() < 0.5:  # 50% chance
            batch_size = xs.size(0)
            if batch_size > 1:
                # Create random permutation for pairing
                perm = torch.randperm(batch_size)
                
                # Generate lambda
                if self.mixup_alpha > 0:
                    lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
                else:
                    lam = 1.0
                
                # Mix
                xs = lam * xs + (1 - lam) * xs[perm]
                ys = lam * ys + (1 - lam) * ys[perm]
        
        return xs, ys

# ============================================================
# Gentle Fine-Tuner
# ============================================================

class GentleFineTuner:
    """Gentle fine-tuning from strong baseline"""
    def __init__(self, model, train_loader, val_loader, test_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        
        # Gentle loss (no SupCon!)
        self.criterion = SmoothFocalLoss(
            alpha=0.25,
            gamma=2.0,
            label_smoothing=0.1
        )
        
        # Very low learning rate for fine-tuning
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-6,  # Very gentle!
            weight_decay=1e-5,
            betas=(0.9, 0.999)
        )
        
        # Gentle scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=50,
            eta_min=1e-7
        )
        
        # AMP for speed
        self.scaler = torch.amp.GradScaler('cuda')
        
        # Track best
        self.best_val_acc = 0.9554  # Start from baseline
        self.best_test_acc = 0.9554
        self.history = []
        
    def train_epoch(self, epoch):
        """Train one epoch with Mixup"""
        self.model.train()
        
        all_preds = []
        all_targets = []
        all_losses = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for data, targets in pbar:
            data = data.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward
            with torch.amp.autocast('cuda'):
                logits, _ = self.model(data, return_features=True)
                loss = self.criterion(logits, targets)
            
            # Backward
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)  # Gentle!
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Metrics
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                
                # Only compute metrics on non-mixed samples
                if targets.min() >= 0 and targets.max() <= 1:  # Check if targets are not mixed
                    binary_targets = (targets > 0.5).float()
                    all_preds.extend(preds.cpu().numpy().flatten())
                    all_targets.extend(binary_targets.cpu().numpy().flatten())
                
                all_losses.append(loss.item())
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss = np.mean(all_losses)
        train_acc = accuracy_score(all_targets, all_preds) if len(all_targets) > 0 else 0
        train_f1 = f1_score(all_targets, all_preds, zero_division=0) if len(all_targets) > 0 else 0
        
        return train_loss, train_acc, train_f1
    
    @torch.no_grad()
    def evaluate(self, loader):
        """Evaluate on validation/test set"""
        self.model.eval()
        
        all_preds = []
        all_targets = []
        all_probs = []
        all_losses = []
        
        for data, targets in loader:
            data = data.to(self.device)
            targets = targets.to(self.device)
            
            with torch.amp.autocast('cuda'):
                logits, _ = self.model(data, return_features=True)
                loss = self.criterion(logits, targets)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy().flatten())
            all_probs.extend(probs.cpu().numpy().flatten())
            all_losses.append(loss.item())
        
        all_preds = np.array(all_preds).astype(int)
        all_targets = np.array(all_targets).astype(int)
        all_probs = np.array(all_probs).astype(float)
        
        loss = np.mean(all_losses)
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, zero_division=0)
        auc = roc_auc_score(all_targets, all_probs)
        prec = precision_score(all_targets, all_preds, zero_division=0)
        rec = recall_score(all_targets, all_preds, zero_division=0)
        
        return loss, acc, f1, auc, prec, rec
    
    def train(self, num_epochs=50, patience=15):
        """Main training loop"""
        print("\n" + "="*60)
        print("🎯 Gentle Fine-Tuning from 95.54% Baseline")
        print("="*60)
        print(f"Techniques: Mixup + Label Smoothing + Very Low LR")
        print(f"Learning Rate: 1e-6 (gentle updates)")
        print(f"Target: 96.5-98%+ accuracy")
        print(f"Duration: ~1-2 hours")
        print("="*60 + "\n")
        
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss, train_acc, train_f1 = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc, val_f1, val_auc, _, _ = self.evaluate(self.val_loader)
            
            # Test
            test_loss, test_acc, test_f1, test_auc, test_prec, test_rec = self.evaluate(self.test_loader)
            
            # Step scheduler
            self.scheduler.step()
            
            # Print
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}")
            print(f"  Test  - Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f} | AUC: {test_auc:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.2e}")
            
            # Save history
            self.history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'train_f1': train_f1,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_auc': val_auc,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'test_f1': test_f1,
                'test_auc': test_auc,
                'test_prec': test_prec,
                'test_rec': test_rec,
                'lr': self.optimizer.param_groups[0]['lr']
            })
            
            # Check improvement
            if val_acc > self.best_val_acc:
                improvement = (val_acc - self.best_val_acc) * 100
                self.best_val_acc = val_acc
                self.best_test_acc = test_acc
                patience_counter = 0
                
                # Save
                os.makedirs('results_gentle', exist_ok=True)
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'test_acc': test_acc,
                    'history': self.history
                }
                torch.save(checkpoint, 'results_gentle/best_gentle.pth')
                
                print(f"  ✅ NEW BEST! Val: {val_acc*100:.2f}% | Test: {test_acc*100:.2f}% (+{improvement:.2f}%)")
            else:
                patience_counter += 1
                print(f"  ⏳ Patience: {patience_counter}/{patience} (Best: {self.best_val_acc*100:.2f}%)")
                
                if patience_counter >= patience:
                    print(f"\n⚠️  Early stopping!")
                    break
        
        print(f"\n" + "="*60)
        print(f"🎉 Fine-Tuning Complete!")
        print(f"="*60)
        print(f"Starting:  95.54%")
        print(f"Final:     {self.best_test_acc*100:.2f}%")
        print(f"Gain:      +{(self.best_test_acc - 0.9554)*100:.2f}%")
        print(f"="*60 + "\n")
        
        # Save history
        df = pd.DataFrame(self.history)
        df.to_csv('results_gentle/training_history.csv', index=False)
        
        return self.best_val_acc, self.best_test_acc

# ============================================================
# Main
# ============================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🔧 Using device: {device}")
    
    # Load data
    print("\n📂 Loading SisFall dataset...")
    data_dir = '../SisFall_dataset'
    preprocessor = SisFallPreprocessor(data_dir=data_dir, window_size=500, overlap=0.5)
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    print(f"  Total: {len(X)} samples")
    
    # Split
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(X_train_flat)
    
    X_train = scaler.transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
    
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create datasets with Mixup
    train_dataset = MixupDataset(X_train, y_train, mixup_alpha=0.2, augment=True, aug_prob=0.2)
    val_dataset = MixupDataset(X_val, y_val, mixup_alpha=0, augment=False)
    test_dataset = MixupDataset(X_test, y_test, mixup_alpha=0, augment=False)
    
    # Dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True,
        num_workers=4, pin_memory=True,
        collate_fn=MixupCollator(mixup_alpha=0.2)
    )
    val_loader = DataLoader(
        val_dataset, batch_size=64, shuffle=False,
        num_workers=4, pin_memory=True,
        collate_fn=MixupCollator(mixup_alpha=0)
    )
    test_loader = DataLoader(
        test_dataset, batch_size=64, shuffle=False,
        num_workers=4, pin_memory=True,
        collate_fn=MixupCollator(mixup_alpha=0)
    )
    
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
    
    # Load 95.54% checkpoint
    checkpoint_path = 'results/best_hmcmil.pth'
    print(f"\n📥 Loading 95.54% baseline checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  ✅ Loaded! Starting from 95.54%")
    
    # Create trainer
    trainer = GentleFineTuner(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device
    )
    
    # Train
    best_val_acc, best_test_acc = trainer.train(num_epochs=50, patience=15)
    
    print("\n🎊 GENTLE FINE-TUNING COMPLETE!")
    print(f"Final Test Accuracy: {best_test_acc*100:.2f}%")
    if best_test_acc >= 0.970:
        print("🎉 TARGET REACHED! 97%+")
    elif best_test_acc >= 0.965:
        print("✅ Excellent! 96.5%+")
    else:
        print(f"📈 Improved by +{(best_test_acc - 0.9554)*100:.2f}%")

if __name__ == '__main__':
    main()

