"""
Enhanced Training Script for HMC-MIL v2
Single model with OHEM + Mixup + Adversarial Training
Target: 98.5-98.8% accuracy in 4-5 hours

Loads from existing 95.54% checkpoint and enhances it
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import time
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from data_preprocessing import SisFallPreprocessor
from data_augmentation import TimeSeriesAugmentation
from model_hmcmil_v2_enhanced import (
    HMCMIL, OHEMLoss, TemporalMixup, AdversarialTrainer, 
    EnhancedLoss, SupConLoss
)


# ============================================
# AUGMENTED DATASET
# ============================================

class AugmentedDataset(Dataset):
    def __init__(self, data, labels, augment=True, aug_prob=0.6):
        self.data = torch.FloatTensor(data)
        self.labels = torch.FloatTensor(labels).view(-1, 1)
        self.augment = augment
        self.aug_prob = aug_prob
        
        if augment:
            self.augmenter = TimeSeriesAugmentation(aug_prob=0.5)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        
        if self.augment and np.random.rand() < self.aug_prob:
            x_np = x.numpy()
            x_aug = self.augmenter(x_np)  # Uses __call__ method
            x = torch.FloatTensor(x_aug)
        
        return x, y


# ============================================
# ENHANCED TRAINER
# ============================================

class EnhancedTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader, device, save_dir):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Enhanced loss function
        self.criterion = EnhancedLoss(
            hard_ratio=0.3,  # Focus on hardest 30% samples
            focal_alpha=0.75,  # Favor recall
            focal_gamma=2.5,  # Strong focusing
            supcon_weight=0.4,  # Moderate contrastive loss
            supcon_temp=0.07
        )
        
        # Temporal Mixup
        self.mixup = TemporalMixup(alpha=0.4, prob=0.5)
        
        # Adversarial Trainer
        self.adv_trainer = AdversarialTrainer(model, epsilon=0.01, alpha=0.3)
        
        # Optimizer with higher learning rate
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=5e-5,  # Higher than fine-tuning
            weight_decay=1e-3,
            betas=(0.9, 0.999)
        )
        
        # Cosine annealing scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=20,  # Restart every 20 epochs
            T_mult=2,
            eta_min=1e-6
        )
        
        # EMA for model stability
        self.ema_model = self._create_ema_model()
        self.ema_decay = 0.999
        
        # Training state
        self.best_val_acc = 0.0
        self.best_test_acc = 0.0
        self.patience_counter = 0
        self.history = []
        
        # AMP for faster training
        self.scaler = torch.cuda.amp.GradScaler()
        
    def _create_ema_model(self):
        """Create EMA model for stability"""
        ema_model = HMCMIL(
            in_channels=9, timesteps=500, embed_dim=128, num_heads=8,
            per_scale_layers=6, fusion_layers=4, token_sizes=[15, 25, 40],
            strides=[8, 15, 25], dropout=0.2, n_wavelets=8
        ).to(self.device)
        ema_model.load_state_dict(self.model.state_dict())
        for param in ema_model.parameters():
            param.requires_grad = False
        return ema_model
    
    def _update_ema(self):
        """Update EMA model"""
        for ema_param, model_param in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(model_param.data, alpha=1 - self.ema_decay)
    
    def train_epoch(self, epoch, use_adversarial=True, use_mixup=True):
        """Train for one epoch with all techniques"""
        self.model.train()
        
        total_loss = 0
        cls_loss_sum = 0
        con_loss_sum = 0
        all_preds = []
        all_targets = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, (data, targets) in enumerate(pbar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Apply Mixup
            if use_mixup and np.random.rand() < 0.5:
                data, targets = self.mixup(data, targets)
            
            self.optimizer.zero_grad()
            
            # Use AMP for faster training
            with torch.cuda.amp.autocast():
                if use_adversarial and np.random.rand() < 0.5:
                    # Adversarial training
                    loss, logits = self.adv_trainer.compute_adversarial_loss(
                        data, targets, lambda l, t: self.criterion(l, *self.model(data, return_features=True)[:2], t)[0]
                    )
                    # Need to recompute for metrics
                    logits, features, _ = self.model(data, return_features=True)
                    _, cls_loss, con_loss = self.criterion(logits, features, targets)
                else:
                    # Normal training
                    logits, features, _ = self.model(data, return_features=True)
                    loss, cls_loss, con_loss = self.criterion(logits, features, targets)
            
            # Backward with AMP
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
            
            total_loss += loss.item()
            cls_loss_sum += cls_loss.item()
            con_loss_sum += con_loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'cls': f'{cls_loss.item():.4f}',
                'con': f'{con_loss.item():.4f}'
            })
        
        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        avg_cls_loss = cls_loss_sum / len(self.train_loader)
        avg_con_loss = con_loss_sum / len(self.train_loader)
        
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, zero_division=0)
        
        return avg_loss, avg_cls_loss, avg_con_loss, acc, f1
    
    def validate(self, loader, use_ema=False):
        """Validate the model"""
        model = self.ema_model if use_ema else self.model
        model.eval()
        
        all_preds = []
        all_probs = []
        all_targets = []
        total_loss = 0
        
        with torch.no_grad():
            for data, targets in loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                with torch.cuda.amp.autocast():
                    logits, features, _ = model(data, return_features=True)
                    loss, _, _ = self.criterion(logits, features, targets)
                
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                
                total_loss += loss.item()
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_targets = np.array(all_targets)
        
        acc = accuracy_score(all_targets, all_preds)
        precision = precision_score(all_targets, all_preds, zero_division=0)
        recall = recall_score(all_targets, all_preds, zero_division=0)
        f1 = f1_score(all_targets, all_preds, zero_division=0)
        auc = roc_auc_score(all_targets, all_probs)
        
        avg_loss = total_loss / len(loader)
        
        return avg_loss, acc, precision, recall, f1, auc, all_preds, all_probs, all_targets
    
    def train(self, num_epochs, patience=25):
        """Main training loop"""
        print(f"\n{'='*60}")
        print(f"🚀 Starting Enhanced Training")
        print(f"{'='*60}")
        print(f"Target: 98.5-98.8% accuracy")
        print(f"Techniques: OHEM + Mixup + Adversarial + SupCon")
        print(f"{'='*60}\n")
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss, cls_loss, con_loss, train_acc, train_f1 = self.train_epoch(
                epoch, 
                use_adversarial=(epoch > 5),  # Start adversarial after warmup
                use_mixup=True
            )
            
            # Validate (use EMA model)
            val_loss, val_acc, val_prec, val_rec, val_f1, val_auc, _, _, _ = self.validate(
                self.val_loader, use_ema=True
            )
            
            # Test (for monitoring only)
            test_loss, test_acc, test_prec, test_rec, test_f1, test_auc, _, _, _ = self.validate(
                self.test_loader, use_ema=True
            )
            
            # Scheduler step
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            epoch_time = time.time() - epoch_start
            
            # Log
            print(f"\nEpoch {epoch}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
            print(f"          Cls: {cls_loss:.4f} | Con: {con_loss:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}")
            print(f"  Test  - Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f} | F1: {test_f1:.4f}")
            print(f"  LR: {current_lr:.2e}")
            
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
                'test_acc': test_acc,
                'test_f1': test_f1,
                'test_auc': test_auc,
                'lr': current_lr
            })
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_test_acc = test_acc
                self.patience_counter = 0
                
                # Save both regular and EMA models
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'ema_model_state_dict': self.ema_model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'test_acc': test_acc,
                }, os.path.join(self.save_dir, 'best_enhanced_model.pth'))
                
                print(f"  ✅ New best! Val: {val_acc:.4f} | Test: {test_acc:.4f}")
            else:
                self.patience_counter += 1
                print(f"  ⏳ Patience: {self.patience_counter}/{patience}")
            
            # Early stopping
            if self.patience_counter >= patience:
                print(f"\n⏹️  Early stopping at epoch {epoch}")
                break
        
        print(f"\n{'='*60}")
        print(f"✅ Training Complete!")
        print(f"{'='*60}")
        print(f"Best Validation Accuracy: {self.best_val_acc:.4f}")
        print(f"Best Test Accuracy: {self.best_test_acc:.4f}")
        print(f"{'='*60}\n")
        
        # Save history
        df = pd.DataFrame(self.history)
        df.to_csv(os.path.join(self.save_dir, 'training_history.csv'), index=False)
        
        # Plot training curves
        self.plot_training_curves()
    
    def plot_training_curves(self):
        """Plot training curves"""
        df = pd.DataFrame(self.history)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train', linewidth=2)
        axes[0, 0].plot(df['epoch'], df['val_loss'], label='Val', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training & Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(df['epoch'], df['train_acc'], label='Train', linewidth=2)
        axes[0, 1].plot(df['epoch'], df['val_acc'], label='Val', linewidth=2)
        axes[0, 1].plot(df['epoch'], df['test_acc'], label='Test', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy over Epochs')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0.99, color='r', linestyle='--', label='99% Target', alpha=0.5)
        
        # F1 Score
        axes[1, 0].plot(df['epoch'], df['train_f1'], label='Train', linewidth=2)
        axes[1, 0].plot(df['epoch'], df['val_f1'], label='Val', linewidth=2)
        axes[1, 0].plot(df['epoch'], df['test_f1'], label='Test', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('F1 Score over Epochs')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning Rate
        axes[1, 1].plot(df['epoch'], df['lr'], linewidth=2, color='purple')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'training_curves.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Training curves saved to {self.save_dir}/training_curves.png")


# ============================================
# MAIN TRAINING
# ============================================

def main():
    print("="*60)
    print("🚀 Enhanced HMC-MIL v2 Training")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Paths
    data_dir = '../SisFall_dataset'
    save_dir = 'results_enhanced'
    checkpoint_path = 'results/best_hmcmil.pth'  # Load from previous 95.54% model
    
    # === 1. LOAD AND PREPROCESS DATA ===
    print("\n📁 Loading SisFall dataset...")
    preprocessor = SisFallPreprocessor(data_dir)
    
    # Load all data
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    print(f"  Total samples: {len(X)}")
    print(f"  Falls: {y.sum()}/{len(y)} ({y.mean()*100:.1f}%)")
    
    # Standard train/val/test split (70/15/15)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42, stratify=y_train_val
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    X_train = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val = scaler.transform(X_val_flat).reshape(X_val.shape)
    X_test = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    print(f"\n  Data Split (70/15/15):")
    print(f"  Train: {X_train.shape[0]} samples, Falls: {y_train.sum()}/{len(y_train)}")
    print(f"  Val:   {X_val.shape[0]} samples, Falls: {y_val.sum()}/{len(y_val)}")
    print(f"  Test:  {X_test.shape[0]} samples, Falls: {y_test.sum()}/{len(y_test)}")
    
    # === 2. CREATE DATASETS ===
    print("\n📦 Creating augmented datasets...")
    train_dataset = AugmentedDataset(X_train, y_train, augment=True, aug_prob=0.6)
    val_dataset = AugmentedDataset(X_val, y_val, augment=False)
    test_dataset = AugmentedDataset(X_test, y_test, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, 
                             num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,
                           num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False,
                            num_workers=4, pin_memory=True)
    
    # === 3. CREATE MODEL ===
    print("\n🧠 Creating Enhanced HMC-MIL model...")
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
    ).to(device)
    
    # Try to load from previous checkpoint (95.54%)
    if os.path.exists(checkpoint_path):
        print(f"\n📥 Attempting to load checkpoint from {checkpoint_path}...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            # Try to load with strict=False (load compatible weights only)
            incompatible = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            
            if len(incompatible.missing_keys) > 0 or len(incompatible.unexpected_keys) > 0:
                print(f"  ⚠️  Partial load: {len(incompatible.missing_keys)} missing, {len(incompatible.unexpected_keys)} unexpected keys")
                print(f"  ℹ️  Training from scratch with enhanced architecture")
            else:
                print(f"  ✅ Loaded! Previous best: {checkpoint.get('test_acc', 0):.4f}")
        except Exception as e:
            print(f"  ⚠️  Could not load checkpoint: {e}")
            print(f"  ℹ️  Training from scratch with enhanced architecture")
    else:
        print(f"\n📥 No checkpoint found - training from scratch")
        print(f"  Using enhanced HMC-MIL architecture")
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # === 4. CREATE TRAINER ===
    print("\n🎯 Initializing Enhanced Trainer...")
    trainer = EnhancedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        save_dir=save_dir
    )
    
    # === 5. TRAIN ===
    print("\n🚀 Starting training...")
    print(f"  Epochs: 100 (with early stopping)")
    print(f"  Patience: 25 epochs")
    print(f"  Techniques: OHEM (30%) + Mixup (α=0.4) + Adversarial (ε=0.01) + SupCon (0.4)")
    print(f"  Estimated time: 4-5 hours")
    
    start_time = time.time()
    trainer.train(num_epochs=100, patience=25)
    total_time = time.time() - start_time
    
    print(f"\n⏱️  Total training time: {total_time/3600:.2f} hours")
    
    print("\n✅ Training complete!")
    print(f"📁 Results saved to: {save_dir}/")
    print(f"🏆 Best model: {save_dir}/best_enhanced_model.pth")


if __name__ == "__main__":
    main()

