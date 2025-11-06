"""
Enhanced Training from 95.54% Checkpoint
Uses original HMC-MIL architecture with enhanced training techniques:
- OHEM (Online Hard Example Mining)
- Temporal Mixup
- Adversarial Training  
- Supervised Contrastive Learning

Target: 98-98.5% accuracy
Time: 4-5 hours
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
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from data_preprocessing import SisFallPreprocessor
from data_augmentation import TimeSeriesAugmentation

# Import original HMC-MIL model (compatible with checkpoint)
from model_hmcmil import HMCMIL

# Import enhanced techniques from the enhanced model
from model_hmcmil_v2_enhanced import (
    OHEMLoss, TemporalMixup, AdversarialTrainer, SupConLoss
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
            x_aug = self.augmenter(x_np)
            x = torch.FloatTensor(x_aug)
        
        return x, y


# ============================================
# ENHANCED LOSS (Classification + Contrastive)
# ============================================

class EnhancedLoss(nn.Module):
    """Combined OHEM Focal Loss + Supervised Contrastive Loss"""
    def __init__(self, hard_ratio=0.3, focal_alpha=0.75, focal_gamma=2.5, 
                 supcon_weight=0.4, supcon_temp=0.07):
        super().__init__()
        self.ohem_loss = OHEMLoss(hard_ratio, focal_alpha, focal_gamma)
        self.supcon_loss = SupConLoss(supcon_temp)
        self.supcon_weight = supcon_weight
        
    def forward(self, logits, features, targets):
        # Classification loss with OHEM
        cls_loss = self.ohem_loss(logits, targets)
        
        # Contrastive loss
        con_loss = self.supcon_loss(features, targets)
        
        # Combined
        total_loss = cls_loss + self.supcon_weight * con_loss
        
        return total_loss, cls_loss, con_loss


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
        
        # Enhanced loss
        self.criterion = EnhancedLoss(
            hard_ratio=0.3,
            focal_alpha=0.75,
            focal_gamma=2.5,
            supcon_weight=0.4,
            supcon_temp=0.07
        )
        
        # Temporal Mixup
        self.mixup = TemporalMixup(alpha=0.4, prob=0.5)
        
        # Adversarial Trainer
        self.adv_trainer = AdversarialTrainer(model, epsilon=0.01, alpha=0.3)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=5e-5,
            weight_decay=1e-3
        )
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=20,
            T_mult=2,
            eta_min=1e-6
        )
        
        # EMA
        self.ema_model = self._create_ema_model()
        self.ema_decay = 0.999
        
        # Training state
        self.best_val_acc = 0.0
        self.best_test_acc = 0.0
        self.patience_counter = 0
        self.history = []
        
        # AMP
        self.scaler = torch.amp.GradScaler('cuda')
        
    def _create_ema_model(self):
        """Create EMA model"""
        ema_model = HMCMIL(
            in_channels=9, timesteps=500, embed_dim=128, num_heads=8,
            per_scale_layers=6, fusion_layers=4, dropout=0.2,
            n_wavelets=8, projection_dim=128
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
        """Train one epoch"""
        self.model.train()
        
        total_loss = 0
        cls_loss_sum = 0
        con_loss_sum = 0
        all_preds = []
        all_targets = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for data, targets in pbar:
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Apply Mixup
            if use_mixup and np.random.rand() < 0.5:
                data, targets = self.mixup(data, targets)
            
            self.optimizer.zero_grad()
            
            # Use AMP
            with torch.amp.autocast('cuda'):
                if use_adversarial and np.random.rand() < 0.5:
                    # Adversarial training - compute combined loss
                    # First compute normal loss
                    logits, features = self.model(data, return_features=True)
                    loss_normal, cls_loss, con_loss = self.criterion(logits, features, targets)
                    
                    # Generate adversarial examples with a simpler criterion
                    def simple_criterion(x_input):
                        """Simple criterion for adversarial generation"""
                        with torch.enable_grad():
                            logits_temp, features_temp = self.model(x_input, return_features=True)
                            loss_temp, _, _ = self.criterion(logits_temp, features_temp, targets)
                        return loss_temp
                    
                    # Generate adversarial perturbation
                    data.requires_grad_(True)
                    loss_for_grad = simple_criterion(data)
                    grad = torch.autograd.grad(loss_for_grad, data, create_graph=False)[0]
                    x_adv = data + 0.01 * grad.sign()
                    x_adv = x_adv.detach()
                    data.requires_grad_(False)
                    
                    # Compute loss on adversarial examples
                    logits_adv, features_adv = self.model(x_adv, return_features=True)
                    loss_adv, _, _ = self.criterion(logits_adv, features_adv, targets)
                    
                    # Combined loss
                    loss = 0.7 * loss_normal + 0.3 * loss_adv
                else:
                    # Normal training
                    logits, features = self.model(data, return_features=True)
                    loss, cls_loss, con_loss = self.criterion(logits, features, targets)
            
            # Backward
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
            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy().flatten())
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'cls': f'{cls_loss.item():.4f}',
                'con': f'{con_loss.item():.4f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_cls = cls_loss_sum / len(self.train_loader)
        avg_con = con_loss_sum / len(self.train_loader)
        
        all_preds = np.array(all_preds).astype(int)
        all_targets = np.array(all_targets).astype(int)
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, zero_division=0)
        
        return avg_loss, avg_cls, avg_con, acc, f1
    
    def validate(self, loader, use_ema=False):
        """Validate"""
        model = self.ema_model if use_ema else self.model
        model.eval()
        
        all_preds = []
        all_probs = []
        all_targets = []
        total_loss = 0
        
        with torch.no_grad():
            for data, targets in loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                with torch.amp.autocast('cuda'):
                    logits, features = model(data, return_features=True)
                    loss, _, _ = self.criterion(logits, features, targets)
                
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                
                total_loss += loss.item()
                all_preds.extend(preds.cpu().numpy().flatten())
                all_probs.extend(probs.cpu().numpy().flatten())
                all_targets.extend(targets.cpu().numpy().flatten())
        
        all_preds = np.array(all_preds).astype(int)
        all_probs = np.array(all_probs).astype(float)
        all_targets = np.array(all_targets).astype(int)
        
        acc = accuracy_score(all_targets, all_preds)
        prec = precision_score(all_targets, all_preds, zero_division=0)
        rec = recall_score(all_targets, all_preds, zero_division=0)
        f1 = f1_score(all_targets, all_preds, zero_division=0)
        auc = roc_auc_score(all_targets, all_probs)
        
        avg_loss = total_loss / len(loader)
        
        return avg_loss, acc, prec, rec, f1, auc
    
    def train(self, num_epochs, patience=25):
        """Main training loop"""
        print(f"\n{'='*60}")
        print(f"🚀 Starting Enhanced Training from 95.54% Checkpoint")
        print(f"{'='*60}")
        print(f"Target: 98-98.5% accuracy")
        print(f"Techniques: OHEM + Mixup + Adversarial + SupCon")
        print(f"{'='*60}\n")
        
        for epoch in range(1, num_epochs + 1):
            try:
                epoch_start = time.time()
                
                # Train
                train_loss, cls_loss, con_loss, train_acc, train_f1 = self.train_epoch(
                    epoch,
                    use_adversarial=(epoch > 5),  # Start adversarial after warmup
                    use_mixup=True
                )
                
                # Validate (use EMA)
                val_loss, val_acc, val_prec, val_rec, val_f1, val_auc = self.validate(
                    self.val_loader, use_ema=True
                )
                
                # Test
                test_loss, test_acc, test_prec, test_rec, test_f1, test_auc = self.validate(
                    self.test_loader, use_ema=True
                )
            except Exception as e:
                print(f"\n❌ Error in epoch {epoch}: {e}")
                print(f"  Saving emergency checkpoint...")
                try:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'ema_model_state_dict': self.ema_model.state_dict(),
                        'error': str(e)
                    }, os.path.join(self.save_dir, f'emergency_checkpoint_epoch{epoch}.pth'))
                    print(f"  ✅ Emergency checkpoint saved")
                except:
                    print(f"  ❌ Could not save emergency checkpoint")
                raise e
            
            # Scheduler
            self.scheduler.step()
            lr = self.optimizer.param_groups[0]['lr']
            
            epoch_time = time.time() - epoch_start
            
            # Log
            print(f"\nEpoch {epoch}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
            print(f"          Cls: {cls_loss:.4f} | Con: {con_loss:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}")
            print(f"  Test  - Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f}")
            print(f"  LR: {lr:.2e}")
            
            # Save history
            self.history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_auc': val_auc,
                'test_acc': test_acc,
                'test_f1': test_f1,
                'lr': lr
            })
            
            # Save best
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_test_acc = test_acc
                self.patience_counter = 0
                
                try:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'ema_model_state_dict': self.ema_model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_acc': val_acc,
                        'test_acc': test_acc,
                    }, os.path.join(self.save_dir, 'best_enhanced_from_checkpoint.pth'))
                except Exception as e:
                    print(f"  ⚠️ Could not save checkpoint: {e}")
                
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
        print(f"Best Val Acc: {self.best_val_acc:.4f}")
        print(f"Best Test Acc: {self.best_test_acc:.4f}")
        print(f"{'='*60}\n")
        
        # Save history
        try:
            df = pd.DataFrame(self.history)
            df.to_csv(os.path.join(self.save_dir, 'training_history.csv'), index=False)
            print(f"📊 Training history saved to {self.save_dir}/training_history.csv")
        except Exception as e:
            print(f"⚠️ Could not save training history: {e}")
        
        # Plot
        try:
            self.plot_curves()
        except Exception as e:
            print(f"⚠️ Could not plot training curves: {e}")
    
    def plot_curves(self):
        """Plot training curves"""
        df = pd.DataFrame(self.history)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(df['epoch'], df['train_acc'], label='Train', linewidth=2)
        axes[0, 1].plot(df['epoch'], df['val_acc'], label='Val', linewidth=2)
        axes[0, 1].plot(df['epoch'], df['test_acc'], label='Test', linewidth=2)
        axes[0, 1].axhline(y=0.98, color='r', linestyle='--', alpha=0.5)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # F1
        axes[1, 0].plot(df['epoch'], df['val_f1'], label='Val F1', linewidth=2)
        axes[1, 0].plot(df['epoch'], df['test_f1'], label='Test F1', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # LR
        axes[1, 1].plot(df['epoch'], df['lr'], linewidth=2, color='purple')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'training_curves.png'), dpi=150)
        plt.close()


# ============================================
# MAIN
# ============================================

def main():
    print("="*60)
    print("🚀 Enhanced Training from 95.54% Checkpoint")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Paths
    data_dir = '../SisFall_dataset'
    save_dir = 'results_from_checkpoint'
    checkpoint_path = 'results/best_hmcmil.pth'
    
    # === 1. LOAD DATA ===
    print("\n📁 Loading SisFall dataset...")
    preprocessor = SisFallPreprocessor(data_dir)
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    print(f"  Total: {len(X)} samples, Falls: {y.sum()}/{len(y)}")
    
    # Split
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
    
    print(f"\n  Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # === 2. CREATE DATASETS ===
    train_dataset = AugmentedDataset(X_train, y_train, augment=True, aug_prob=0.6)
    val_dataset = AugmentedDataset(X_val, y_val, augment=False)
    test_dataset = AugmentedDataset(X_test, y_test, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    
    # === 3. CREATE MODEL ===
    print("\n🧠 Creating HMC-MIL model (original architecture)...")
    model = HMCMIL(
        in_channels=9, timesteps=500, embed_dim=128, num_heads=8,
        per_scale_layers=6, fusion_layers=4, dropout=0.2,
        n_wavelets=8, projection_dim=128
    ).to(device)
    
    # === 4. LOAD CHECKPOINT ===
    print(f"\n📥 Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  ✅ Successfully loaded 95.54% checkpoint!")
    print(f"  Previous test acc: {checkpoint.get('test_acc', 0):.4f}")
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # === 5. CREATE TRAINER ===
    trainer = EnhancedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        save_dir=save_dir
    )
    
    # === 6. TRAIN ===
    print("\n🚀 Starting enhanced training...")
    print(f"  Starting from: 95.54%")
    print(f"  Target: 98-98.5%")
    print(f"  Techniques: OHEM + Mixup + Adversarial + SupCon")
    print(f"  Estimated time: 4-5 hours")
    
    start_time = time.time()
    trainer.train(num_epochs=100, patience=25)
    total_time = time.time() - start_time
    
    print(f"\n⏱️  Total time: {total_time/3600:.2f} hours")
    print(f"\n✅ Training complete!")
    print(f"📁 Results: {save_dir}/")


if __name__ == "__main__":
    main()

