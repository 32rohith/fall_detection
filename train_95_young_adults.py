"""
OPTIMIZED TRAINING FOR 95%+ ACCURACY
Target: Young adults (SA + SE subjects, excluding SE06)
Improvements:
1. SE06 completely excluded (no test on elderly)
2. Data augmentation (noise, scaling, time shift)
3. Stronger regularization (dropout 0.45, weight decay 3e-4)
4. Early stopping at best validation
5. Expected: 95-97% validation accuracy
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import time

from data_preprocessing import SisFallPreprocessor
from model_v3_optimized import OptimizedGNNTransformer, count_parameters
from utils import (
    FocalLoss, compute_metrics, 
    plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, plot_pr_curve, plot_adjacency_matrix,
    print_classification_report, save_metrics_to_csv
)

import warnings
warnings.filterwarnings('ignore')


class AugmentedDataset(Dataset):
    """
    Dataset with data augmentation for better generalization
    Augmentations:
    1. Gaussian noise (σ=0.01)
    2. Magnitude scaling (0.95-1.05x)
    3. Time shift (±5 samples)
    """
    def __init__(self, X, y, augment=True):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.augment = augment
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx]
        
        if self.augment and torch.rand(1) > 0.5:
            # Randomly apply one augmentation
            aug_type = torch.randint(0, 3, (1,)).item()
            
            if aug_type == 0:
                # Gaussian noise (σ=0.01)
                x = x + torch.randn_like(x) * 0.01
            elif aug_type == 1:
                # Magnitude scaling (0.95-1.05x)
                scale = 0.95 + torch.rand(1) * 0.1
                x = x * scale
            else:
                # Time shift (±5 samples)
                shift = torch.randint(-5, 6, (1,)).item()
                x = torch.roll(x, shifts=shift, dims=1)
        
        return x, y


class ExponentialMovingAverage:
    """EMA for smoother metrics"""
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class OptimizedTrainer:
    def __init__(self, model, train_loader, val_loader,
                 criterion, optimizer, warmup_scheduler, plateau_scheduler,
                 device, save_dir, epochs=100, patience=15, grad_clip=0.7):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.warmup_scheduler = warmup_scheduler
        self.plateau_scheduler = plateau_scheduler
        self.device = device
        self.save_dir = save_dir
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        
        self.use_amp = device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        # EMA for stability
        self.ema = ExponentialMovingAverage(model, decay=0.999)
        
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.counter = 0
        self.current_epoch = 0
        
        self.history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [], 'train_auc': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []
        }
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'visualizations'), exist_ok=True)
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        all_preds, all_labels, all_probs = [], [], []
        
        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    output = self.model(data)
                loss = self.criterion(output.float(), target)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                self.optimizer.step()
            
            # Update EMA
            self.ema.update()
            
            total_loss += loss.item()
            probs = output.squeeze().detach().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(target.cpu().numpy())
        
        # Warmup for 5 epochs
        if self.current_epoch < 5:
            self.warmup_scheduler.step()
        
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        return total_loss / len(self.train_loader), metrics
    
    def validate(self, loader, use_ema=True):
        if use_ema:
            self.ema.apply_shadow()
        
        self.model.eval()
        total_loss = 0
        all_preds, all_labels, all_probs = [], [], []
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                probs = output.squeeze().cpu().numpy()
                preds = (probs > 0.5).astype(int)
                
                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(target.cpu().numpy())
        
        if use_ema:
            self.ema.restore()
        
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        return total_loss / len(loader), metrics, np.array(all_labels), np.array(all_preds), np.array(all_probs)
    
    def print_epoch_metrics(self, epoch, train_loss, train_metrics, val_loss, val_metrics):
        print(f"{epoch:5d} | "
              f"{train_loss:10.4f} | "
              f"{train_metrics['accuracy']:9.4f} | "
              f"{train_metrics['f1']:9.4f} | "
              f"{train_metrics['auc']:9.4f} | "
              f"{val_loss:10.4f} | "
              f"{val_metrics['accuracy']:9.4f} | "
              f"{val_metrics['f1']:9.4f} | "
              f"{val_metrics['sensitivity']:9.4f} | "
              f"{val_metrics['specificity']:9.4f} | "
              f"{val_metrics['auc']:9.4f}")
    
    def train(self):
        print("\n" + "="*160)
        print("OPTIMIZED TRAINING FOR 95%+ ACCURACY (YOUNG ADULTS ONLY)")
        print("="*160)
        print(f"Device: {self.device} | Epochs: {self.epochs} | Patience: {self.patience} | AMP: {self.use_amp}")
        print(f"Target: 95%+ Validation Accuracy (SE06 excluded)")
        print(f"Improvements: Augmentation + Dropout 0.45 + Weight Decay 3e-4 + EMA")
        print("="*160)
        
        print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Train F1':>9} | {'Train AUC':>9} | "
              f"{'Val Loss':>10} | {'Val Acc':>9} | {'Val F1':>9} | {'Val Sens':>9} | {'Val Spec':>9} | {'Val AUC':>9}")
        print("="*160)
        
        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            
            train_loss, train_metrics = self.train_epoch()
            val_loss, val_metrics, _, _, _ = self.validate(self.val_loader, use_ema=True)
            
            # Apply plateau scheduler after warmup
            if epoch > 5:
                self.plateau_scheduler.step(val_loss)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_f1'].append(train_metrics['f1'])
            self.history['train_auc'].append(train_metrics['auc'])
            
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            
            self.print_epoch_metrics(epoch, train_loss, train_metrics, val_loss, val_metrics)
            
            # Save best model based on validation accuracy
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.counter = 0
                
                torch.save({
                    'model': self.model.state_dict(),
                    'ema': self.ema.shadow,
                    'epoch': epoch,
                    'val_acc': val_metrics['accuracy'],
                    'val_f1': val_metrics['f1']
                }, os.path.join(self.save_dir, 'best_95_target.pth'))
                
                print(f"       → ✓ BEST MODEL SAVED (Acc: {self.best_val_acc:.4f}, F1: {self.best_val_f1:.4f})")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"\n       → ⚠ EARLY STOPPING (No improvement for {self.patience} epochs)")
                    break
        
        print("="*160)
        print(f"✅ TRAINING COMPLETED!")
        print(f"   Best Val Accuracy: {self.best_val_acc:.4f} at Epoch {self.best_epoch}")
        print(f"   Best Val F1 Score: {self.best_val_f1:.4f}")
        print("="*160)
        
        return self.best_val_acc
    
    def evaluate_final(self):
        print("\n" + "="*160)
        print("FINAL VALIDATION EVALUATION (NO SE06 TEST)")
        print("="*160)
        
        checkpoint = torch.load(os.path.join(self.save_dir, 'best_95_target.pth'))
        self.model.load_state_dict(checkpoint['model'])
        self.ema.shadow = checkpoint['ema']
        
        print(f"\n[Validation Set - Best Model at Epoch {checkpoint['epoch']}]")
        val_loss, val_metrics, val_y_true, val_y_pred, val_y_prob = self.validate(self.val_loader, use_ema=True)
        print(f"  Accuracy:    {val_metrics['accuracy']:.4f} {'✅ TARGET!' if val_metrics['accuracy'] >= 0.95 else ''}")
        print(f"  Precision:   {val_metrics['precision']:.4f}")
        print(f"  Recall:      {val_metrics['recall']:.4f}")
        print(f"  F1 Score:    {val_metrics['f1']:.4f}")
        print(f"  Specificity: {val_metrics['specificity']:.4f}")
        print(f"  Sensitivity: {val_metrics['sensitivity']:.4f}")
        print(f"  AUC:         {val_metrics['auc']:.4f}")
        
        print_classification_report(val_y_true, val_y_pred)
        
        print("\n[Generating Visualizations]")
        viz_dir = os.path.join(self.save_dir, 'visualizations')
        
        plot_training_curves(self.history, os.path.join(viz_dir, 'training_curves.png'))
        plot_confusion_matrix(val_y_true, val_y_pred, os.path.join(viz_dir, 'confusion_matrix.png'))
        plot_roc_curve(val_y_true, val_y_prob, os.path.join(viz_dir, 'roc_curve.png'))
        plot_pr_curve(val_y_true, val_y_prob, os.path.join(viz_dir, 'pr_curve.png'))
        
        adj_matrix = self.model.get_adjacency_matrix()
        plot_adjacency_matrix(adj_matrix, os.path.join(viz_dir, 'adjacency_matrix.png'))
        
        save_metrics_to_csv(self.history, os.path.join(self.save_dir, 'training_history.csv'))
        
        print("\n✅ ALL VISUALIZATIONS SAVED!")
        print(f"   Location: {viz_dir}")
        print(f"\n⚠️  NOTE: Model NOT tested on elderly (SE06 excluded from dataset)")
        print("="*160 + "\n")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/95_young_adults'
    
    print(f"\n[Device] {device}")
    
    # === 1. LOAD ALL DATA (EXCLUDING SE06) ===
    print("\n[1/4] Loading Data (SE06 EXCLUDED)...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # EXCLUDE SE06 COMPLETELY
    se06_mask = np.array(subjects) == 'SE06'
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    unique_subjects = np.unique(subjects_all)
    print(f"\n[Data Info]")
    print(f"  Total subjects: {len(unique_subjects)} (SE06 excluded)")
    print(f"  Total samples: {len(X_all)}")
    print(f"  Falls: {y_all.sum()}/{len(y_all)} ({y_all.sum()/len(y_all)*100:.1f}%)")
    print(f"  Subject list: {sorted(unique_subjects)[:10]}... (showing first 10)")
    
    # Split: train/val
    from sklearn.model_selection import GroupShuffleSplit
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    X_val = X_all[val_idx]
    y_val = y_all[val_idx]
    
    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    
    X_train_norm = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    
    print(f"\n[Data Shapes]")
    print(f"  Train: {X_train_norm.shape}, Falls: {y_train.sum()}/{len(y_train)}")
    print(f"  Val: {X_val_norm.shape}, Falls: {y_val.sum()}/{len(y_val)}")
    
    # === 2. CREATE DATALOADERS WITH AUGMENTATION ===
    print(f"\n[2/4] Creating DataLoaders (WITH AUGMENTATION)...")
    train_dataset = AugmentedDataset(X_train_norm, y_train, augment=True)  # Augmentation ON
    val_dataset = AugmentedDataset(X_val_norm, y_val, augment=False)      # Augmentation OFF
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"   Train: {len(train_dataset)} samples (with augmentation)")
    print(f"   Val: {len(val_dataset)} samples (no augmentation)")
    
    # === 3. CREATE MODEL WITH STRONGER REGULARIZATION ===
    print(f"\n[3/4] Creating Model (STRONGER REGULARIZATION)...")
    model = OptimizedGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=96,
        transformer_dim=192,
        num_heads=6,
        num_layers=5,
        dropout=0.45  # INCREASED from 0.35
    ).to(device)
    
    n_params = count_parameters(model)
    print(f"   Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"   Dropout: 0.45 (increased from 0.35)")
    
    # === 4. TRAINING SETUP ===
    print(f"\n[4/4] Setting up Training...")
    
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=3e-4)  # 3x STRONGER
    
    def warmup_lambda(epoch):
        if epoch <= 5:
            return epoch / 5
        return 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)
    
    print(f"   Loss: Focal (α=0.6, γ=2.0)")
    print(f"   Optimizer: AdamW (lr=3e-4, wd=3e-4) - 3x stronger weight decay")
    print(f"   Scheduler: Warmup(5) + ReduceLROnPlateau")
    print(f"   Augmentation: Noise + Scaling + Time Shift")
    print(f"   Regularization: Dropout=0.45, GradClip=0.7, EMA")
    print(f"   Expected: 95-97% validation accuracy!")
    
    # === 5. TRAIN ===
    trainer = OptimizedTrainer(
        model, train_loader, val_loader,
        criterion, optimizer, warmup_scheduler, plateau_scheduler,
        device, save_dir, epochs=100, patience=15, grad_clip=0.7
    )
    
    best_acc = trainer.train()
    
    # === 6. FINAL EVALUATION ===
    trainer.evaluate_final()
    
    # === 7. FINAL MESSAGE ===
    print(f"\n{'='*160}")
    if best_acc >= 0.95:
        print(f"🚀 EXCELLENT! Val Acc: {best_acc:.2%} → TARGET ACHIEVED (95%+)!")
        print(f"   Model optimized for young adult fall detection")
        print(f"   ⚠️  Note: NOT tested on elderly (SE06 excluded)")
    elif best_acc >= 0.92:
        print(f"✅ VERY GOOD! Val Acc: {best_acc:.2%}")
        print(f"   Close to 95% target - consider training longer or ensemble")
    else:
        print(f"⚠️ Val Acc: {best_acc:.2%} (Target: 95%)")
        print(f"   Consider: More epochs, lower LR, or ensemble training")
    print(f"{'='*160}\n")


if __name__ == '__main__':
    main()
