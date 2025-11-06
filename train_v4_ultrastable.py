"""
ULTRA-STABLE Training Script v4
- Lower LR (1.5e-4 instead of 3e-4) for stability
- Stronger regularization (dropout 0.45, wd 5e-4)
- Exponential Moving Average (EMA) for smooth predictions
- Stochastic Weight Averaging (SWA) for better convergence
- Gradient clipping more aggressive (0.5)
- Target: 95%+ with STABLE training (no wild swings)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
from torch.optim.swa_utils import AveragedModel, SWALR
import numpy as np
import time
import copy

from data_preprocessing import SisFallPreprocessor
from model_v4_ultrastable import UltraStableGNNTransformer, count_parameters
from utils import (
    FocalLoss, compute_metrics, 
    plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, plot_pr_curve, plot_adjacency_matrix,
    print_classification_report, save_metrics_to_csv
)

import warnings
warnings.filterwarnings('ignore')


class SimpleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class ExponentialMovingAverage:
    """EMA for model parameters - smoother predictions"""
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


class UltraStableTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 criterion, optimizer, warmup_scheduler, plateau_scheduler,
                 device, save_dir, epochs=100, patience=20, grad_clip=0.5):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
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
        
        # SWA (start after warmup)
        self.swa_model = AveragedModel(model)
        self.swa_start = 10
        self.swa_active = False
        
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
            
            # Update SWA after warmup
            if self.current_epoch >= self.swa_start and self.swa_active:
                self.swa_model.update_parameters(self.model)
            
            total_loss += loss.item()
            probs = output.squeeze().detach().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(target.cpu().numpy())
        
        # Warmup for 5 epochs
        if self.current_epoch <= 5:
            self.warmup_scheduler.step()
        
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        return total_loss / len(self.train_loader), metrics
    
    def validate(self, loader, use_ema=False):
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
              f"{train_metrics['precision']:9.4f} | "
              f"{train_metrics['recall']:9.4f} | "
              f"{train_metrics['f1']:9.4f} | "
              f"{train_metrics['specificity']:9.4f} | "
              f"{train_metrics['sensitivity']:9.4f} | "
              f"{train_metrics['auc']:9.4f} | "
              f"{val_loss:10.4f} | "
              f"{val_metrics['accuracy']:9.4f} | "
              f"{val_metrics['precision']:9.4f} | "
              f"{val_metrics['recall']:9.4f} | "
              f"{val_metrics['f1']:9.4f} | "
              f"{val_metrics['specificity']:9.4f} | "
              f"{val_metrics['sensitivity']:9.4f} | "
              f"{val_metrics['auc']:9.4f}")
    
    def train(self):
        print("\n" + "="*200)
        print("ULTRA-STABLE GNN-TRANSFORMER v4 - TARGET: 95%+ ACCURACY")
        print("="*200)
        print(f"Device: {self.device} | Epochs: {self.epochs} | Patience: {self.patience} | AMP: {self.use_amp}")
        print("Stability Features: Lower LR (1.5e-4), Strong Reg (dropout 0.45, wd 5e-4), EMA, SWA, Grad Clip 0.5")
        print("="*200)
        
        print(f"{'Epoch':>5} | "
              f"{'Train Loss':>10} | "
              f"{'Train Acc':>9} | {'Train Prec':>9} | {'Train Rec':>9} | {'Train F1':>9} | {'Train Spec':>9} | {'Train Sens':>9} | {'Train AUC':>9} | "
              f"{'Val Loss':>10} | "
              f"{'Val Acc':>9} | {'Val Prec':>9} | {'Val Rec':>9} | {'Val F1':>9} | {'Val Spec':>9} | {'Val Sens':>9} | {'Val AUC':>9}")
        print("="*200)
        
        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            
            # Activate SWA after warmup
            if epoch == self.swa_start:
                self.swa_active = True
                print(f"\n       → ✓ SWA ACTIVATED (Stochastic Weight Averaging)")
            
            train_loss, train_metrics = self.train_epoch()
            
            # Use EMA for validation
            val_loss, val_metrics, _, _, _ = self.validate(self.val_loader, use_ema=True)
            
            # Plateau scheduler after warmup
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
            
            # Check for improvement
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.counter = 0
                
                # Save EMA model
                torch.save({
                    'model': self.model.state_dict(),
                    'ema': self.ema.shadow
                }, os.path.join(self.save_dir, 'best_model.pth'))
                
                print(f"       → ✓ BEST MODEL SAVED (Acc: {self.best_val_acc:.4f}, F1: {self.best_val_f1:.4f})")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"\n       → ⚠ EARLY STOPPING (No improvement for {self.patience} epochs)")
                    break
        
        print("="*200)
        print(f"✅ TRAINING COMPLETED!")
        print(f"   Best Val Accuracy: {self.best_val_acc:.4f} at Epoch {self.best_epoch}")
        print(f"   Best Val F1 Score: {self.best_val_f1:.4f}")
        print("="*200)
        
        return self.best_val_acc
    
    def evaluate_final(self):
        print("\n" + "="*200)
        print("FINAL EVALUATION ON TEST SET")
        print("="*200)
        
        # Load best checkpoint
        checkpoint = torch.load(os.path.join(self.save_dir, 'best_model.pth'))
        self.model.load_state_dict(checkpoint['model'])
        self.ema.shadow = checkpoint['ema']
        
        # Evaluate with EMA
        val_loss, val_metrics, val_y_true, val_y_pred, val_y_prob = self.validate(self.val_loader, use_ema=True)
        print(f"\n[Validation Set - EMA Model]")
        print(f"  Accuracy:    {val_metrics['accuracy']:.4f}")
        print(f"  Precision:   {val_metrics['precision']:.4f}")
        print(f"  Recall:      {val_metrics['recall']:.4f}")
        print(f"  F1 Score:    {val_metrics['f1']:.4f}")
        print(f"  Specificity: {val_metrics['specificity']:.4f}")
        print(f"  Sensitivity: {val_metrics['sensitivity']:.4f}")
        print(f"  AUC:         {val_metrics['auc']:.4f}")
        
        test_loss, test_metrics, test_y_true, test_y_pred, test_y_prob = self.validate(self.test_loader, use_ema=True)
        print(f"\n[Test Set - EMA Model]")
        print(f"  Accuracy:    {test_metrics['accuracy']:.4f}")
        print(f"  Precision:   {test_metrics['precision']:.4f}")
        print(f"  Recall:      {test_metrics['recall']:.4f}")
        print(f"  F1 Score:    {test_metrics['f1']:.4f}")
        print(f"  Specificity: {test_metrics['specificity']:.4f}")
        print(f"  Sensitivity: {test_metrics['sensitivity']:.4f}")
        print(f"  AUC:         {test_metrics['auc']:.4f}")
        
        print_classification_report(test_y_true, test_y_pred)
        
        print("\n[Generating Visualizations]")
        viz_dir = os.path.join(self.save_dir, 'visualizations')
        
        plot_training_curves(self.history, os.path.join(viz_dir, 'training_curves.png'))
        plot_confusion_matrix(test_y_true, test_y_pred, os.path.join(viz_dir, 'confusion_matrix.png'))
        plot_roc_curve(test_y_true, test_y_prob, os.path.join(viz_dir, 'roc_curve.png'))
        plot_pr_curve(test_y_true, test_y_prob, os.path.join(viz_dir, 'pr_curve.png'))
        
        adj_matrix = self.model.get_adjacency_matrix()
        plot_adjacency_matrix(adj_matrix, os.path.join(viz_dir, 'adjacency_matrix.png'))
        
        save_metrics_to_csv(self.history, os.path.join(self.save_dir, 'training_history.csv'))
        
        print("\n✅ ALL VISUALIZATIONS SAVED!")
        print(f"   Location: {viz_dir}")
        print("="*200 + "\n")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/gnn_transformer_v4_ultrastable'
    
    print(f"\n[Device] {device}")
    
    # === 1. LOAD DATA ===
    print("\n[1/4] Loading & Preprocessing...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.subject_stratified_split(X, y, subjects)
    X_train, X_val, X_test = preprocessor.normalize_data(X_train, X_val, X_test)
    
    # === 2. CREATE DATALOADERS ===
    print(f"\n[2/4] Creating DataLoaders...")
    train_dataset = SimpleDataset(X_train, y_train)
    val_dataset = SimpleDataset(X_val, y_val)
    test_dataset = SimpleDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"   Train: {len(train_dataset)} samples | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    
    # === 3. CREATE ULTRA-STABLE MODEL (1.8M params) ===
    print(f"\n[3/4] Creating Ultra-Stable GNN-Transformer v4...")
    model = UltraStableGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=80,
        transformer_dim=160,
        num_heads=4,
        num_layers=4,
        dropout=0.45
    ).to(device)
    
    n_params = count_parameters(model)
    print(f"   Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # === 4. ULTRA-STABLE TRAINING SETUP ===
    print(f"\n[4/4] Setting up Ultra-Stable Training...")
    
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=5e-4)  # Lower LR, higher WD
    
    # Warmup: 5 epochs to 1e-4
    def warmup_lambda(epoch):
        if epoch <= 5:
            return epoch / 5
        return 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)
    
    print(f"   Loss: Focal (α=0.6, γ=2.0)")
    print(f"   Optimizer: AdamW (lr=1.5e-4, wd=5e-4)")
    print(f"   Scheduler: Warmup(5) + ReduceLROnPlateau (patience=3)")
    print(f"   Regularization: Dropout=0.45, GradClip=0.5, EMA (decay=0.999), SWA (start=10)")
    print(f"   Model: 1.8M params (optimal)")
    print(f"   AMP: {'Enabled' if device.type == 'cuda' else 'Disabled'}")
    
    # === 5. TRAIN ===
    trainer = UltraStableTrainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, warmup_scheduler, plateau_scheduler,
        device, save_dir, epochs=100, patience=20, grad_clip=0.5
    )
    
    best_acc = trainer.train()
    
    # === 6. FINAL EVALUATION ===
    trainer.evaluate_final()
    
    # === 7. FINAL MESSAGE ===
    print(f"\n{'='*200}")
    if best_acc >= 0.95:
        print(f"🚀 EXCELLENT! Val Acc: {best_acc:.2%} → TARGET ACHIEVED!")
    elif best_acc >= 0.92:
        print(f"✅ VERY GOOD! Val Acc: {best_acc:.2%} → Close to target")
    elif best_acc >= 0.90:
        print(f"✅ GOOD! Val Acc: {best_acc:.2%} → Improving")
    else:
        print(f"⚠️ Val Acc: {best_acc:.2%} → Needs more work")
    print(f"{'='*200}\n")


if __name__ == '__main__':
    main()
