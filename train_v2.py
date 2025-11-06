"""
IMPROVED Training Script v2
- Larger model (2.5M params)
- Better training config (lower LR, cosine annealing)
- Label smoothing + Mixup augmentation
- Better regularization
- Target: 95%+ accuracy
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingWarmRestarts
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import time

from data_preprocessing import SisFallPreprocessor
from model_v2 import ImprovedGNNTransformer, count_parameters
from utils import (
    compute_metrics, 
    plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, plot_pr_curve, plot_adjacency_matrix,
    print_classification_report, save_metrics_to_csv
)

import warnings
warnings.filterwarnings('ignore')


class FocalLossWithLabelSmoothing(nn.Module):
    """Focal Loss with Label Smoothing for better generalization"""
    def __init__(self, alpha=0.6, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs, targets):
        inputs = inputs.view(-1)
        targets = targets.float()
        
        # Apply label smoothing
        targets_smooth = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # Binary cross entropy
        bce_loss = F.binary_cross_entropy(inputs, targets_smooth, reduction='none')
        
        # Focal loss weights
        pt = torch.exp(-bce_loss)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        focal_loss = focal_weight * bce_loss
        
        return focal_loss.mean()


class MixupDataset(Dataset):
    """Dataset with Mixup augmentation"""
    def __init__(self, X, y, mixup_alpha=0.2, use_mixup=True):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.mixup_alpha = mixup_alpha
        self.use_mixup = use_mixup
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        x, y = self.X[idx], self.y[idx]
        
        # Apply mixup only during training and with probability 0.5
        if self.use_mixup and torch.rand(1).item() < 0.5:
            # Sample another example
            idx2 = torch.randint(0, len(self.y), (1,)).item()
            x2, y2 = self.X[idx2], self.y[idx2]
            
            # Mixup
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            x = lam * x + (1 - lam) * x2
            y = lam * y + (1 - lam) * y2
        
        return x, y


class ImprovedTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 criterion, optimizer, warmup_scheduler, cosine_scheduler,
                 device, save_dir, epochs=100, patience=15, grad_clip=1.0):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.warmup_scheduler = warmup_scheduler
        self.cosine_scheduler = cosine_scheduler
        self.device = device
        self.save_dir = save_dir
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        
        # AMP
        self.use_amp = device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.counter = 0
        self.current_epoch = 0
        
        # History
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
            
            total_loss += loss.item()
            probs = output.squeeze().detach().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            # Round labels back to binary for metrics (Mixup creates continuous labels)
            target_binary = (target.cpu().numpy() > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(target_binary)
        
        # Update scheduler
        if self.current_epoch < 10:
            self.warmup_scheduler.step()
        else:
            self.cosine_scheduler.step()
        
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        return total_loss / len(self.train_loader), metrics
    
    def validate(self, loader):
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
        print("IMPROVED GNN-TRANSFORMER v2 TRAINING - TARGET: 95%+ ACCURACY")
        print("="*200)
        print(f"Device: {self.device} | Epochs: {self.epochs} | Patience: {self.patience} | AMP: {self.use_amp}")
        print("="*200)
        
        print(f"{'Epoch':>5} | "
              f"{'Train Loss':>10} | "
              f"{'Train Acc':>9} | {'Train Prec':>9} | {'Train Rec':>9} | {'Train F1':>9} | {'Train Spec':>9} | {'Train Sens':>9} | {'Train AUC':>9} | "
              f"{'Val Loss':>10} | "
              f"{'Val Acc':>9} | {'Val Prec':>9} | {'Val Rec':>9} | {'Val F1':>9} | {'Val Spec':>9} | {'Val Sens':>9} | {'Val AUC':>9}")
        print("="*200)
        
        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            start = time.time()
            
            train_loss, train_metrics = self.train_epoch()
            val_loss, val_metrics, _, _, _ = self.validate(self.val_loader)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_f1'].append(train_metrics['f1'])
            self.history['train_auc'].append(train_metrics['auc'])
            
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            
            self.print_epoch_metrics(epoch, train_loss, train_metrics, val_loss, val_metrics)
            
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.counter = 0
                
                torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'best_model.pth'))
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
        
        self.model.load_state_dict(torch.load(os.path.join(self.save_dir, 'best_model.pth')))
        
        val_loss, val_metrics, val_y_true, val_y_pred, val_y_prob = self.validate(self.val_loader)
        print(f"\n[Validation Set]")
        print(f"  Accuracy:    {val_metrics['accuracy']:.4f}")
        print(f"  Precision:   {val_metrics['precision']:.4f}")
        print(f"  Recall:      {val_metrics['recall']:.4f}")
        print(f"  F1 Score:    {val_metrics['f1']:.4f}")
        print(f"  Specificity: {val_metrics['specificity']:.4f}")
        print(f"  Sensitivity: {val_metrics['sensitivity']:.4f}")
        print(f"  AUC:         {val_metrics['auc']:.4f}")
        
        test_loss, test_metrics, test_y_true, test_y_pred, test_y_prob = self.validate(self.test_loader)
        print(f"\n[Test Set]")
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
    save_dir = 'results/gnn_transformer_v2'
    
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
    
    # === 2. CREATE DATALOADERS (with Mixup for train) ===
    print(f"\n[2/4] Creating DataLoaders with Mixup...")
    train_dataset = MixupDataset(X_train, y_train, mixup_alpha=0.2, use_mixup=True)
    val_dataset = MixupDataset(X_val, y_val, use_mixup=False)
    test_dataset = MixupDataset(X_test, y_test, use_mixup=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"   Train: {len(train_dataset)} samples | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    
    # === 3. CREATE IMPROVED MODEL ===
    print(f"\n[3/4] Creating Improved GNN-Transformer v2...")
    model = ImprovedGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=128,
        transformer_dim=256,
        num_heads=8,
        num_layers=6,
        dropout=0.4
    ).to(device)
    
    n_params = count_parameters(model)
    print(f"   Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # === 4. TRAINING COMPONENTS (Improved) ===
    print(f"\n[4/4] Setting up Training (Improved Config)...")
    criterion = FocalLossWithLabelSmoothing(alpha=0.6, gamma=2.0, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)  # Lower LR
    
    # Warmup (10 epochs: 0 → 1e-4)
    def warmup_lambda(epoch):
        if epoch < 10:
            return (epoch + 1) / 10
        return 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    
    # Cosine annealing with warm restarts (after warmup)
    cosine_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    
    print(f"   Loss: Focal + Label Smoothing (α=0.6, γ=2.0, smooth=0.1)")
    print(f"   Optimizer: AdamW (lr=1e-4, wd=1e-4)")
    print(f"   Scheduler: Warmup(10) + CosineAnnealingWarmRestarts")
    print(f"   Augmentation: Mixup (α=0.2)")
    print(f"   Regularization: Dropout=0.4, GradClip=1.0")
    print(f"   Model: 2.5M params (3x larger)")
    print(f"   AMP: {'Enabled' if device.type == 'cuda' else 'Disabled'}")
    
    # === 5. TRAIN ===
    trainer = ImprovedTrainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, warmup_scheduler, cosine_scheduler,
        device, save_dir, epochs=100, patience=15, grad_clip=1.0
    )
    
    best_acc = trainer.train()
    
    # === 6. FINAL EVALUATION ===
    trainer.evaluate_final()
    
    # === 7. FINAL MESSAGE ===
    print(f"\n{'='*200}")
    if best_acc >= 0.95:
        print(f"🚀 EXCELLENT! Val Acc: {best_acc:.2%} → TARGET ACHIEVED!")
    elif best_acc >= 0.90:
        print(f"✅ GOOD! Val Acc: {best_acc:.2%} → Close to target")
    else:
        print(f"⚠️ Val Acc: {best_acc:.2%} → Needs improvement")
    print(f"{'='*200}\n")


if __name__ == '__main__':
    main()
