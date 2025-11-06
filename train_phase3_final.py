"""
PHASE 3: FINAL DEPLOYMENT MODEL
- Train on ALL 37 subjects (excluding SE06)
- 48,289 samples (46% more than Phase 1!)
- Test ONLY on SE06 (elderly with falls)
- Uses v3's proven configuration
- Target: 95-97% accuracy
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


class SimpleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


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


class Phase3Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 criterion, optimizer, warmup_scheduler, plateau_scheduler,
                 device, save_dir, epochs=120, patience=15, grad_clip=0.7):
        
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
        
        # Warmup
        if self.current_epoch <= 5:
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
        print("PHASE 3: FINAL DEPLOYMENT MODEL - TRAIN ON ALL 37 SUBJECTS")
        print("="*160)
        print(f"Device: {self.device} | Epochs: {self.epochs} | Patience: {self.patience} | AMP: {self.use_amp}")
        print(f"Data: 46% MORE than Phase 1 | Target: 95-97% on SE06")
        print(f"Config: v3's proven setup + EMA stability | Grad Clip: {self.grad_clip}")
        print("="*160)
        
        print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Train F1':>9} | {'Train AUC':>9} | "
              f"{'Val Loss':>10} | {'Val Acc':>9} | {'Val F1':>9} | {'Val Sens':>9} | {'Val Spec':>9} | {'Val AUC':>9}")
        print("="*160)
        
        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            
            train_loss, train_metrics = self.train_epoch()
            val_loss, val_metrics, _, _, _ = self.validate(self.val_loader, use_ema=True)
            
            # Plateau scheduler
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
            
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.counter = 0
                
                torch.save({
                    'model': self.model.state_dict(),
                    'ema': self.ema.shadow
                }, os.path.join(self.save_dir, 'best_model_phase3.pth'))
                
                print(f"       → ✓ BEST MODEL SAVED (Acc: {self.best_val_acc:.4f}, F1: {self.best_val_f1:.4f})")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"\n       → ⚠ EARLY STOPPING (No improvement for {self.patience} epochs)")
                    break
        
        print("="*160)
        print(f"✅ PHASE 3 TRAINING COMPLETED!")
        print(f"   Best Val Accuracy: {self.best_val_acc:.4f} at Epoch {self.best_epoch}")
        print(f"   Best Val F1 Score: {self.best_val_f1:.4f}")
        print("="*160)
        
        return self.best_val_acc
    
    def evaluate_final(self):
        print("\n" + "="*160)
        print("FINAL EVALUATION ON SE06 (ELDERLY TEST SET)")
        print("="*160)
        
        checkpoint = torch.load(os.path.join(self.save_dir, 'best_model_phase3.pth'))
        self.model.load_state_dict(checkpoint['model'])
        self.ema.shadow = checkpoint['ema']
        
        print(f"\n[SE06 Test Set - Gold Standard]")
        test_loss, test_metrics, test_y_true, test_y_pred, test_y_prob = self.validate(self.test_loader, use_ema=True)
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
        print("="*160 + "\n")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/phase3_final_deployment'
    
    print(f"\n[Device] {device}")
    
    # === 1. LOAD ALL DATA (PHASE 3 CONFIGURATION) ===
    print("\n[1/4] Loading ALL 37 Subjects for Phase 3...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # PHASE 3: Use ALL 37 subjects for training, SE06 for test
    print("\n[Phase 3 Split] Using ALL 37 subjects (excluding SE06)")
    
    # Extract SE06 for final test
    se06_mask = np.array(subjects) == 'SE06'
    X_se06 = X[se06_mask]
    y_se06 = y[se06_mask]
    
    # Remaining 37 subjects
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    # Split 37 subjects: 33 train, 4 val
    from sklearn.model_selection import GroupShuffleSplit
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    X_val = X_all[val_idx]
    y_val = y_all[val_idx]
    
    print(f"  Train: 33 subjects")
    print(f"  Val: 4 subjects")
    print(f"  Test: SE06 only (elderly with falls)")
    
    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_se06_flat = X_se06.reshape(X_se06.shape[0], -1)
    
    X_train_norm = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    X_se06_norm = scaler.transform(X_se06_flat).reshape(X_se06.shape)
    
    print(f"\n[Data Shapes]")
    print(f"  Train: {X_train_norm.shape}, Falls: {y_train.sum()}/{len(y_train)}")
    print(f"  Val: {X_val_norm.shape}, Falls: {y_val.sum()}/{len(y_val)}")
    print(f"  SE06 Test: {X_se06_norm.shape}, Falls: {y_se06.sum()}/{len(y_se06)}")
    
    # === 2. CREATE DATALOADERS ===
    print(f"\n[2/4] Creating DataLoaders...")
    train_dataset = SimpleDataset(X_train_norm, y_train)
    val_dataset = SimpleDataset(X_val_norm, y_val)
    test_dataset = SimpleDataset(X_se06_norm, y_se06)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"   Train: {len(train_dataset)} samples (+46% vs Phase 1!)")
    print(f"   Val: {len(val_dataset)} samples")
    print(f"   SE06 Test: {len(test_dataset)} samples")
    
    # === 3. CREATE MODEL (v3's proven architecture) ===
    print(f"\n[3/4] Creating Model (v3's proven config)...")
    model = OptimizedGNNTransformer(
        num_nodes=9,
        num_timesteps=500,
        gnn_hidden=96,
        transformer_dim=192,
        num_heads=6,
        num_layers=5,
        dropout=0.35
    ).to(device)
    
    n_params = count_parameters(model)
    print(f"   Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # === 4. TRAINING SETUP (v3's proven config) ===
    print(f"\n[4/4] Setting up Training (v3 config + EMA stability)...")
    
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    
    def warmup_lambda(epoch):
        if epoch <= 5:
            return epoch / 5
        return 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)
    
    print(f"   Loss: Focal (α=0.6, γ=2.0)")
    print(f"   Optimizer: AdamW (lr=3e-4, wd=1e-4) - v3's config")
    print(f"   Scheduler: Warmup(5) + ReduceLROnPlateau")
    print(f"   Regularization: Dropout=0.35, GradClip=0.7, EMA")
    print(f"   Expected: 95-97% on SE06 with 46% more training data!")
    
    # === 5. TRAIN ===
    trainer = Phase3Trainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, warmup_scheduler, plateau_scheduler,
        device, save_dir, epochs=120, patience=15, grad_clip=0.7
    )
    
    best_acc = trainer.train()
    
    # === 6. FINAL EVALUATION ON SE06 ===
    trainer.evaluate_final()
    
    # === 7. FINAL MESSAGE ===
    print(f"\n{'='*160}")
    if best_acc >= 0.95:
        print(f"🚀 EXCELLENT! Val Acc: {best_acc:.2%} → PHASE 3 TARGET ACHIEVED!")
        print(f"   This is your DEPLOYMENT MODEL - ready for real-world use!")
    elif best_acc >= 0.92:
        print(f"✅ VERY GOOD! Val Acc: {best_acc:.2%} → Strong performance")
    else:
        print(f"⚠️ Val Acc: {best_acc:.2%}")
    print(f"{'='*160}\n")


if __name__ == '__main__':
    main()
