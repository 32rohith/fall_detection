"""
MST-TGAT Training Script
Two-Phase Training:
  - Phase 1: Fast validation on 37 subjects (SE06 excluded) - Target: 95%+
  - Phase 3: Final model on all 37 subjects, test on SE06 - Target: 97.5%+

Based on specifications for publishable IEEE JBHI paper
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import time
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from data_preprocessing import SisFallPreprocessor
from model_mst_tgat import MST_TGAT, count_parameters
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
    """EMA for smoother and more stable predictions"""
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


class MST_TGAT_Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 criterion, optimizer, warmup_scheduler, plateau_scheduler,
                 device, save_dir, phase, epochs=100, patience=15, grad_clip=1.0):
        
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
        self.phase = phase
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
        
        # Warmup scheduler for first 5 epochs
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
    
    def print_epoch_metrics(self, epoch, train_loss, train_metrics, val_loss, val_metrics, lr):
        print(f"{epoch:5d} | "
              f"{lr:8.6f} | "
              f"{train_loss:10.4f} | "
              f"{train_metrics['accuracy']:9.4f} | "
              f"{train_metrics['f1']:9.4f} | "
              f"{val_loss:10.4f} | "
              f"{val_metrics['accuracy']:9.4f} | "
              f"{val_metrics['f1']:9.4f} | "
              f"{val_metrics['sensitivity']:9.4f} | "
              f"{val_metrics['specificity']:9.4f} | "
              f"{val_metrics['auc']:9.4f}")
    
    def train(self):
        print("\n" + "="*160)
        print(f"MST-TGAT {self.phase.upper()}: Multi-Scale TCN + Dynamic Graph Attention + Transformer")
        print("="*160)
        print(f"Device: {self.device} | Epochs: {self.epochs} | Patience: {self.patience} | AMP: {self.use_amp}")
        print(f"Target: {'95%+ Val Acc' if self.phase == 'phase1' else '97.5%+ SE06 Acc'}")
        print(f"Architecture: MS-TCN (1x1,3x3,5x5) + GAT (9x9) + Transformer (6L, 8H) + Hierarchical Pool")
        print("="*160)
        
        print(f"{'Epoch':>5} | {'LR':>8} | {'Train Loss':>10} | {'Train Acc':>9} | {'Train F1':>9} | "
              f"{'Val Loss':>10} | {'Val Acc':>9} | {'Val F1':>9} | {'Val Sens':>9} | {'Val Spec':>9} | {'Val AUC':>9}")
        print("="*160)
        
        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            
            train_loss, train_metrics = self.train_epoch()
            val_loss, val_metrics, _, _, _ = self.validate(self.val_loader, use_ema=True)
            
            # Apply plateau scheduler after warmup
            if epoch > 5:
                self.plateau_scheduler.step(val_loss)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_f1'].append(train_metrics['f1'])
            self.history['train_auc'].append(train_metrics['auc'])
            
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            
            self.print_epoch_metrics(epoch, train_loss, train_metrics, val_loss, val_metrics, current_lr)
            
            # Save best model based on F1 score (as specified)
            if val_metrics['f1'] > self.best_val_f1:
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
                }, os.path.join(self.save_dir, f'best_{self.phase}.pth'))
                
                print(f"       → ✓ BEST MODEL SAVED (Acc: {self.best_val_acc:.4f}, F1: {self.best_val_f1:.4f})")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"\n       → ⚠ EARLY STOPPING (No improvement for {self.patience} epochs)")
                    break
        
        print("="*160)
        print(f"✅ {self.phase.upper()} TRAINING COMPLETED!")
        print(f"   Best Val Accuracy: {self.best_val_acc:.4f} at Epoch {self.best_epoch}")
        print(f"   Best Val F1 Score: {self.best_val_f1:.4f}")
        print("="*160)
        
        return self.best_val_acc, self.best_val_f1
    
    def evaluate_final(self):
        print("\n" + "="*160)
        print("FINAL EVALUATION ON SE06 (ELDERLY WITH FALLS - GOLD STANDARD)")
        print("="*160)
        
        checkpoint = torch.load(os.path.join(self.save_dir, f'best_{self.phase}.pth'))
        self.model.load_state_dict(checkpoint['model'])
        self.ema.shadow = checkpoint['ema']
        
        print(f"\n[SE06 Test Set - Gold Standard for Elderly Falls]")
        test_loss, test_metrics, test_y_true, test_y_pred, test_y_prob = self.validate(self.test_loader, use_ema=True)
        print(f"  Accuracy:    {test_metrics['accuracy']:.4f} ({'✅ TARGET!' if test_metrics['accuracy'] >= 0.975 else ''})")
        print(f"  Precision:   {test_metrics['precision']:.4f}")
        print(f"  Recall:      {test_metrics['recall']:.4f}")
        print(f"  F1 Score:    {test_metrics['f1']:.4f} ({'✅ TARGET!' if test_metrics['f1'] >= 0.95 else ''})")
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
        
        # Save learned adjacency matrix (KEY NOVELTY for paper!)
        adj_matrix = self.model.get_adjacency_matrix()
        plot_adjacency_matrix(adj_matrix, os.path.join(viz_dir, 'learned_adjacency_9x9.png'))
        
        save_metrics_to_csv(self.history, os.path.join(self.save_dir, 'training_history.csv'))
        
        print("\n✅ ALL VISUALIZATIONS SAVED!")
        print(f"   Location: {viz_dir}")
        print(f"   ** Check learned_adjacency_9x9.png for sensor relationships (KEY for paper!) **")
        print("="*160 + "\n")
        
        return test_metrics


def run_phase1():
    """Phase 1: Fast validation on 37 subjects (SE06 excluded)"""
    print("\n" + "="*160)
    print("PHASE 1: FAST VALIDATION")
    print("="*160)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/mst_tgat_phase1'
    
    # Load data with Phase 1 settings
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.75,
        max_adl_per_subject=800  # Phase 1 setting
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Exclude SE06
    se06_mask = np.array(subjects) == 'SE06'
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    # Split: 33 train, 4 val
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    
    # Normalize
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    
    print(f"\n[Data] Train: {len(X_train)} | Val: {len(X_val)}")
    
    # Create loaders
    train_loader = DataLoader(SimpleDataset(X_train_norm, y_train), batch_size=256, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(SimpleDataset(X_val_norm, y_val), batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = None  # No test in Phase 1
    
    # Create model
    model = MST_TGAT(dropout=0.3).to(device)
    print(f"\n[Model] Parameters: {count_parameters(model):,} ({count_parameters(model)/1e6:.2f}M)")
    
    # Training setup for Phase 1
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    
    def warmup_lambda(epoch):
        return epoch / 5 if epoch <= 5 else 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)
    
    print(f"[Training] LR: 2e-4 | Batch: 256 | Epochs: 30 | Patience: 10")
    
    # Train
    trainer = MST_TGAT_Trainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, warmup_scheduler, plateau_scheduler,
        device, save_dir, phase='phase1', epochs=30, patience=10, grad_clip=1.0
    )
    
    best_acc, best_f1 = trainer.train()
    
    print(f"\n{'='*160}")
    if best_acc >= 0.95:
        print(f"🎉 PHASE 1 SUCCESS! Val Acc: {best_acc:.2%} → TARGET ACHIEVED (95%+)!")
    else:
        print(f"⚠️  PHASE 1: Val Acc: {best_acc:.2%} (Target: 95%+)")
    print(f"{'='*160}\n")
    
    return best_acc >= 0.95


def run_phase3():
    """Phase 3: Final model on all 37 subjects, test on SE06"""
    print("\n" + "="*160)
    print("PHASE 3: FINAL DEPLOYMENT MODEL")
    print("="*160)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/mst_tgat_phase3_final'
    
    # Load data with Phase 3 settings
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.75,
        max_adl_per_subject=1200  # Phase 3: more data
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Extract SE06 for test
    se06_mask = np.array(subjects) == 'SE06'
    X_se06, y_se06 = X[se06_mask], y[se06_mask]
    
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    # Split: 33 train, 4 val
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    
    # Normalize
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    X_se06_norm = scaler.transform(X_se06.reshape(X_se06.shape[0], -1)).reshape(X_se06.shape)
    
    print(f"\n[Data] Train: {len(X_train)} | Val: {len(X_val)} | SE06 Test: {len(X_se06)}")
    
    # Create loaders
    train_loader = DataLoader(SimpleDataset(X_train_norm, y_train), batch_size=128, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(SimpleDataset(X_val_norm, y_val), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(SimpleDataset(X_se06_norm, y_se06), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    
    # Create model
    model = MST_TGAT(dropout=0.3).to(device)
    print(f"\n[Model] Parameters: {count_parameters(model):,} ({count_parameters(model)/1e6:.2f}M)")
    
    # Training setup for Phase 3
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    def warmup_lambda(epoch):
        return epoch / 5 if epoch <= 5 else 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)
    
    print(f"[Training] LR: 1e-4 | Batch: 128 | Epochs: 80 | Patience: 15")
    
    # Train
    trainer = MST_TGAT_Trainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, warmup_scheduler, plateau_scheduler,
        device, save_dir, phase='phase3', epochs=80, patience=15, grad_clip=1.0
    )
    
    best_acc, best_f1 = trainer.train()
    
    # Final evaluation on SE06
    test_metrics = trainer.evaluate_final()
    
    print(f"\n{'='*160}")
    if test_metrics['accuracy'] >= 0.975:
        print(f"🚀 PHASE 3 SUCCESS! SE06 Acc: {test_metrics['accuracy']:.2%} → TARGET ACHIEVED (97.5%+)!")
        print(f"   F1 Score: {test_metrics['f1']:.4f} → {'✅ TARGET!' if test_metrics['f1'] >= 0.95 else ''}")
        print(f"   ** THIS IS YOUR IEEE JBHI PAPER! **")
    elif test_metrics['accuracy'] >= 0.95:
        print(f"✅ PHASE 3 STRONG! SE06 Acc: {test_metrics['accuracy']:.2%} (Target: 97.5%+)")
    else:
        print(f"⚠️  PHASE 3: SE06 Acc: {test_metrics['accuracy']:.2%} (Target: 97.5%+)")
    print(f"{'='*160}\n")


def main():
    print("\n" + "="*160)
    print("MST-TGAT: TWO-PHASE TRAINING PIPELINE")
    print("Multi-Scale TCN + Dynamic Graph Attention + Transformer")
    print("="*160)
    print("Phase 1: Fast validation (30 epochs) → Target: 95%+ Val Acc")
    print("Phase 3: Final deployment (80 epochs) → Target: 97.5%+ SE06 Acc")
    print("="*160)
    
    choice = input("\nSelect phase to run:\n  [1] Phase 1 only (fast validation)\n  [3] Phase 3 only (final deployment)\n  [B] Both phases (Phase 1 → Phase 3)\n\nChoice: ")
    
    if choice == '1':
        run_phase1()
    elif choice == '3':
        run_phase3()
    elif choice.upper() == 'B':
        phase1_success = run_phase1()
        if phase1_success:
            print("\n✅ Phase 1 succeeded! Moving to Phase 3...")
            run_phase3()
        else:
            print("\n⚠️  Phase 1 didn't reach 95%. Continue to Phase 3? [y/n]: ", end="")
            cont = input()
            if cont.lower() == 'y':
                run_phase3()
    else:
        print("Invalid choice. Running Phase 3 (default)...")
        run_phase3()


if __name__ == '__main__':
    main()
