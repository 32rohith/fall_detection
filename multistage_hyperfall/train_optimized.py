"""
MultiStage-HyperFall - OPTIMIZED Training for 98%+ Accuracy
============================================================

Training Strategy (Inspired by HMC-MIL Success):
- Use SisFallPreprocessor to load ALL 38 subjects
- Balance dataset for equal ADL/Fall representation
- Standardize data (CRITICAL for 98%+)
- Advanced data augmentation
- Focal Loss + Label Smoothing
- Cosine Annealing with Warm Restarts
- Mixed Precision Training
- Gradient Accumulation
- Print metrics every epoch
- Visualizations at the end

Target: 98%+ Test Accuracy
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import autocast, GradScaler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json
from datetime import datetime

# Add parent directory to import shared modules
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

# Import model and utilities
from multistage_hyperfall_model import MultiStageHyperFall
from data_preprocessing import SisFallPreprocessor
from data_augmentation import TimeSeriesAugmentation
from utils import (
    compute_metrics, plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, plot_pr_curve, print_classification_report, save_metrics_to_csv
)

import warnings
warnings.filterwarnings('ignore')


class AugmentedDataset(Dataset):
    """Dataset with advanced on-the-fly augmentation"""
    def __init__(self, X, y, augment=False, aug_prob=0.6):
        self.X = X
        self.y = y
        self.augment = augment
        self.augmenter = TimeSeriesAugmentation(aug_prob=aug_prob) if augment else None
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        x = self.X[idx].copy()
        y = self.y[idx]
        
        if self.augment and self.augmenter is not None:
            x = self.augmenter(x)
        
        return torch.FloatTensor(x), torch.FloatTensor([y])


class FocalLoss(nn.Module):
    """
    Focal Loss with Label Smoothing for handling class imbalance
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """
    def __init__(self, alpha=0.7, gamma=2.5, label_smoothing=0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(self, logits, targets):
        targets = targets.view(-1).float()
        logits = logits.view(-1)
        
        # Label smoothing
        targets_smooth = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # Binary cross-entropy
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets_smooth, reduction='none')
        
        # Focal term
        pt = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, pt, 1 - pt)
        focal_term = (1 - pt) ** self.gamma
        
        # Alpha weighting
        alpha_t = torch.where(targets > 0.5, self.alpha, 1 - self.alpha)
        
        loss = alpha_t * focal_term * bce_loss
        return loss.mean()


def train_epoch(model, train_loader, optimizer, criterion, scaler, device, grad_accum_steps=1):
    """Train for one epoch with gradient accumulation"""
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_probs = []
    
    optimizer.zero_grad()
    
    pbar = tqdm(train_loader, desc="Training")
    for batch_idx, (data, targets) in enumerate(pbar):
        data = data.to(device)
        targets = targets.to(device)
        
        # Mixed precision training
        with autocast():
            logits = model(data)
            loss = criterion(logits, targets) / grad_accum_steps
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        
        # Gradient accumulation
        if (batch_idx + 1) % grad_accum_steps == 0:
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        # Metrics
        total_loss += loss.item() * grad_accum_steps
        with torch.no_grad():
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy().flatten())
        
        pbar.set_postfix({'loss': f'{loss.item() * grad_accum_steps:.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    metrics = compute_metrics(np.array(all_targets), np.array(all_preds), np.array(all_probs))
    
    return avg_loss, metrics


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for data, targets in tqdm(val_loader, desc="Validation"):
            data = data.to(device)
            targets = targets.to(device)
            
            logits = model(data)
            loss = criterion(logits, targets)
            
            total_loss += loss.item()
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)
            
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy().flatten())
            all_probs.extend(probs)
    
    avg_loss = total_loss / len(val_loader)
    all_targets_np = np.array(all_targets)
    all_preds_np = np.array(all_preds)
    all_probs_np = np.array(all_probs)
    
    metrics = compute_metrics(all_targets_np, all_preds_np, all_probs_np)
    
    return avg_loss, metrics, all_probs_np


def main():
    print("="*160)
    print("MULTISTAGE-HYPERFALL - OPTIMIZED TRAINING FOR 98%+ ACCURACY")
    print("="*160)
    print("\nStrategy: Multi-Stream Fusion (Statistical + Transformer + Virtual Skeleton ST-GCN)")
    print("Dataset: SisFall (ALL 38 subjects)")
    print("Target: 98%+ Test Accuracy\n")
    print("="*160)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[Device] {device}")
    
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Save directory
    save_dir = 'results'
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Hyperparameters
    config = {
        'batch_size': 64,  # Larger batch for better gradient estimates
        'epochs': 80,  # More epochs
        'learning_rate': 1e-4,  # Moderate LR
        'weight_decay': 1e-4,  # L2 regularization
        'dropout': 0.2,  # Lower dropout
        'focal_alpha': 0.7,
        'focal_gamma': 2.5,
        'label_smoothing': 0.05,
        'patience': 20,  # More patience
        'grad_accum_steps': 2,  # Gradient accumulation
        'aug_prob': 0.6
    }
    
    print(f"\n[Configuration]")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # === 1. LOAD DATA (EXACTLY LIKE HMC-MIL) ===
    print(f"\n{'='*160}")
    print("[1/7] Loading ALL 38 Subjects (SisFall Dataset)...")
    print("="*160)
    
    preprocessor = SisFallPreprocessor(
        data_dir='../SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    print(f"\n[Using ALL 38 subjects]")
    print(f"  Total samples: {len(X):,}")
    print(f"  Falls: {y.sum():,}/{len(y)} ({y.sum()/len(y)*100:.1f}%)")
    print(f"  ADL: {(1-y).sum():,}/{len(y)} ({(1-y).sum()/len(y)*100:.1f}%)")
    
    # Standard train/val/test split (70/15/15)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42, stratify=y_train_val
    )
    
    # === 2. NORMALIZE DATA (CRITICAL!) ===
    print(f"\n{'='*160}")
    print("[2/7] Normalizing Data (StandardScaler - CRITICAL FOR 98%+)...")
    print("="*160)
    
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    X_train_norm = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    X_test_norm = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    print(f"\n[Data Split - 70/15/15]")
    print(f"  Train: {X_train_norm.shape}, Falls: {y_train.sum():,}/{len(y_train)}")
    print(f"  Val:   {X_val_norm.shape}, Falls: {y_val.sum():,}/{len(y_val)}")
    print(f"  Test:  {X_test_norm.shape}, Falls: {y_test.sum():,}/{len(y_test)}")
    
    # === 3. CREATE DATALOADERS ===
    print(f"\n{'='*160}")
    print("[3/7] Creating DataLoaders with Advanced Augmentation...")
    print("="*160)
    
    train_dataset = AugmentedDataset(X_train_norm, y_train, augment=True, aug_prob=config['aug_prob'])
    val_dataset = AugmentedDataset(X_val_norm, y_val, augment=False)
    test_dataset = AugmentedDataset(X_test_norm, y_test, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"\n  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # === 4. CREATE MODEL ===
    print(f"\n{'='*160}")
    print("[4/7] Creating MultiStage-HyperFall Model...")
    print("="*160)
    
    model = MultiStageHyperFall(dropout=config['dropout']).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n  Model: MultiStage-HyperFall")
    print(f"  Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params*4/1024/1024:.2f} MB (FP32)")
    
    # === 5. SETUP TRAINING ===
    print(f"\n{'='*160}")
    print("[5/7] Setting up Optimized Training...")
    print("="*160)
    
    criterion = FocalLoss(
        alpha=config['focal_alpha'],
        gamma=config['focal_gamma'],
        label_smoothing=config['label_smoothing']
    )
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999)
    )
    
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,  # Restart every 10 epochs
        T_mult=2,  # Double the restart interval after each restart
        eta_min=1e-6
    )
    
    scaler = GradScaler()
    
    print(f"\n  Optimizer: AdamW")
    print(f"  Scheduler: CosineAnnealingWarmRestarts")
    print(f"  Loss: Focal Loss (alpha={config['focal_alpha']}, gamma={config['focal_gamma']})")
    print(f"  Mixed Precision: Enabled")
    print(f"  Gradient Accumulation: {config['grad_accum_steps']} steps")
    
    # === 6. TRAINING LOOP ===
    print(f"\n{'='*160}")
    print("[6/7] Training MultiStage-HyperFall...")
    print("="*160)
    print(f"\nTarget: 98%+ Test Accuracy")
    print(f"Epochs: {config['epochs']}, Early Stopping Patience: {config['patience']}\n")
    
    best_val_acc = 0.0
    best_val_f1 = 0.0
    patience_counter = 0
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': []
    }
    
    for epoch in range(config['epochs']):
        print(f"\n{'='*160}")
        print(f"Epoch {epoch+1}/{config['epochs']}")
        print("="*160)
        
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, scaler, device,
            grad_accum_steps=config['grad_accum_steps']
        )
        
        # Validate
        val_loss, val_metrics, val_probs = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log
        print(f"\n[Train] Loss: {train_loss:.4f} | Acc: {train_metrics['accuracy']*100:.2f}% | Prec: {train_metrics['precision']*100:.2f}% | Rec: {train_metrics['recall']*100:.2f}% | F1: {train_metrics['f1']*100:.2f}%")
        print(f"[Val]   Loss: {val_loss:.4f} | Acc: {val_metrics['accuracy']*100:.2f}% | Prec: {val_metrics['precision']*100:.2f}% | Rec: {val_metrics['recall']*100:.2f}% | F1: {val_metrics['f1']*100:.2f}% | AUC: {val_metrics['auc']*100:.2f}%")
        print(f"[LR]    {current_lr:.2e}")
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_val_f1 = val_metrics['f1']
            patience_counter = 0
            
            print(f"\n>>> NEW BEST! Val Acc: {val_metrics['accuracy']*100:.2f}%, F1: {val_metrics['f1']*100:.2f}%")
            print(f">>> Saving checkpoint...")
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
                'config': config
            }, 'models/best_multistage_hyperfall.pth')
        else:
            patience_counter += 1
            print(f"\n[Patience: {patience_counter}/{config['patience']}] (Best Val Acc: {best_val_acc*100:.2f}%)")
            
            if patience_counter >= config['patience']:
                print(f"\nEarly stopping triggered!")
                break
    
    # === 7. FINAL EVALUATION ===
    print(f"\n{'='*160}")
    print("[7/7] FINAL EVALUATION ON TEST SET")
    print("="*160)
    
    # Load best model
    checkpoint = torch.load('models/best_multistage_hyperfall.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_metrics, test_probs = validate(model, test_loader, criterion, device)
    
    print(f"\n[FINAL TEST RESULTS]")
    print(f"  Accuracy:  {test_metrics['accuracy']*100:.2f}%")
    print(f"  Precision: {test_metrics['precision']*100:.2f}%")
    print(f"  Recall:    {test_metrics['recall']*100:.2f}%")
    print(f"  F1-Score:  {test_metrics['f1']*100:.2f}%")
    print(f"  AUC-ROC:   {test_metrics['auc']*100:.2f}%")
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    test_preds = (test_probs > 0.5).astype(int)
    cm = confusion_matrix(y_test, test_preds)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n[Confusion Matrix]")
    print(f"  TN: {tn:5d}  |  FP: {fp:4d}")
    print(f"  FN: {fn:4d}  |  TP: {tp:5d}")
    
    print(f"\n[Class-wise Accuracy]")
    print(f"  ADL:  {tn/(tn+fp)*100:.2f}% ({tn}/{tn+fp})")
    print(f"  Fall: {tp/(tp+fn)*100:.2f}% ({tp}/{tp+fn})")
    
    # === VISUALIZATIONS ===
    print(f"\n{'='*160}")
    print("Generating Visualizations...")
    print("="*160)
    
    # Training curves
    plot_training_curves(history, save_path=os.path.join(save_dir, 'training_curves.png'))
    
    # Confusion matrix
    plot_confusion_matrix(cm, classes=['ADL', 'Fall'], save_path=os.path.join(save_dir, 'confusion_matrix.png'))
    
    # ROC curve
    plot_roc_curve(y_test, test_probs, save_path=os.path.join(save_dir, 'roc_curve.png'))
    
    # PR curve
    plot_pr_curve(y_test, test_probs, save_path=os.path.join(save_dir, 'pr_curve.png'))
    
    # Classification report
    print_classification_report(y_test, test_preds, target_names=['ADL', 'Fall'])
    
    # Save metrics
    save_metrics_to_csv(test_metrics, save_path=os.path.join(save_dir, 'test_metrics.csv'))
    
    print(f"\nVisualizations saved to: {save_dir}/")
    
    # === FINAL MESSAGE ===
    print(f"\n{'='*160}")
    if test_metrics['accuracy'] >= 0.98:
        print("SUCCESS! ACHIEVED 98%+ ACCURACY!")
        print(f"Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
        print("Ready for publication and real-world deployment!")
    elif test_metrics['accuracy'] >= 0.97:
        print("EXCELLENT! Very Close to 98% Target")
        print(f"Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
        print("Strong results - consider minor hyperparameter tuning")
    elif test_metrics['accuracy'] >= 0.95:
        print("VERY GOOD! Solid Performance")
        print(f"Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
        print("Recommendation: Try longer training or ensemble methods")
    else:
        print(f"Current Accuracy: {test_metrics['accuracy']*100:.2f}%")
        print("Recommendation: Review architecture or training strategy")
    print("="*160)
    
    # Save results
    results = {
        'test_accuracy': float(test_metrics['accuracy']),
        'test_precision': float(test_metrics['precision']),
        'test_recall': float(test_metrics['recall']),
        'test_f1': float(test_metrics['f1']),
        'test_auc': float(test_metrics['auc']),
        'confusion_matrix': cm.tolist(),
        'best_val_accuracy': float(best_val_acc),
        'best_val_f1': float(best_val_f1),
        'config': config,
        'history': history,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(os.path.join(save_dir, 'final_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {save_dir}/final_results.json")
    print(f"Model saved to: models/best_multistage_hyperfall.pth")
    print(f"\n{'='*160}\n")


if __name__ == '__main__':
    main()

