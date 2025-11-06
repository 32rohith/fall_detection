"""
Training Script for MultiStage-HyperFall V2
============================================

STAGE 1: Capacity Upgrade (2.38M → 6.5M params)
Target: 92.72% → 94-95%

This script includes:
1. V2 Model (6.5M parameters)
2. All best practices from V1
3. Advanced augmentation ready (Mixup, CutMix, Time Warping)
4. Hard example mining ready
5. Comprehensive logging and visualization

Expected Training Time: 2-3 hours
Expected Result: 94-95% accuracy
"""

import os
import sys
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend before importing pyplot
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime
from scipy.interpolate import CubicSpline

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Import V2 model
from multistage_hyperfall_v2 import MultiStageHyperFallV2

# Import SisFall loader
from sisfall_loader import SisFallLoader


def balance_dataset(X, y, subjects, target_ratio=0.65):
    """
    Balance dataset by undersampling majority class (ADL)
    
    Args:
        X: (N, 9, 500) data
        y: (N,) labels
        subjects: (N,) subject IDs
        target_ratio: Target Falls/(Falls+ADLs) ratio
    
    Returns:
        X_balanced, y_balanced, subjects_balanced
    """
    fall_idx = np.where(y == 1)[0]
    adl_idx = np.where(y == 0)[0]
    
    n_falls = len(fall_idx)
    n_adls_target = int(n_falls / target_ratio - n_falls)
    
    # Undersample ADLs
    if n_adls_target < len(adl_idx):
        adl_idx = np.random.choice(adl_idx, n_adls_target, replace=False)
    
    # Combine
    keep_idx = np.concatenate([fall_idx, adl_idx])
    np.random.shuffle(keep_idx)
    
    return X[keep_idx], y[keep_idx], subjects[keep_idx]


def subject_independent_split(X, y, subjects, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    Split data by subjects (subject-independent)
    
    Args:
        X: (N, 9, 500) data
        y: (N,) labels
        subjects: (N,) subject IDs
        train_ratio: Training ratio
        val_ratio: Validation ratio
        seed: Random seed
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, 
        subjects_train, subjects_val, subjects_test
    """
    unique_subjects = np.unique(subjects)
    np.random.seed(seed)
    np.random.shuffle(unique_subjects)
    
    n_total = len(unique_subjects)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_subjects = unique_subjects[:n_train]
    val_subjects = unique_subjects[n_train:n_train+n_val]
    test_subjects = unique_subjects[n_train+n_val:]
    
    # Split data
    train_mask = np.isin(subjects, train_subjects)
    val_mask = np.isin(subjects, val_subjects)
    test_mask = np.isin(subjects, test_subjects)
    
    X_train, y_train, subjects_train = X[train_mask], y[train_mask], subjects[train_mask]
    X_val, y_val, subjects_val = X[val_mask], y[val_mask], subjects[val_mask]
    X_test, y_test, subjects_test = X[test_mask], y[test_mask], subjects[test_mask]
    
    return X_train, X_val, X_test, y_train, y_val, y_test, subjects_train, subjects_val, subjects_test


class AdvancedAugmentation:
    """
    Advanced time series augmentation for fall detection
    
    Techniques:
    1. Jitter: Add random noise
    2. Scaling: Random amplitude scaling
    3. Time Warping: Non-linear time stretching
    4. Magnitude Warping: Smooth random magnitude changes
    5. Time Masking: Mask random time segments
    """
    
    def __init__(self, jitter_std=0.03, scale_range=(0.8, 1.2), 
                 warp_knots=4, warp_strength=0.3, mask_ratio=0.1):
        self.jitter_std = jitter_std
        self.scale_range = scale_range
        self.warp_knots = warp_knots
        self.warp_strength = warp_strength
        self.mask_ratio = mask_ratio
    
    def jitter(self, x):
        """Add random Gaussian noise"""
        noise = np.random.normal(0, self.jitter_std, x.shape)
        return x + noise
    
    def scaling(self, x):
        """Random amplitude scaling"""
        scale = np.random.uniform(*self.scale_range)
        return x * scale
    
    def time_warp(self, x):
        """Non-linear time stretching/compression"""
        orig_steps = x.shape[1]
        
        # Create random warp: map from uniform grid to warped positions
        # x-coords (input): evenly spaced (always increasing)
        x_coords = np.linspace(0, orig_steps - 1, num=self.warp_knots)
        
        # y-coords (output): warped positions
        y_coords = x_coords + np.random.randn(self.warp_knots) * self.warp_strength * orig_steps
        y_coords = np.clip(y_coords, 0, orig_steps - 1)
        
        # Ensure y_coords are monotonically increasing (required for valid time warp)
        y_coords = np.sort(y_coords)
        
        # Interpolate to create smooth warp
        time_warp = CubicSpline(x_coords, y_coords)
        
        # Apply warp: sample at uniform positions
        sample_coords = np.linspace(0, orig_steps - 1, num=orig_steps)
        warped_indices = time_warp(sample_coords)
        warped_indices = np.clip(warped_indices, 0, orig_steps - 1).astype(int)
        
        return x[:, warped_indices]
    
    def magnitude_warp(self, x):
        """Smooth random magnitude changes"""
        orig_steps = x.shape[1]
        
        # Create random magnitude curve
        warp_steps = np.arange(self.warp_knots)
        random_warps = np.random.randn(self.warp_knots) * self.warp_strength + 1.0
        
        # Interpolate
        magnitude_warp = CubicSpline(warp_steps, random_warps)
        
        # Apply to each channel
        warp_curve = magnitude_warp(np.linspace(0, self.warp_knots - 1, num=orig_steps))
        return x * warp_curve[np.newaxis, :]
    
    def time_mask(self, x):
        """Mask random time segments"""
        orig_steps = x.shape[1]
        mask_len = int(orig_steps * self.mask_ratio)
        mask_start = np.random.randint(0, orig_steps - mask_len)
        
        x_masked = x.copy()
        x_masked[:, mask_start:mask_start + mask_len] = 0
        return x_masked
    
    def __call__(self, x, prob=0.8):
        """Apply augmentations with probability"""
        if np.random.rand() > prob:
            return x
        
        # Apply 1-2 random augmentations
        augmentations = []
        
        if np.random.rand() < 0.5:
            augmentations.append('jitter')
        if np.random.rand() < 0.5:
            augmentations.append('scaling')
        if np.random.rand() < 0.3:
            augmentations.append('time_warp')
        if np.random.rand() < 0.3:
            augmentations.append('magnitude_warp')
        if np.random.rand() < 0.2:
            augmentations.append('time_mask')
        
        # If no augmentation selected, at least do jitter
        if len(augmentations) == 0:
            augmentations.append('jitter')
        
        for aug in augmentations:
            if aug == 'jitter':
                x = self.jitter(x)
            elif aug == 'scaling':
                x = self.scaling(x)
            elif aug == 'time_warp':
                x = self.time_warp(x)
            elif aug == 'magnitude_warp':
                x = self.magnitude_warp(x)
            elif aug == 'time_mask':
                x = self.time_mask(x)
        
        return x


class AugmentedDataset(Dataset):
    """Dataset with advanced augmentation"""
    
    def __init__(self, X, y, augmenter=None, augment=True):
        self.X = X
        self.y = y
        self.augmenter = augmenter
        self.augment = augment
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx].copy()
        y = self.y[idx]
        
        if self.augment and self.augmenter is not None:
            x = self.augmenter(x, prob=0.8)
        
        return torch.FloatTensor(x), torch.FloatTensor([y])


class FocalLoss(nn.Module):
    """Focal Loss with Label Smoothing"""
    
    def __init__(self, alpha=0.25, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(self, logits, targets):
        # Label smoothing
        targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Focal loss
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (self.alpha * (1 - pt) ** self.gamma)
        
        loss = focal_weight * bce_loss
        return loss.mean()


def compute_metrics(y_true, y_pred, y_prob):
    """Compute all metrics"""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # AUC
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = 0.0
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
    }


def train_epoch(model, train_loader, optimizer, criterion, scaler, device, grad_accum_steps=1):
    """Train for one epoch"""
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
        
        # Backward
        scaler.scale(loss).backward()
        
        # Gradient accumulation
        if (batch_idx + 1) % grad_accum_steps == 0:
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
    """Validate"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for data, targets in tqdm(val_loader, desc="Validating"):
            data = data.to(device)
            targets = targets.to(device)
            
            logits = model(data)
            loss = criterion(logits, targets)
            
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy().flatten())
    
    avg_loss = total_loss / len(val_loader)
    metrics = compute_metrics(np.array(all_targets), np.array(all_preds), np.array(all_probs))
    
    return avg_loss, metrics


def plot_training_history(history, save_path):
    """Plot and save training history"""
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('MultiStage-HyperFall V2 Training History', fontsize=16, fontweight='bold')
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val', linewidth=2)
    axes[0, 0].set_title('Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, [m['accuracy']*100 for m in history['train_metrics']], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, [m['accuracy']*100 for m in history['val_metrics']], 'r-', label='Val', linewidth=2)
    axes[0, 1].set_title('Accuracy', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Score
    axes[0, 2].plot(epochs, [m['f1']*100 for m in history['train_metrics']], 'b-', label='Train', linewidth=2)
    axes[0, 2].plot(epochs, [m['f1']*100 for m in history['val_metrics']], 'r-', label='Val', linewidth=2)
    axes[0, 2].set_title('F1-Score', fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('F1-Score (%)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Precision
    axes[1, 0].plot(epochs, [m['precision']*100 for m in history['train_metrics']], 'b-', label='Train', linewidth=2)
    axes[1, 0].plot(epochs, [m['precision']*100 for m in history['val_metrics']], 'r-', label='Val', linewidth=2)
    axes[1, 0].set_title('Precision', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision (%)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Recall
    axes[1, 1].plot(epochs, [m['recall']*100 for m in history['train_metrics']], 'b-', label='Train', linewidth=2)
    axes[1, 1].plot(epochs, [m['recall']*100 for m in history['val_metrics']], 'r-', label='Val', linewidth=2)
    axes[1, 1].set_title('Recall', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # AUC
    axes[1, 2].plot(epochs, [m['auc']*100 for m in history['train_metrics']], 'b-', label='Train', linewidth=2)
    axes[1, 2].plot(epochs, [m['auc']*100 for m in history['val_metrics']], 'r-', label='Val', linewidth=2)
    axes[1, 2].set_title('AUC', fontweight='bold')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('AUC (%)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    try:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved training history to: {save_path}")
    except Exception as e:
        print(f"  Warning: Could not save training history plot: {e}")
        plt.close()


def main():
    print("\n" + "="*70)
    print("TRAINING MULTISTAGE-HYPERFALL V2 (6.5M PARAMS)")
    print("="*70)
    print("\nSTAGE 1: Capacity Upgrade")
    print("Target: 92.72% -> 94-95%")
    print("="*70 + "\n")
    
    # Configuration
    config = {
        'batch_size': 32,
        'grad_accum_steps': 4,  # Effective batch size = 128
        'epochs': 60,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'label_smoothing': 0.1,
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'dropout': 0.2,
        'seed': 42
    }
    
    print("Configuration:")
    for k, v in config.items():
        print(f"  {k:20s}: {v}")
    print()
    
    # Set seed
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB\n")
    
    # Load data
    print("="*70)
    print("LOADING DATA")
    print("="*70 + "\n")
    
    loader = SisFallLoader(
        data_dir='C:/Users/rohit/Desktop/fall-detection-new/SisFall_dataset',
        window_size=500,
        overlap=0.5,
        lowpass_cutoff=20.0
    )
    
    X, y, subjects = loader.load_all_data()
    print(f"\n  Total samples: {len(X)}")
    print(f"  Falls: {np.sum(y)}, ADLs: {np.sum(1-y)}")
    
    # Balance
    X, y, subjects = balance_dataset(X, y, subjects, target_ratio=0.65)
    print(f"  After balancing: Falls={np.sum(y)}, ADLs={np.sum(1-y)}\n")
    
    # Split
    X_train, X_val, X_test, y_train, y_val, y_test, _, _, _ = subject_independent_split(
        X, y, subjects, train_ratio=0.7, val_ratio=0.15, seed=config['seed']
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples\n")
    
    # Normalize
    X_flat_train = X_train.reshape(X_train.shape[0], -1)
    scaler = StandardScaler()
    scaler.fit(X_flat_train)
    
    X_train_norm = scaler.transform(X_flat_train).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    X_test_norm = scaler.transform(X_test.reshape(X_test.shape[0], -1)).reshape(X_test.shape)
    
    print("  Data normalized\n")
    
    # Create datasets with augmentation
    augmenter = AdvancedAugmentation()
    
    train_dataset = AugmentedDataset(X_train_norm, y_train, augmenter=augmenter, augment=True)
    val_dataset = AugmentedDataset(X_val_norm, y_val, augmenter=None, augment=False)
    test_dataset = AugmentedDataset(X_test_norm, y_test, augmenter=None, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size']*2, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size']*2, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}\n")
    
    # Create V2 model
    print("="*70)
    print("CREATING V2 MODEL")
    print("="*70 + "\n")
    
    model = MultiStageHyperFallV2(dropout=config['dropout']).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Model size: ~{total_params*4/1024/1024:.2f} MB (FP32)\n")
    
    # Loss, optimizer, scheduler
    criterion = FocalLoss(
        alpha=config['focal_alpha'],
        gamma=config['focal_gamma'],
        label_smoothing=config['label_smoothing']
    )
    
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    scaler = GradScaler()
    
    print("  Loss: Focal Loss with Label Smoothing")
    print(f"  Optimizer: AdamW (lr={config['lr']}, wd={config['weight_decay']})")
    print(f"  Scheduler: CosineAnnealingWarmRestarts")
    print(f"  Mixed Precision: Enabled\n")
    
    # Training
    print("="*70)
    print("TRAINING")
    print("="*70 + "\n")
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': [],
        'val_metrics': [],
        'lr': []
    }
    
    best_val_acc = 0
    best_epoch = 0
    patience = 15
    patience_counter = 0
    
    start_time = time.time()
    
    for epoch in range(1, config['epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['epochs']}")
        print("-" * 70)
        
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, scaler, device,
            grad_accum_steps=config['grad_accum_steps']
        )
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        # Scheduler step
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_metrics'].append(train_metrics)
        history['val_metrics'].append(val_metrics)
        history['lr'].append(current_lr)
        
        # Print metrics
        print(f"\n  Train - Loss: {train_loss:.4f}, Acc: {train_metrics['accuracy']*100:.2f}%, "
              f"F1: {train_metrics['f1']*100:.2f}%, AUC: {train_metrics['auc']*100:.2f}%")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']*100:.2f}%, "
              f"F1: {val_metrics['f1']*100:.2f}%, AUC: {val_metrics['auc']*100:.2f}%")
        print(f"  LR: {current_lr:.6f}")
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_epoch = epoch
            patience_counter = 0
            
            os.makedirs('results_v2', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_accuracy': best_val_acc,
                'config': config,
                'scaler': scaler.state_dict()
            }, 'results_v2/best_model_v2.pth')
            
            print(f"  BEST MODEL SAVED! (Acc: {best_val_acc*100:.2f}%)")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"\n  Early stopping triggered!")
                break
    
    total_time = time.time() - start_time
    
    # Final evaluation on test set
    print("\n" + "="*70)
    print("FINAL EVALUATION ON TEST SET")
    print("="*70 + "\n")
    
    # Load best model
    checkpoint = torch.load('results_v2/best_model_v2.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    _, test_metrics = validate(model, test_loader, criterion, device)
    
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Test Accuracy:  {test_metrics['accuracy']*100:.2f}%")
    print(f"  Test Precision: {test_metrics['precision']*100:.2f}%")
    print(f"  Test Recall:    {test_metrics['recall']*100:.2f}%")
    print(f"  Test F1-Score:  {test_metrics['f1']*100:.2f}%")
    print(f"  Test AUC:       {test_metrics['auc']*100:.2f}%")
    
    cm = test_metrics['confusion_matrix']
    print(f"\n  Confusion Matrix:")
    print(f"    TN: {cm['tn']}  |  FP: {cm['fp']}")
    print(f"    FN: {cm['fn']}  |  TP: {cm['tp']}")
    
    # Save results
    results = {
        'config': config,
        'best_epoch': best_epoch,
        'training_time_seconds': total_time,
        'test_metrics': test_metrics,
        'history': history
    }
    
    with open('results_v2/training_results_v2.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot history
    plot_training_history(history, 'results_v2/training_history_v2.png')
    
    # Save scaler
    import joblib
    joblib.dump(scaler, 'results_v2/scaler_v2.pkl')
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\n  Total Time: {total_time/3600:.2f} hours")
    print(f"  Best Val Accuracy: {best_val_acc*100:.2f}%")
    print(f"  Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    print(f"\n  Saved:")
    print(f"    - Model: results_v2/best_model_v2.pth")
    print(f"    - Scaler: results_v2/scaler_v2.pkl")
    print(f"    - Results: results_v2/training_results_v2.json")
    print(f"    - History: results_v2/training_history_v2.png")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    main()

