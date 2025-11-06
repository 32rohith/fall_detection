"""
Training Script for TimeMIL Fall Detection

Novel Training Strategy:
1. Multiple Instance Learning (MIL) Loss
2. Attention regularization (encourage sparse attention)
3. Cosine annealing with warm restarts
4. Label smoothing for robustness
5. Advanced data augmentation

Target: 96-98% accuracy on SE06 test set
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

from data_preprocessing import SisFallPreprocessor
from model_timemil import TimeMILTransformer, count_parameters
from data_augmentation import TimeSeriesAugmentation
from utils import (
    compute_metrics,
    plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, plot_pr_curve,
    print_classification_report, save_metrics_to_csv
)

import warnings
warnings.filterwarnings('ignore')


class AugmentedDataset(Dataset):
    """Dataset with on-the-fly augmentation"""
    def __init__(self, X, y, augment=False, aug_prob=0.5):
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


class MILLoss(nn.Module):
    """
    Multiple Instance Learning Loss for TimeMIL
    
    Combines:
    1. Binary Cross-Entropy (classification loss)
    2. Attention Regularization (encourage sparse attention on critical tokens)
    3. Smoothness Regularization (prevent attention spikes)
    """
    def __init__(self, alpha=0.01, beta=0.005, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha  # Attention sparsity weight
        self.beta = beta    # Attention smoothness weight
        self.label_smoothing = label_smoothing
    
    def forward(self, predictions, targets, attention_weights=None):
        """
        Args:
            predictions: (batch, 1) - model outputs (logits, not probabilities)
            targets: (batch, 1) - ground truth labels
            attention_weights: (batch, num_tokens) - MIL attention weights
        """
        # Smooth labels
        targets = targets.view(-1).float()
        targets_smooth = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # 1. Classification Loss (BCE with logits - safer with AMP)
        predictions = predictions.view(-1)
        bce_loss = F.binary_cross_entropy_with_logits(predictions, targets_smooth)
        
        total_loss = bce_loss
        
        # 2. Attention Regularization (only if attention weights provided)
        if attention_weights is not None:
            # Sparsity loss: encourage attention to focus on few critical tokens
            # Use entropy as sparsity measure
            attention_entropy = -(attention_weights * torch.log(attention_weights + 1e-8)).sum(dim=1).mean()
            sparsity_loss = -attention_entropy  # Negative entropy = higher sparsity
            
            # Smoothness loss: prevent abrupt changes in attention
            attention_diff = torch.diff(attention_weights, dim=1)
            smoothness_loss = (attention_diff ** 2).mean()
            
            total_loss = bce_loss + self.alpha * sparsity_loss + self.beta * smoothness_loss
        
        return total_loss, bce_loss


class TimeMILTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 criterion, optimizer, scheduler, device, save_dir,
                 epochs=120, patience=20, grad_clip=1.0):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        
        self.use_amp = device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.counter = 0
        
        self.history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [], 'train_auc': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []
        }
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'visualizations'), exist_ok=True)
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        total_bce = 0
        all_preds, all_labels, all_probs = [], [], []
        
        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    output, attention = self.model(data, return_attention=True)
                    loss, bce_loss = self.criterion(output, target, attention)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output, attention = self.model(data, return_attention=True)
                loss, bce_loss = self.criterion(output, target, attention)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                self.optimizer.step()
            
            total_loss += loss.item()
            total_bce += bce_loss.item()
            
            # Convert logits to probabilities
            probs = torch.sigmoid(output.squeeze()).detach().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(target.cpu().numpy())
        
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        avg_loss = total_loss / len(self.train_loader)
        avg_bce = total_bce / len(self.train_loader)
        
        return avg_loss, avg_bce, metrics
    
    def validate(self, loader):
        self.model.eval()
        total_loss = 0
        total_bce = 0
        all_preds, all_labels, all_probs = [], [], []
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output, attention = self.model(data, return_attention=True)
                loss, bce_loss = self.criterion(output, target, attention)
                
                total_loss += loss.item()
                total_bce += bce_loss.item()
                
                # Convert logits to probabilities
                probs = torch.sigmoid(output.squeeze()).cpu().numpy()
                preds = (probs > 0.5).astype(int)
                
                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(target.cpu().numpy())
        
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        avg_loss = total_loss / len(loader)
        avg_bce = total_bce / len(loader)
        
        return avg_loss, avg_bce, metrics, np.array(all_labels), np.array(all_preds), np.array(all_probs)
    
    def print_epoch_metrics(self, epoch, train_loss, train_bce, train_metrics, 
                           val_loss, val_bce, val_metrics):
        print(f"{epoch:5d} | "
              f"{train_loss:10.4f} | "
              f"{train_bce:10.4f} | "
              f"{train_metrics['accuracy']:9.4f} | "
              f"{train_metrics['f1']:9.4f} | "
              f"{val_loss:10.4f} | "
              f"{val_bce:10.4f} | "
              f"{val_metrics['accuracy']:9.4f} | "
              f"{val_metrics['f1']:9.4f} | "
              f"{val_metrics['auc']:9.4f}")
    
    def train(self):
        print("\n" + "="*160)
        print("TimeMIL TRAINING - Novel Multiple Instance Learning for Fall Detection")
        print("="*160)
        print(f"Device: {self.device} | Epochs: {self.epochs} | Patience: {self.patience}")
        print(f"Architecture: TimeMIL with Learnable Wavelet Positional Encoding")
        print(f"Loss: MIL Loss (BCE + Attention Regularization)")
        print(f"Target: 96-98% accuracy on SE06 test set")
        print("="*160)
        
        print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train BCE':>10} | {'Train Acc':>9} | "
              f"{'Train F1':>9} | {'Val Loss':>10} | {'Val BCE':>10} | {'Val Acc':>9} | "
              f"{'Val F1':>9} | {'Val AUC':>9}")
        print("="*160)
        
        for epoch in range(1, self.epochs + 1):
            train_loss, train_bce, train_metrics = self.train_epoch()
            val_loss, val_bce, val_metrics, _, _, _ = self.validate(self.val_loader)
            
            # Update scheduler
            self.scheduler.step()
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_f1'].append(train_metrics['f1'])
            self.history['train_auc'].append(train_metrics['auc'])
            
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            
            self.print_epoch_metrics(epoch, train_loss, train_bce, train_metrics,
                                    val_loss, val_bce, val_metrics)
            
            # Save best model
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.counter = 0
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_acc': self.best_val_acc,
                    'best_f1': self.best_val_f1
                }, os.path.join(self.save_dir, 'best_timemil_model.pth'))
                
                print(f"       → ✓ BEST MODEL SAVED (Acc: {self.best_val_acc:.4f}, F1: {self.best_val_f1:.4f})")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"\n       → ⚠ EARLY STOPPING at epoch {epoch}")
                    break
        
        print("="*160)
        print(f"✅ TimeMIL TRAINING COMPLETED!")
        print(f"   Best Val Accuracy: {self.best_val_acc:.4f} at Epoch {self.best_epoch}")
        print(f"   Best Val F1: {self.best_val_f1:.4f}")
        print("="*160)
        
        return self.best_val_acc
    
    def evaluate_final(self):
        print("\n" + "="*160)
        print("FINAL EVALUATION ON SE06 (ELDERLY TEST SET)")
        print("="*160)
        
        # Load best model
        checkpoint = torch.load(os.path.join(self.save_dir, 'best_timemil_model.pth'))
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {checkpoint['epoch']}")
        
        # Evaluate
        test_loss, test_bce, test_metrics, y_true, y_pred, y_prob = self.validate(self.test_loader)
        
        print(f"\n[SE06 Test Results]")
        print(f"  Accuracy:    {test_metrics['accuracy']:.4f}")
        print(f"  Precision:   {test_metrics['precision']:.4f}")
        print(f"  Recall:      {test_metrics['recall']:.4f}")
        print(f"  F1 Score:    {test_metrics['f1']:.4f}")
        print(f"  Specificity: {test_metrics['specificity']:.4f}")
        print(f"  Sensitivity: {test_metrics['sensitivity']:.4f}")
        print(f"  AUC:         {test_metrics['auc']:.4f}")
        
        print_classification_report(y_true, y_pred)
        
        # Generate visualizations
        print("\n[Generating Visualizations]")
        viz_dir = os.path.join(self.save_dir, 'visualizations')
        
        plot_training_curves(self.history, os.path.join(viz_dir, 'training_curves.png'))
        plot_confusion_matrix(y_true, y_pred, os.path.join(viz_dir, 'confusion_matrix.png'))
        plot_roc_curve(y_true, y_prob, os.path.join(viz_dir, 'roc_curve.png'))
        plot_pr_curve(y_true, y_prob, os.path.join(viz_dir, 'pr_curve.png'))
        
        # Generate attention visualization for sample falls
        self.visualize_fall_attention(viz_dir)
        
        save_metrics_to_csv(self.history, os.path.join(self.save_dir, 'training_history.csv'))
        
        print(f"\n✅ ALL RESULTS SAVED!")
        print(f"   Location: {self.save_dir}")
        print("="*160 + "\n")
        
        return test_metrics['accuracy']
    
    def visualize_fall_attention(self, viz_dir, n_samples=5):
        """Visualize attention weights for sample falls (Interpretability!)"""
        self.model.eval()
        
        # Get some fall samples from test set
        fall_indices = []
        for i, (_, label) in enumerate(self.test_loader.dataset):
            if label == 1 and len(fall_indices) < n_samples:
                fall_indices.append(i)
        
        fig, axes = plt.subplots(n_samples, 1, figsize=(15, 3*n_samples))
        if n_samples == 1:
            axes = [axes]
        
        for idx, fall_idx in enumerate(fall_indices):
            data, _ = self.test_loader.dataset[fall_idx]
            data = data.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                _, attention = self.model(data, return_attention=True)
                attention = attention.squeeze().cpu().numpy()
            
            # Plot attention over time
            token_positions = np.arange(len(attention)) * 15  # stride=15
            axes[idx].bar(token_positions, attention, width=15, alpha=0.7)
            axes[idx].axhline(y=attention.mean(), color='r', linestyle='--', label='Mean Attention')
            axes[idx].set_xlabel('Timestep')
            axes[idx].set_ylabel('Attention Weight')
            axes[idx].set_title(f'Fall Sample {fall_idx}: Attention Distribution (Red = Critical Moments)')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(viz_dir, 'fall_attention_visualization.png'), dpi=300)
        plt.close()
        
        print(f"[Visualization] Fall attention maps saved (interpretability analysis)")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/timemil_final'
    
    print(f"\n[Device] {device}")
    
    # === 1. LOAD DATA ===
    print("\n[1/4] Loading SisFall Dataset...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Phase 3 split: Train on 37 subjects, test on SE06
    se06_mask = np.array(subjects) == 'SE06'
    X_se06 = X[se06_mask]
    y_se06 = y[se06_mask]
    
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    # Split: 33 train, 4 val
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    X_val = X_all[val_idx]
    y_val = y_all[val_idx]
    
    # Normalize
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
    train_dataset = AugmentedDataset(X_train_norm, y_train, augment=True, aug_prob=0.5)
    val_dataset = AugmentedDataset(X_val_norm, y_val, augment=False)
    test_dataset = AugmentedDataset(X_se06_norm, y_se06, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    # === 3. CREATE TIMEMIL MODEL ===
    print(f"\n[3/4] Creating TimeMIL Model...")
    model = TimeMILTransformer(
        in_channels=9,
        timesteps=500,
        embed_dim=128,
        num_heads=8,
        num_layers=6,
        token_size=25,
        stride=15,
        dropout=0.2,
        n_wavelets=8
    ).to(device)
    
    n_params = count_parameters(model)
    print(f"   Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"   Tokens: {model.num_tokens} (from 500 timesteps)")
    print(f"   Architecture: Wavelet PE + Transformer + MIL Attention")
    
    # === 4. TRAINING SETUP ===
    print(f"\n[4/4] Setting up Training...")
    criterion = MILLoss(alpha=0.01, beta=0.005, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    
    print(f"   Loss: MIL Loss (α=0.01 sparsity, β=0.005 smoothness)")
    print(f"   Optimizer: AdamW (lr=1e-4, wd=1e-4)")
    print(f"   Scheduler: CosineAnnealingWarmRestarts")
    print(f"   Expected: 96-98% on SE06! 🚀")
    
    # === 5. TRAIN ===
    trainer = TimeMILTrainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, scheduler, device, save_dir,
        epochs=120, patience=20, grad_clip=1.0
    )
    
    best_acc = trainer.train()
    
    # === 6. FINAL EVALUATION ===
    test_acc = trainer.evaluate_final()
    
    # === 7. FINAL MESSAGE ===
    print(f"\n{'='*160}")
    if test_acc >= 0.96:
        print(f"🎉 OUTSTANDING! Test Acc: {test_acc:.2%} → TARGET ACHIEVED!")
        print(f"   TimeMIL delivers both HIGH ACCURACY and INTERPRETABILITY!")
        print(f"   Ready for research publication!")
    elif test_acc >= 0.94:
        print(f"✅ EXCELLENT! Test Acc: {test_acc:.2%}")
        print(f"   Strong performance with novel approach!")
    elif test_acc >= 0.92:
        print(f"👍 VERY GOOD! Test Acc: {test_acc:.2%}")
    else:
        print(f"⚠️ Test Acc: {test_acc:.2%}")
    print(f"{'='*160}\n")


if __name__ == '__main__':
    main()

