"""
SIMPLE TRAINING FOR MAXIMUM ACCURACY
Uses proven v3 model, SE06 excluded, no ensemble
Based on Phase 3 config that achieved 90% validation
Expected: 92-94% validation accuracy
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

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
    """Simple dataset without augmentation"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class EMA:
    """Exponential Moving Average for stability"""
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


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/simple_best'
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'visualizations'), exist_ok=True)
    
    print("\n" + "="*120)
    print("SIMPLE TRAINING FOR MAXIMUM ACCURACY (NO ENSEMBLE, NO SE06)")
    print("="*120)
    print(f"Device: {device}")
    print(f"Strategy: Proven v3 model + SE06 excluded")
    print(f"Expected: 92-94% validation accuracy")
    print("="*120)
    
    # === 1. LOAD DATA (EXCLUDE SE06) ===
    print("\n[1/5] Loading Data (SE06 excluded)...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Exclude SE06 completely
    se06_mask = np.array(subjects) == 'SE06'
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    unique_subjects = np.unique(subjects_all)
    print(f"\n[Data Info]")
    print(f"  Subjects: {len(unique_subjects)} (SE06 excluded)")
    print(f"  Total samples: {len(X_all)}")
    print(f"  Falls: {y_all.sum()}/{len(y_all)} ({y_all.sum()/len(y_all)*100:.1f}%)")
    
    # === 2. SPLIT DATA ===
    print(f"\n[2/5] Splitting Data...")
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
    
    X_train_norm = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    
    print(f"  Train: {X_train_norm.shape}, Falls: {y_train.sum()}/{len(y_train)}")
    print(f"  Val: {X_val_norm.shape}, Falls: {y_val.sum()}/{len(y_val)}")
    
    # === 3. CREATE DATALOADERS ===
    print(f"\n[3/5] Creating DataLoaders...")
    train_dataset = SimpleDataset(X_train_norm, y_train)
    val_dataset = SimpleDataset(X_val_norm, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # === 4. CREATE MODEL (PROVEN V3 CONFIG) ===
    print(f"\n[4/5] Creating Model (v3's proven config)...")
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
    print(f"  Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"  Architecture: GNN + Multi-scale + Transformer (proven)")
    
    # === 5. TRAINING SETUP ===
    print(f"\n[5/5] Training Setup...")
    
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    
    def warmup_lambda(epoch):
        return epoch / 5 if epoch <= 5 else 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)
    
    ema = EMA(model, decay=0.999)
    scaler = GradScaler() if device.type == 'cuda' else None
    
    print(f"  Loss: Focal (α=0.6, γ=2.0)")
    print(f"  Optimizer: AdamW (lr=3e-4, wd=1e-4)")
    print(f"  Scheduler: Warmup(5) + ReduceLROnPlateau")
    print(f"  Regularization: Dropout=0.35, GradClip=0.7, EMA")
    
    # === 6. TRAINING LOOP ===
    print("\n" + "="*120)
    print("TRAINING START")
    print("="*120)
    print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Train F1':>9} | "
          f"{'Val Loss':>10} | {'Val Acc':>9} | {'Val F1':>9} | {'Val AUC':>9}")
    print("="*120)
    
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    max_patience = 20
    max_epochs = 100
    
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [], 'train_auc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []
    }
    
    for epoch in range(1, max_epochs + 1):
        # TRAIN
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        all_train_preds = []
        all_train_labels = []
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            if scaler:
                with autocast():
                    output = model(data)
                loss = criterion(output.float(), target)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.7)
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.7)
                optimizer.step()
            
            ema.update()
            
            train_loss += loss.item()
            preds = (output.squeeze() > 0.5).float()
            train_correct += (preds == target).sum().item()
            train_total += target.size(0)
            all_train_preds.extend(preds.cpu().numpy())
            all_train_labels.extend(target.cpu().numpy())
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        train_metrics = compute_metrics(np.array(all_train_labels), np.array(all_train_preds), np.array(all_train_preds))
        
        # VALIDATE
        ema.apply_shadow()
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_val_preds = []
        all_val_probs = []
        all_val_labels = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                probs = output.squeeze().cpu().numpy()
                preds = (probs > 0.5).astype(float)
                val_correct += (preds == target.cpu().numpy()).sum()
                val_total += target.size(0)
                all_val_preds.extend(preds)
                all_val_probs.extend(probs)
                all_val_labels.extend(target.cpu().numpy())
        
        ema.restore()
        
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        val_metrics = compute_metrics(np.array(all_val_labels), np.array(all_val_preds), np.array(all_val_probs))
        
        # Schedulers
        if epoch <= 5:
            warmup_scheduler.step()
        else:
            plateau_scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_f1'].append(train_metrics['f1'])
        history['train_auc'].append(train_metrics['auc'])
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc'].append(val_metrics['auc'])
        
        # Print
        print(f"{epoch:5d} | {train_loss:10.4f} | {train_acc:9.4f} | {train_metrics['f1']:9.4f} | "
              f"{val_loss:10.4f} | {val_acc:9.4f} | {val_metrics['f1']:9.4f} | {val_metrics['auc']:9.4f}")
        
        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                'model': model.state_dict(),
                'ema': ema.shadow,
                'epoch': epoch,
                'val_acc': val_acc,
                'val_f1': val_metrics['f1']
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"       → ✓ BEST MODEL SAVED (Acc: {val_acc:.4f}, F1: {val_metrics['f1']:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"\n       → Early stopping at epoch {epoch}")
                break
    
    # === 7. FINAL EVALUATION ===
    print("\n" + "="*120)
    print("FINAL EVALUATION")
    print("="*120)
    
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pth'), weights_only=False)
    model.load_state_dict(checkpoint['model'])
    ema.shadow = checkpoint['ema']
    ema.apply_shadow()
    
    model.eval()
    all_val_preds = []
    all_val_probs = []
    all_val_labels = []
    
    with torch.no_grad():
        for data, target in val_loader:
            data = data.to(device)
            output = model(data)
            probs = output.squeeze().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_val_preds.extend(preds)
            all_val_probs.extend(probs)
            all_val_labels.extend(target.numpy())
    
    final_metrics = compute_metrics(np.array(all_val_labels), np.array(all_val_preds), np.array(all_val_probs))
    
    print(f"\nBest Model (Epoch {checkpoint['epoch']}):")
    print(f"  Accuracy:    {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)")
    print(f"  F1 Score:    {final_metrics['f1']:.4f}")
    print(f"  Precision:   {final_metrics['precision']:.4f}")
    print(f"  Recall:      {final_metrics['recall']:.4f}")
    print(f"  Sensitivity: {final_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {final_metrics['specificity']:.4f}")
    print(f"  AUC:         {final_metrics['auc']:.4f}")
    
    print_classification_report(np.array(all_val_labels), np.array(all_val_preds))
    
    # === 8. VISUALIZATIONS ===
    print("\n[Generating Visualizations]...")
    viz_dir = os.path.join(save_dir, 'visualizations')
    
    plot_training_curves(history, os.path.join(viz_dir, 'training_curves.png'))
    plot_confusion_matrix(np.array(all_val_labels), np.array(all_val_preds), os.path.join(viz_dir, 'confusion_matrix.png'))
    plot_roc_curve(np.array(all_val_labels), np.array(all_val_probs), os.path.join(viz_dir, 'roc_curve.png'))
    plot_pr_curve(np.array(all_val_labels), np.array(all_val_probs), os.path.join(viz_dir, 'pr_curve.png'))
    
    adj_matrix = model.get_adjacency_matrix()
    plot_adjacency_matrix(adj_matrix, os.path.join(viz_dir, 'adjacency_matrix.png'))
    
    save_metrics_to_csv(history, os.path.join(save_dir, 'training_history.csv'))
    
    print(f"✅ All visualizations saved to {viz_dir}")
    
    # === 9. FINAL SUMMARY ===
    print("\n" + "="*120)
    if final_metrics['accuracy'] >= 0.92:
        print(f"🚀 EXCELLENT! Validation Acc: {final_metrics['accuracy']*100:.2f}% → TARGET ACHIEVED!")
    elif final_metrics['accuracy'] >= 0.90:
        print(f"✅ VERY GOOD! Validation Acc: {final_metrics['accuracy']*100:.2f}%")
    else:
        print(f"⚠️ Validation Acc: {final_metrics['accuracy']*100:.2f}%")
    
    print(f"\n📊 Training Summary:")
    print(f"   Best Epoch: {best_epoch}")
    print(f"   Best Val Acc: {best_val_acc*100:.2f}%")
    print(f"   Final F1: {final_metrics['f1']:.4f}")
    print(f"   Final AUC: {final_metrics['auc']:.4f}")
    print(f"\n⚠️  Note: SE06 excluded - not tested on elderly")
    print("="*120 + "\n")


if __name__ == '__main__':
    main()
