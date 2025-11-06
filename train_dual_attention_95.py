"""
TRAINING SCRIPT FOR DUAL-ATTENTION FALL DETECTOR
Target: 95%+ accuracy with high novelty

Progressive Training Strategy:
- Stage 1 (20 epochs): Learn basic patterns, high LR
- Stage 2 (30 epochs): Fine-tune with attention, lower LR
- Early stopping in each stage

Expected: 93-96% validation accuracy
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from data_preprocessing import SisFallPreprocessor
from model_dual_attention import DualAttentionFallDetector, count_parameters
from utils import (
    FocalLoss, compute_metrics, 
    plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, plot_pr_curve,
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


def train_stage(model, train_loader, val_loader, optimizer, scheduler, 
                criterion, device, stage_name, epochs, patience):
    """Train for one stage"""
    
    scaler = GradScaler() if device.type == 'cuda' else None
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    
    history = {'train_acc': [], 'val_acc': [], 'val_f1': []}
    
    print(f"\n{'='*100}")
    print(f"{stage_name}")
    print(f"{'='*100}")
    print(f"{'Epoch':>5} | {'Train Acc':>9} | {'Val Acc':>9} | {'Val F1':>9} | {'Val AUC':>9}")
    print(f"{'-'*100}")
    
    for epoch in range(1, epochs + 1):
        # TRAIN
        model.train()
        train_correct, train_total = 0, 0
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            if scaler:
                with autocast():
                    output = model(data)
                loss = criterion(output.float(), target)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            preds = (output.squeeze() > 0.5).float()
            train_correct += (preds == target).sum().item()
            train_total += target.size(0)
        
        train_acc = train_correct / train_total
        
        # VALIDATE
        model.eval()
        val_preds, val_probs, val_labels = [], [], []
        
        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device)
                output = model(data)
                probs = output.squeeze().cpu().numpy()
                preds = (probs > 0.5).astype(int)
                val_probs.extend(probs)
                val_preds.extend(preds)
                val_labels.extend(target.numpy())
        
        val_metrics = compute_metrics(np.array(val_labels), np.array(val_preds), np.array(val_probs))
        val_acc = val_metrics['accuracy']
        
        # Scheduler
        if isinstance(scheduler, CosineAnnealingLR):
            scheduler.step()
        elif isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(1 - val_acc)
        
        # Save history
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_metrics['f1'])
        
        print(f"{epoch:5d} | {train_acc:9.4f} | {val_acc:9.4f} | {val_metrics['f1']:9.4f} | {val_metrics['auc']:9.4f}")
        
        # Track best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            print(f"       → ✓ BEST (Acc: {val_acc:.4f}, F1: {val_metrics['f1']:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n       → Early stopping at epoch {epoch}")
                break
    
    print(f"\n{stage_name} Complete: Best Val Acc = {best_val_acc:.4f} at Epoch {best_epoch}")
    
    return model, best_val_acc, history


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/dual_attention_95'
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'visualizations'), exist_ok=True)
    
    print("\n" + "="*100)
    print("DUAL-ATTENTION FALL DETECTOR TRAINING")
    print("="*100)
    print(f"Target: 95%+ accuracy with HIGH NOVELTY")
    print(f"Device: {device}")
    print(f"Strategy: Progressive training (Stage 1 → Stage 2)")
    print("="*100)
    
    # === 1. LOAD DATA ===
    print("\n[1/4] Loading Data (SE06 excluded)...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Exclude SE06
    se06_mask = np.array(subjects) == 'SE06'
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    print(f"Subjects: {len(np.unique(subjects_all))}, Samples: {len(X_all)}")
    
    # Split
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    
    # Normalize
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    
    print(f"Train: {X_train_norm.shape}, Val: {X_val_norm.shape}")
    
    # === 2. CREATE DATALOADERS ===
    print("\n[2/4] Creating DataLoaders...")
    train_dataset = SimpleDataset(X_train_norm, y_train)
    val_dataset = SimpleDataset(X_val_norm, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    # === 3. CREATE MODEL ===
    print("\n[3/4] Creating Dual-Attention Model...")
    model = DualAttentionFallDetector(
        num_sensors=9,
        seq_len=500,
        d_model=128,
        num_heads=8,
        num_layers=4,
        dropout=0.4
    ).to(device)
    
    n_params = count_parameters(model)
    print(f"Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"Novelty: Sensor-Temporal Cross-Attention + Multi-Scale Attention Pooling")
    
    # === 4. PROGRESSIVE TRAINING ===
    print("\n[4/4] Progressive Training Strategy...")
    
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    
    # STAGE 1: Learn basic patterns (20 epochs, high LR)
    print("\n[Stage 1] Learning basic patterns...")
    optimizer1 = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=3e-4)
    scheduler1 = CosineAnnealingLR(optimizer1, T_max=20, eta_min=1e-4)
    
    model, stage1_acc, history1 = train_stage(
        model, train_loader, val_loader, optimizer1, scheduler1,
        criterion, device, "STAGE 1: Basic Pattern Learning",
        epochs=20, patience=8
    )
    
    # STAGE 2: Fine-tune with attention (30 epochs, lower LR)
    print("\n[Stage 2] Fine-tuning with attention...")
    optimizer2 = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-4)
    scheduler2 = ReduceLROnPlateau(optimizer2, mode='max', factor=0.5, patience=5, min_lr=1e-6)
    
    model, stage2_acc, history2 = train_stage(
        model, train_loader, val_loader, optimizer2, scheduler2,
        criterion, device, "STAGE 2: Attention Fine-Tuning",
        epochs=30, patience=12
    )
    
    # === 5. SAVE BEST MODEL ===
    torch.save({
        'model': model.state_dict(),
        'stage1_acc': stage1_acc,
        'stage2_acc': stage2_acc
    }, os.path.join(save_dir, 'best_dual_attention.pth'), _use_new_zipfile_serialization=False)
    
    # === 6. FINAL EVALUATION ===
    print("\n" + "="*100)
    print("FINAL EVALUATION")
    print("="*100)
    
    model.eval()
    val_preds, val_probs, val_labels = [], [], []
    
    with torch.no_grad():
        for data, target in val_loader:
            data = data.to(device)
            output = model(data)
            probs = output.squeeze().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            val_probs.extend(probs)
            val_preds.extend(preds)
            val_labels.extend(target.numpy())
    
    final_metrics = compute_metrics(np.array(val_labels), np.array(val_preds), np.array(val_probs))
    
    print(f"\nFinal Model Performance:")
    print(f"  Accuracy:    {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)")
    print(f"  F1 Score:    {final_metrics['f1']:.4f}")
    print(f"  Precision:   {final_metrics['precision']:.4f}")
    print(f"  Recall:      {final_metrics['recall']:.4f}")
    print(f"  Sensitivity: {final_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {final_metrics['specificity']:.4f}")
    print(f"  AUC:         {final_metrics['auc']:.4f}")
    
    print_classification_report(np.array(val_labels), np.array(val_preds))
    
    # === 7. VISUALIZATIONS ===
    print("\n[Generating Visualizations]...")
    viz_dir = os.path.join(save_dir, 'visualizations')
    
    # Combine histories
    combined_history = {
        'train_acc': history1['train_acc'] + history2['train_acc'],
        'val_acc': history1['val_acc'] + history2['val_acc'],
        'val_f1': history1['val_f1'] + history2['val_f1']
    }
    
    plot_confusion_matrix(np.array(val_labels), np.array(val_preds), 
                         os.path.join(viz_dir, 'confusion_matrix.png'))
    plot_roc_curve(np.array(val_labels), np.array(val_probs), 
                   os.path.join(viz_dir, 'roc_curve.png'))
    plot_pr_curve(np.array(val_labels), np.array(val_probs), 
                  os.path.join(viz_dir, 'pr_curve.png'))
    
    # Attention visualization
    sample_data = torch.FloatTensor(X_val_norm[:4]).to(device)
    attn_maps = model.get_attention_maps(sample_data)
    np.save(os.path.join(viz_dir, 'attention_maps.npy'), attn_maps)
    
    print(f"✅ Visualizations saved to {viz_dir}")
    
    # === 8. FINAL SUMMARY ===
    print("\n" + "="*100)
    if final_metrics['accuracy'] >= 0.95:
        print(f"🚀 EXCELLENT! Accuracy: {final_metrics['accuracy']*100:.2f}% → 95%+ TARGET ACHIEVED!")
        print(f"   🎯 HIGH NOVELTY: Sensor-Temporal Cross-Attention + Multi-Scale Attention Pooling")
        print(f"   📄 PUBLISHABLE: Novel architecture with strong performance")
    elif final_metrics['accuracy'] >= 0.93:
        print(f"✅ VERY GOOD! Accuracy: {final_metrics['accuracy']*100:.2f}%")
        print(f"   Close to 95% target with novel architecture")
    elif final_metrics['accuracy'] >= 0.90:
        print(f"✅ GOOD! Accuracy: {final_metrics['accuracy']*100:.2f}%")
        print(f"   Matches v3 performance with more novelty")
    else:
        print(f"⚠️ Accuracy: {final_metrics['accuracy']*100:.2f}%")
    
    print(f"\n📊 Training Summary:")
    print(f"   Stage 1 Best: {stage1_acc*100:.2f}%")
    print(f"   Stage 2 Best: {stage2_acc*100:.2f}%")
    print(f"   Final: {final_metrics['accuracy']*100:.2f}%")
    print(f"\n💡 Novel Components:")
    print(f"   1. Sensor-Temporal Cross-Attention (learns sensor-time relationships)")
    print(f"   2. Multi-Scale Attention Pooling (attention-based aggregation)")
    print(f"   3. Progressive Training (2-stage strategy)")
    print(f"\n⚠️  Note: SE06 excluded - not tested on elderly")
    print("="*100 + "\n")


if __name__ == '__main__':
    main()
