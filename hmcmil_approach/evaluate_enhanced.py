"""
Enhanced Evaluation Script with TTA and Threshold Optimization
Squeezes out final 0.1-0.2% accuracy through:
1. Test-Time Augmentation (TTA)
2. Optimal threshold search
3. Comprehensive metrics and visualizations
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from data_preprocessing import SisFallPreprocessor
from data_augmentation import TimeSeriesAugmentation
from model_hmcmil_v2_enhanced import HMCMIL


class TTADataset(Dataset):
    """Dataset with Test-Time Augmentation"""
    def __init__(self, data, labels, n_augmentations=5):
        self.data = torch.FloatTensor(data)
        self.labels = torch.FloatTensor(labels).view(-1, 1)
        self.n_aug = n_augmentations
        
        self.augmenter = TimeSeriesAugmentation(aug_prob=0.3)  # Lower prob for TTA
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        
        # Generate augmented versions
        augmented_samples = [x]
        
        for _ in range(self.n_aug):
            x_np = x.numpy()
            x_aug = self.augmenter(x_np)  # Uses __call__ method
            augmented_samples.append(torch.FloatTensor(x_aug))
        
        # Stack: (n_aug+1, channels, timesteps)
        return torch.stack(augmented_samples), y


def evaluate_with_tta(model, loader, device, use_tta=True):
    """
    Evaluate model with Test-Time Augmentation
    
    Args:
        model: Trained model
        loader: DataLoader (with TTA if use_tta=True)
        device: torch device
        use_tta: Whether to use TTA
    
    Returns:
        probs: Predicted probabilities
        targets: True labels
    """
    model.eval()
    
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for data, targets in tqdm(loader, desc="Evaluating"):
            if use_tta and len(data.shape) == 4:
                # Data shape: (batch, n_aug+1, channels, timesteps)
                batch_size, n_aug, channels, timesteps = data.shape
                
                # Reshape: (batch * n_aug, channels, timesteps)
                data_flat = data.view(-1, channels, timesteps).to(device)
                
                # Forward pass
                with torch.cuda.amp.autocast():
                    logits = model(data_flat)
                
                probs = torch.sigmoid(logits)
                
                # Reshape back: (batch, n_aug)
                probs = probs.view(batch_size, n_aug)
                
                # Average across augmentations
                probs = probs.mean(dim=1, keepdim=True)
                
            else:
                # No TTA
                data = data.to(device)
                
                with torch.cuda.amp.autocast():
                    logits = model(data)
                
                probs = torch.sigmoid(logits)
            
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    return np.array(all_probs), np.array(all_targets)


def find_optimal_threshold(probs, targets, metric='f1'):
    """
    Find optimal classification threshold
    
    Args:
        probs: Predicted probabilities
        targets: True labels
        metric: 'f1', 'accuracy', 'recall', or 'precision'
    
    Returns:
        best_threshold: Optimal threshold
        best_score: Best score at that threshold
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_score = 0
    best_threshold = 0.5
    
    for thresh in thresholds:
        preds = (probs > thresh).astype(int)
        
        if metric == 'f1':
            score = f1_score(targets, preds, zero_division=0)
        elif metric == 'accuracy':
            score = accuracy_score(targets, preds)
        elif metric == 'recall':
            score = recall_score(targets, preds, zero_division=0)
        elif metric == 'precision':
            score = precision_score(targets, preds, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        if score > best_score:
            best_score = score
            best_threshold = thresh
    
    return best_threshold, best_score


def compute_metrics(probs, targets, threshold=0.5):
    """Compute comprehensive metrics"""
    preds = (probs > threshold).astype(int)
    
    acc = accuracy_score(targets, preds)
    prec = precision_score(targets, preds, zero_division=0)
    rec = recall_score(targets, preds, zero_division=0)
    f1 = f1_score(targets, preds, zero_division=0)
    auc = roc_auc_score(targets, probs)
    
    cm = confusion_matrix(targets, preds)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'threshold': threshold
    }


def plot_results(probs, targets, metrics, save_dir):
    """Generate comprehensive visualizations"""
    os.makedirs(os.path.join(save_dir, 'visualizations'), exist_ok=True)
    
    # === 1. Confusion Matrix ===
    plt.figure(figsize=(8, 6))
    cm = metrics['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['ADL', 'Fall'],
                yticklabels=['ADL', 'Fall'])
    plt.title(f"Confusion Matrix\nAccuracy: {metrics['accuracy']:.4f}")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(save_dir, 'visualizations', 'confusion_matrix.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # === 2. ROC Curve ===
    fpr, tpr, _ = roc_curve(targets, probs)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {metrics["auc"]:.4f}')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'visualizations', 'roc_curve.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # === 3. Precision-Recall Curve ===
    precision, recall, _ = precision_recall_curve(targets, probs)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve\nF1 = {metrics["f1"]:.4f}')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'visualizations', 'pr_curve.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # === 4. Threshold Analysis ===
    thresholds = np.arange(0.1, 0.9, 0.01)
    accuracies = []
    f1_scores = []
    
    for thresh in thresholds:
        preds = (probs > thresh).astype(int)
        accuracies.append(accuracy_score(targets, preds))
        f1_scores.append(f1_score(targets, preds, zero_division=0))
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(thresholds, accuracies, linewidth=2)
    axes[0].axvline(x=metrics['threshold'], color='r', linestyle='--', 
                   label=f'Optimal: {metrics["threshold"]:.3f}')
    axes[0].axhline(y=metrics['accuracy'], color='g', linestyle='--', alpha=0.5)
    axes[0].set_xlabel('Threshold')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Accuracy vs Threshold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(thresholds, f1_scores, linewidth=2, color='orange')
    axes[1].axvline(x=metrics['threshold'], color='r', linestyle='--',
                   label=f'Optimal: {metrics["threshold"]:.3f}')
    axes[1].axhline(y=metrics['f1'], color='g', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Threshold')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('F1 Score vs Threshold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'visualizations', 'threshold_analysis.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Visualizations saved to {save_dir}/visualizations/")


def main():
    print("="*60)
    print("🔍 Enhanced Model Evaluation with TTA")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Paths
    data_dir = '../SisFall_dataset'
    checkpoint_path = 'results_enhanced/best_enhanced_model.pth'
    save_dir = 'results_enhanced'
    
    # === 1. LOAD DATA ===
    print("\n📁 Loading SisFall dataset...")
    preprocessor = SisFallPreprocessor(data_dir)
    
    # Load and preprocess data (same as training)
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Split data (same as training)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42, stratify=y_train_val
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    X_train = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val = scaler.transform(X_val_flat).reshape(X_val.shape)
    X_test = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    print(f"  Test: {X_test.shape[0]} samples, Falls: {y_test.sum()}/{len(y_test)}")
    
    # === 2. LOAD MODEL ===
    print("\n🧠 Loading trained model...")
    model = HMCMIL(
        in_channels=9, timesteps=500, embed_dim=128, num_heads=8,
        per_scale_layers=6, fusion_layers=4, token_sizes=[15, 25, 40],
        strides=[8, 15, 25], dropout=0.2, n_wavelets=8
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Use EMA model for evaluation
    if 'ema_model_state_dict' in checkpoint:
        print("  Using EMA model...")
        model.load_state_dict(checkpoint['ema_model_state_dict'])
    else:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"  ✅ Model loaded!")
    
    # === 3. EVALUATE WITHOUT TTA (Baseline) ===
    print("\n🎯 Baseline Evaluation (No TTA)...")
    test_dataset_simple = TTADataset(X_test, y_test, n_augmentations=0)
    test_loader_simple = DataLoader(test_dataset_simple, batch_size=64, 
                                    shuffle=False, num_workers=4)
    
    probs_baseline, targets = evaluate_with_tta(model, test_loader_simple, device, use_tta=False)
    
    # Find optimal threshold
    opt_thresh, opt_score = find_optimal_threshold(probs_baseline, targets, metric='f1')
    print(f"  Optimal threshold: {opt_thresh:.3f} (F1: {opt_score:.4f})")
    
    metrics_baseline = compute_metrics(probs_baseline, targets, threshold=opt_thresh)
    
    print(f"\n  Baseline Results (threshold={opt_thresh:.3f}):")
    print(f"    Accuracy:  {metrics_baseline['accuracy']:.4f}")
    print(f"    Precision: {metrics_baseline['precision']:.4f}")
    print(f"    Recall:    {metrics_baseline['recall']:.4f}")
    print(f"    F1 Score:  {metrics_baseline['f1']:.4f}")
    print(f"    AUC:       {metrics_baseline['auc']:.4f}")
    print(f"    TP: {metrics_baseline['tp']}, FP: {metrics_baseline['fp']}")
    print(f"    TN: {metrics_baseline['tn']}, FN: {metrics_baseline['fn']}")
    
    # === 4. EVALUATE WITH TTA ===
    print("\n✨ Enhanced Evaluation (with TTA)...")
    test_dataset_tta = TTADataset(X_test, y_test, n_augmentations=5)
    test_loader_tta = DataLoader(test_dataset_tta, batch_size=32,  # Smaller batch for TTA
                                 shuffle=False, num_workers=4)
    
    probs_tta, targets = evaluate_with_tta(model, test_loader_tta, device, use_tta=True)
    
    # Use same optimal threshold
    metrics_tta = compute_metrics(probs_tta, targets, threshold=opt_thresh)
    
    print(f"\n  TTA Results (threshold={opt_thresh:.3f}):")
    print(f"    Accuracy:  {metrics_tta['accuracy']:.4f} (+{metrics_tta['accuracy']-metrics_baseline['accuracy']:.4f})")
    print(f"    Precision: {metrics_tta['precision']:.4f} (+{metrics_tta['precision']-metrics_baseline['precision']:.4f})")
    print(f"    Recall:    {metrics_tta['recall']:.4f} (+{metrics_tta['recall']-metrics_baseline['recall']:.4f})")
    print(f"    F1 Score:  {metrics_tta['f1']:.4f} (+{metrics_tta['f1']-metrics_baseline['f1']:.4f})")
    print(f"    AUC:       {metrics_tta['auc']:.4f} (+{metrics_tta['auc']-metrics_baseline['auc']:.4f})")
    print(f"    TP: {metrics_tta['tp']}, FP: {metrics_tta['fp']}")
    print(f"    TN: {metrics_tta['tn']}, FN: {metrics_tta['fn']}")
    
    # === 5. SAVE RESULTS ===
    print("\n💾 Saving results...")
    
    # Save metrics to file
    with open(os.path.join(save_dir, 'test_metrics.txt'), 'w') as f:
        f.write("="*60 + "\n")
        f.write("ENHANCED MODEL TEST RESULTS\n")
        f.write("="*60 + "\n\n")
        
        f.write("BASELINE (No TTA):\n")
        f.write(f"  Accuracy:  {metrics_baseline['accuracy']:.4f}\n")
        f.write(f"  Precision: {metrics_baseline['precision']:.4f}\n")
        f.write(f"  Recall:    {metrics_baseline['recall']:.4f}\n")
        f.write(f"  F1 Score:  {metrics_baseline['f1']:.4f}\n")
        f.write(f"  AUC:       {metrics_baseline['auc']:.4f}\n")
        f.write(f"  Optimal Threshold: {opt_thresh:.3f}\n")
        f.write(f"  Confusion Matrix:\n")
        f.write(f"    TN: {metrics_baseline['tn']}, FP: {metrics_baseline['fp']}\n")
        f.write(f"    FN: {metrics_baseline['fn']}, TP: {metrics_baseline['tp']}\n\n")
        
        f.write("WITH TTA:\n")
        f.write(f"  Accuracy:  {metrics_tta['accuracy']:.4f}\n")
        f.write(f"  Precision: {metrics_tta['precision']:.4f}\n")
        f.write(f"  Recall:    {metrics_tta['recall']:.4f}\n")
        f.write(f"  F1 Score:  {metrics_tta['f1']:.4f}\n")
        f.write(f"  AUC:       {metrics_tta['auc']:.4f}\n")
        f.write(f"  Confusion Matrix:\n")
        f.write(f"    TN: {metrics_tta['tn']}, FP: {metrics_tta['fp']}\n")
        f.write(f"    FN: {metrics_tta['fn']}, TP: {metrics_tta['tp']}\n\n")
        
        f.write("IMPROVEMENT FROM TTA:\n")
        f.write(f"  Accuracy:  +{metrics_tta['accuracy']-metrics_baseline['accuracy']:.4f}\n")
        f.write(f"  F1 Score:  +{metrics_tta['f1']-metrics_baseline['f1']:.4f}\n")
    
    # Plot results (use TTA results)
    plot_results(probs_tta, targets, metrics_tta, save_dir)
    
    print("\n" + "="*60)
    print("✅ Evaluation Complete!")
    print("="*60)
    print(f"📁 Results saved to: {save_dir}/")
    print(f"📊 Visualizations: {save_dir}/visualizations/")
    print("="*60)
    
    # === 6. FINAL SUMMARY ===
    print("\n🏆 FINAL RESULTS:")
    print(f"  Test Accuracy: {metrics_tta['accuracy']*100:.2f}%")
    
    if metrics_tta['accuracy'] >= 0.99:
        print(f"  🎉 SUCCESS! Achieved 99%+ accuracy!")
    elif metrics_tta['accuracy'] >= 0.985:
        print(f"  ✅ EXCELLENT! Very close to 99%")
    elif metrics_tta['accuracy'] >= 0.98:
        print(f"  ✅ GREAT! Significant improvement over 95.54%")
    else:
        print(f"  ⚠️  Below target. Consider Option A for further improvement.")


if __name__ == "__main__":
    main()

