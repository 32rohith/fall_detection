"""
Utility Functions for GNN-Transformer Fall Detection
- Focal Loss
- Metrics computation (Acc, Precision, Recall, F1, Specificity, Sensitivity, AUC)
- Visualization (adjacency, confusion matrix, ROC, PR curves)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    roc_auc_score, classification_report
)
import os


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    FL(p) = -α(1-p)^γ log(p)
    """
    def __init__(self, alpha=0.6, gamma=2.0):
        """
        Args:
            alpha: Weight for positive class (Falls) = 0.6
            gamma: Focusing parameter = 2.0
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (batch, 1) predictions from sigmoid
            targets: (batch,) ground truth labels (0 or 1)
        """
        inputs = inputs.view(-1)
        targets = targets.float()
        
        # Binary cross entropy
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        # Focal loss weights
        pt = torch.exp(-bce_loss)  # pt = p if y=1, 1-p if y=0
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        focal_loss = focal_weight * bce_loss
        
        return focal_loss.mean()


def compute_metrics(y_true, y_pred, y_prob):
    """
    Compute all classification metrics
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted binary labels
        y_prob: Predicted probabilities
    
    Returns:
        metrics: Dict with all metrics
    """
    # Basic metrics
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)  # Sensitivity
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix for specificity
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivity = recall  # Same as recall
    else:
        specificity = 0.0
        sensitivity = recall
    
    # AUC
    try:
        auc_score = roc_auc_score(y_true, y_prob)
    except:
        auc_score = 0.0
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity': specificity,
        'sensitivity': sensitivity,
        'auc': auc_score
    }


def plot_training_curves(history, save_path):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    axes[0, 1].set_title('Accuracy Curves')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # F1 Score
    axes[1, 0].plot(epochs, history['train_f1'], 'b-', label='Train F1')
    axes[1, 0].plot(epochs, history['val_f1'], 'r-', label='Val F1')
    axes[1, 0].set_title('F1 Score Curves')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # AUC
    axes[1, 1].plot(epochs, history['train_auc'], 'b-', label='Train AUC')
    axes[1, 1].plot(epochs, history['val_auc'], 'r-', label='Val AUC')
    axes[1, 1].set_title('AUC Curves')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('AUC')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] Training curves saved to {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['ADL', 'Fall'], yticklabels=['ADL', 'Fall'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] Confusion matrix saved to {save_path}")


def plot_roc_curve(y_true, y_prob, save_path):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] ROC curve saved to {save_path}")


def plot_pr_curve(y_true, y_prob, save_path):
    """Plot Precision-Recall curve"""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] PR curve saved to {save_path}")


def plot_adjacency_matrix(adj_matrix, save_path):
    """Plot learned adjacency matrix"""
    sensor_names = [
        'ADXL_X', 'ADXL_Y', 'ADXL_Z',
        'ITG_X', 'ITG_Y', 'ITG_Z',
        'MMA_X', 'MMA_Y', 'MMA_Z'
    ]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(adj_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                xticklabels=sensor_names, yticklabels=sensor_names,
                cbar_kws={'label': 'Connection Strength'})
    plt.title('Learned Sensor Adjacency Matrix\n(Inter-Sensor Relationships)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] Adjacency matrix saved to {save_path}")


def print_classification_report(y_true, y_pred):
    """Print detailed classification report"""
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=['ADL', 'Fall'], digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print("\nConfusion Matrix:")
        print(f"  TN: {tn:5d}  |  FP: {fp:5d}")
        print(f"  FN: {fn:5d}  |  TP: {tp:5d}")
    
    print("="*60 + "\n")


def save_metrics_to_csv(history, save_path):
    """Save training history to CSV"""
    import pandas as pd
    df = pd.DataFrame(history)
    df.to_csv(save_path, index=False)
    print(f"[Metrics] Training history saved to {save_path}")


if __name__ == '__main__':
    # Test Focal Loss
    print("Testing Focal Loss...")
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    
    inputs = torch.tensor([0.9, 0.1, 0.8, 0.2], requires_grad=True)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
    
    loss = criterion(inputs, targets)
    print(f"Focal Loss: {loss.item():.4f}")
    
    # Test metrics
    print("\nTesting metrics...")
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.95, 0.4, 0.15])
    
    metrics = compute_metrics(y_true, y_pred, y_prob)
    print("Metrics:", metrics)
    
    print("\n✅ Utils test passed!")









