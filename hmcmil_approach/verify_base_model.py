"""
Verify Base Model Accuracy
===========================
Check that the base model checkpoint actually has 95.62% accuracy
before using it for transfer learning.
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from data_preprocessing import SisFallPreprocessor
from hmcmil_approach.model_hmcmil import HMCMIL

class SimpleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*60)
    print("🔍 VERIFYING BASE MODEL ACCURACY")
    print("="*60 + "\n")
    
    # Load data - EXACT same preprocessing as training
    print("📂 Loading SisFall dataset...")
    preprocessor = SisFallPreprocessor(
        data_dir='../SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Split - EXACT same as original training
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42, stratify=y_train_val
    )
    
    # Normalize - CORRECT way
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    X_train_norm = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    X_test_norm = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    print(f"  Train: {X_train_norm.shape}")
    print(f"  Val: {X_val_norm.shape}")
    print(f"  Test: {X_test_norm.shape}\n")
    
    # Create test loader
    test_dataset = SimpleDataset(X_test_norm, y_test)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Load model
    print("🔧 Loading HMC-MIL model...")
    model = HMCMIL(
        in_channels=9,
        timesteps=500,
        embed_dim=128,
        num_heads=8,
        per_scale_layers=6,
        fusion_layers=4,
        dropout=0.2,
        n_wavelets=8,
        projection_dim=128
    ).to(device)
    
    # Load checkpoint
    checkpoint_path = 'results/best_hmcmil.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ ERROR: Checkpoint not found at {checkpoint_path}")
        return
    
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\n" + "="*60)
    print("📊 CHECKPOINT METADATA")
    print("="*60)
    for key in ['epoch', 'val_acc', 'test_acc', 'val_f1', 'test_f1']:
        if key in checkpoint:
            value = checkpoint[key]
            if 'acc' in key or 'f1' in key:
                print(f"  {key}: {value*100:.2f}%")
            else:
                print(f"  {key}: {value}")
    print("="*60 + "\n")
    
    # Evaluate
    print("🔍 Evaluating on test set...")
    model.eval()
    
    all_preds = []
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            targets = targets.to(device)
            
            with torch.amp.autocast('cuda'):
                logits, _ = model(data, return_features=True)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_probs.extend(probs.detach().cpu().numpy().flatten())
            all_preds.extend(preds.detach().cpu().numpy().flatten())
            all_targets.extend(targets.detach().cpu().numpy().flatten())
    
    all_preds = np.array(all_preds).astype(int)
    all_targets = np.array(all_targets).astype(int)
    all_probs = np.array(all_probs).astype(float)
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    print("\n" + "="*60)
    print("✅ VERIFICATION RESULTS")
    print("="*60)
    print(f"\n📊 Overall Metrics:")
    print(f"  Accuracy:  {accuracy*100:.2f}%")
    print(f"  Precision: {precision*100:.2f}%")
    print(f"  Recall:    {recall*100:.2f}%")
    print(f"  F1-Score:  {f1*100:.2f}%")
    
    print(f"\n🎯 Confusion Matrix:")
    print(f"  True Negatives:  {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Positives:  {tp}")
    
    print(f"\n📈 Class-wise Accuracy:")
    adl_acc = tn / (tn + fp) if (tn + fp) > 0 else 0
    fall_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"  ADL (0):  {adl_acc*100:.2f}%")
    print(f"  Fall (1): {fall_acc*100:.2f}%")
    
    print("\n" + "="*60)
    
    # Check if accuracy matches expected
    expected_acc = checkpoint.get('test_acc', 0.9562)
    diff = abs(accuracy - expected_acc)
    
    if diff < 0.005:  # Within 0.5%
        print("✅ VERIFICATION PASSED!")
        print(f"   Accuracy matches checkpoint: {accuracy*100:.2f}% ≈ {expected_acc*100:.2f}%")
        print("\n🎯 This model is READY for transfer learning!")
    else:
        print("⚠️  WARNING: Accuracy mismatch!")
        print(f"   Expected: {expected_acc*100:.2f}%")
        print(f"   Got:      {accuracy*100:.2f}%")
        print(f"   Difference: {diff*100:.2f}%")
        print("\n❌ This model may NOT be suitable for transfer learning!")
    
    print("="*60 + "\n")
    
    return accuracy

if __name__ == '__main__':
    main()





