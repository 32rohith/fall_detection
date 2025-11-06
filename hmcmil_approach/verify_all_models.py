"""
Verify ALL Model Checkpoints
=============================
Check accuracy of:
1. Base HMC-MIL model (95.62%)
2. 4 from-scratch ensemble models
3. Any other checkpoints

This ensures we're using the correct models for the 9-model ensemble.
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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

def evaluate_model(model, test_loader, device):
    """Evaluate a model and return metrics"""
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            targets = targets.to(device)
            
            with torch.amp.autocast('cuda'):
                logits, _ = model(data, return_features=True)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.detach().cpu().numpy().flatten())
            all_targets.extend(targets.detach().cpu().numpy().flatten())
    
    all_preds = np.array(all_preds).astype(int)
    all_targets = np.array(all_targets).astype(int)
    
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    return accuracy, precision, recall, f1

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*70)
    print("🔍 COMPREHENSIVE MODEL VERIFICATION")
    print("="*70 + "\n")
    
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
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    X_train_norm = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_test_norm = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    print(f"  Test set: {X_test_norm.shape}\n")
    
    # Create test loader
    test_dataset = SimpleDataset(X_test_norm, y_test)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Find all checkpoints
    checkpoints = []
    
    # 1. Base HMC-MIL model
    base_path = 'results/best_hmcmil.pth'
    if os.path.exists(base_path):
        checkpoints.append(('Base HMC-MIL', base_path, 'original'))
    
    # 2. From-scratch ensemble models
    ensemble_dir = 'ensemble_models'
    if os.path.exists(ensemble_dir):
        for filename in sorted(os.listdir(ensemble_dir)):
            if filename.endswith('.pth'):
                path = os.path.join(ensemble_dir, filename)
                checkpoints.append((filename, path, 'from_scratch'))
    
    # 3. Transfer learning models (if they exist)
    transfer_dir = 'ensemble_models_transfer'
    if os.path.exists(transfer_dir):
        for filename in sorted(os.listdir(transfer_dir)):
            if filename.endswith('.pth'):
                path = os.path.join(transfer_dir, filename)
                checkpoints.append((filename, path, 'transfer'))
    
    print("="*70)
    print(f"📊 Found {len(checkpoints)} checkpoints to verify")
    print("="*70 + "\n")
    
    results = []
    
    for name, path, model_type in checkpoints:
        print(f"🔧 Checking: {name}")
        print(f"   Path: {path}")
        
        try:
            # Load model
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
            checkpoint = torch.load(path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # Get checkpoint metadata
            ckpt_test_acc = checkpoint.get('test_acc', None)
            ckpt_val_acc = checkpoint.get('val_acc', None)
            seed = checkpoint.get('seed', 'N/A')
            
            # Evaluate
            accuracy, precision, recall, f1 = evaluate_model(model, test_loader, device)
            
            results.append({
                'name': name,
                'type': model_type,
                'checkpoint_acc': ckpt_test_acc,
                'verified_acc': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'seed': seed,
                'status': '✅' if ckpt_test_acc is None or abs(accuracy - ckpt_test_acc) < 0.01 else '⚠️'
            })
            
            print(f"   Checkpoint Test Acc: {ckpt_test_acc*100:.2f}%" if ckpt_test_acc else "   Checkpoint Test Acc: N/A")
            print(f"   Verified Test Acc:   {accuracy*100:.2f}%")
            print(f"   Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1: {f1*100:.2f}%")
            
            if ckpt_test_acc:
                diff = abs(accuracy - ckpt_test_acc)
                if diff < 0.01:
                    print(f"   ✅ PASS (diff: {diff*100:.3f}%)")
                else:
                    print(f"   ⚠️  WARNING: Mismatch (diff: {diff*100:.3f}%)")
            else:
                print(f"   ✅ EVALUATED")
            
        except Exception as e:
            print(f"   ❌ ERROR: {str(e)}")
            results.append({
                'name': name,
                'type': model_type,
                'checkpoint_acc': None,
                'verified_acc': None,
                'precision': None,
                'recall': None,
                'f1': None,
                'seed': None,
                'status': '❌'
            })
        
        print()
    
    # Summary
    print("="*70)
    print("📊 VERIFICATION SUMMARY")
    print("="*70 + "\n")
    
    # Group by type
    base_models = [r for r in results if r['type'] == 'original']
    scratch_models = [r for r in results if r['type'] == 'from_scratch']
    transfer_models = [r for r in results if r['type'] == 'transfer']
    
    def print_group(models, title):
        if not models:
            return
        
        print(f"\n{title}:")
        print("-" * 70)
        for r in models:
            name = r['name'][:45]
            acc = f"{r['verified_acc']*100:.2f}%" if r['verified_acc'] else "ERROR"
            status = r['status']
            print(f"  {status} {name:<45} {acc:>8}")
        
        valid_accs = [r['verified_acc'] for r in models if r['verified_acc'] is not None]
        if valid_accs:
            mean_acc = np.mean(valid_accs)
            std_acc = np.std(valid_accs)
            print(f"\n  Mean: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    
    print_group(base_models, "🎯 BASE MODEL (Original 95.62%)")
    print_group(scratch_models, "🔨 FROM-SCRATCH MODELS")
    print_group(transfer_models, "🔄 TRANSFER LEARNING MODELS")
    
    # Overall statistics
    all_valid = [r['verified_acc'] for r in results if r['verified_acc'] is not None]
    if all_valid:
        print("\n" + "="*70)
        print("📈 OVERALL STATISTICS")
        print("="*70)
        print(f"  Total Models: {len(results)}")
        print(f"  Valid Models: {len(all_valid)}")
        print(f"  Mean Accuracy: {np.mean(all_valid)*100:.2f}%")
        print(f"  Std Accuracy:  {np.std(all_valid)*100:.2f}%")
        print(f"  Min Accuracy:  {np.min(all_valid)*100:.2f}%")
        print(f"  Max Accuracy:  {np.max(all_valid)*100:.2f}%")
        
        # Ensemble prediction (simple averaging)
        if len(all_valid) >= 5:
            print("\n" + "="*70)
            print("🎯 ESTIMATED ENSEMBLE PERFORMANCE")
            print("="*70)
            print(f"  Available models: {len(all_valid)}")
            print(f"  Mean individual: {np.mean(all_valid)*100:.2f}%")
            
            # Rough ensemble estimate (typically 0.5-1.5% boost)
            estimated_ensemble = np.mean(all_valid) + 0.01
            print(f"  Estimated ensemble: {estimated_ensemble*100:.2f}% - {(estimated_ensemble+0.005)*100:.2f}%")
            
            if estimated_ensemble >= 0.965:
                print("\n  ✅ Expected to achieve 96.5%+ target!")
            else:
                print(f"\n  ⚠️  May fall short of 96.5% target")
                print(f"     Need ~{(0.965-estimated_ensemble)*100:.2f}% improvement")
    
    # Check if all passed
    passed = sum(1 for r in results if r['status'] == '✅')
    total = len(results)
    
    print("\n" + "="*70)
    if passed == total:
        print("✅ ALL MODELS VERIFIED SUCCESSFULLY!")
    else:
        print(f"⚠️  {passed}/{total} models verified successfully")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()





