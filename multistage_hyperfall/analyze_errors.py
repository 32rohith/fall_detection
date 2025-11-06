"""
Error Analysis Script
=====================

Analyze the 576 misclassified samples to understand what's hard
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from multistage_hyperfall_model import MultiStageHyperFall
from data_preprocessing import SisFallPreprocessor

def analyze_errors():
    print("="*70)
    print("ERROR ANALYSIS - Finding Hard Examples")
    print("="*70)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiStageHyperFall(dropout=0.2).to(device)
    
    checkpoint = torch.load('models/best_multistage_hyperfall.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("\n✅ Model loaded")
    
    # Load data (same as training)
    preprocessor = SisFallPreprocessor(
        data_dir='../SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    # Normalize
    scaler = StandardScaler()
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    scaler.fit(X_train_val.reshape(X_train_val.shape[0], -1))
    X_test_norm = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    print(f"\n✅ Data loaded: {len(X_test)} test samples")
    
    # Predict in BATCHES to avoid OOM
    batch_size = 64
    all_probs = []
    
    print(f"  Predicting in batches of {batch_size}...")
    
    with torch.no_grad():
        for i in range(0, len(X_test_norm), batch_size):
            batch = X_test_norm[i:i+batch_size]
            X_batch_torch = torch.FloatTensor(batch).to(device)
            
            logits = model(X_batch_torch)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.extend(probs)
            
            # Clear cache
            del X_batch_torch, logits, probs
            torch.cuda.empty_cache()
    
    probs = np.array(all_probs)
    
    preds = (probs > 0.5).astype(int)
    
    # Find errors
    errors = (preds != y_test)
    false_positives = (preds == 1) & (y_test == 0)
    false_negatives = (preds == 0) & (y_test == 1)
    
    print(f"\n📊 Error Breakdown:")
    print(f"  Total errors: {errors.sum()}")
    print(f"  False Positives (ADL→Fall): {false_positives.sum()}")
    print(f"  False Negatives (Fall→ADL): {false_negatives.sum()}")
    
    # Analyze confidence on errors
    error_probs = probs[errors]
    error_labels = y_test[errors]
    
    print(f"\n🎯 Error Confidence Analysis:")
    print(f"  Mean probability on errors: {error_probs.mean():.3f}")
    print(f"  Std probability on errors: {error_probs.std():.3f}")
    print(f"  Errors near threshold (0.4-0.6): {((error_probs > 0.4) & (error_probs < 0.6)).sum()}")
    
    # Hardest examples (most confident mistakes)
    fp_confident = probs[false_positives].mean() if false_positives.sum() > 0 else 0
    fn_confident = probs[false_negatives].mean() if false_negatives.sum() > 0 else 0
    
    print(f"\n💀 Hardest Examples:")
    print(f"  FP confidence: {fp_confident:.3f} (model very sure these ADLs are Falls!)")
    print(f"  FN confidence: {fn_confident:.3f} (model very sure these Falls are ADLs!)")
    
    # Save hard examples indices
    hard_examples = {
        'false_positive_indices': np.where(false_positives)[0].tolist(),
        'false_negative_indices': np.where(false_negatives)[0].tolist(),
        'fp_probabilities': probs[false_positives].tolist(),
        'fn_probabilities': probs[false_negatives].tolist()
    }
    
    import json
    with open('results/hard_examples.json', 'w') as f:
        json.dump(hard_examples, f, indent=2)
    
    print(f"\n✅ Hard examples saved to: results/hard_examples.json")
    
    # Visualize
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(probs[y_test==0], bins=50, alpha=0.5, label='ADL (true)', color='blue')
    plt.hist(probs[y_test==1], bins=50, alpha=0.5, label='Fall (true)', color='red')
    plt.axvline(0.5, color='black', linestyle='--', label='Threshold')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Count')
    plt.title('Prediction Distribution')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.scatter(range(len(probs)), probs, c=y_test, cmap='coolwarm', alpha=0.3, s=1)
    plt.axhline(0.5, color='black', linestyle='--')
    plt.xlabel('Sample Index')
    plt.ylabel('Predicted Probability')
    plt.title('Predictions vs True Labels')
    plt.colorbar(label='True Label')
    
    plt.tight_layout()
    plt.savefig('results/error_analysis.png', dpi=150)
    print(f"✅ Visualization saved to: results/error_analysis.png")
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS:")
    print("="*70)
    print("\n1. **Hard Example Mining**: Focus training on these 576 samples")
    print("2. **Threshold Optimization**: Current 0.5 may not be optimal")
    print("3. **Feature Enhancement**: Hard examples need richer features")
    print("4. **Ensemble**: Combine multiple models to handle edge cases")
    print("\n" + "="*70)

if __name__ == '__main__':
    analyze_errors()

