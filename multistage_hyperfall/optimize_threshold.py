"""
Threshold Optimization - Quick Win for +0.5-1% Accuracy
==========================================================

Finds the optimal classification threshold to maximize accuracy/F1
"""

import os
import sys
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from multistage_hyperfall_model import MultiStageHyperFall
from data_preprocessing import SisFallPreprocessor

def optimize_threshold():
    print("="*70)
    print("THRESHOLD OPTIMIZATION")
    print("="*70)
    print("\nCurrent threshold: 0.5")
    print("Finding optimal threshold to maximize accuracy...\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiStageHyperFall(dropout=0.2).to(device)
    
    checkpoint = torch.load('models/best_multistage_hyperfall.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✅ Model loaded")
    
    # Load data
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
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42, stratify=y_train_val
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    scaler.fit(X_train_flat)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    X_test_norm = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    print(f"✅ Data loaded: {len(X_val)} val, {len(X_test)} test")
    
    # Predict on validation set IN BATCHES
    batch_size = 64
    all_probs_val = []
    
    print(f"  Predicting validation set in batches...")
    
    with torch.no_grad():
        for i in range(0, len(X_val_norm), batch_size):
            batch = X_val_norm[i:i+batch_size]
            X_batch = torch.FloatTensor(batch).to(device)
            
            logits = model(X_batch)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs_val.extend(probs)
            
            del X_batch, logits, probs
            torch.cuda.empty_cache()
    
    probs_val = np.array(all_probs_val)
    
    print(f"✅ Predictions computed")
    
    # Try different thresholds
    thresholds = np.arange(0.25, 0.75, 0.01)
    results = []
    
    print(f"\n🔍 Testing {len(thresholds)} thresholds...")
    
    for threshold in thresholds:
        preds = (probs_val > threshold).astype(int)
        
        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, zero_division=0)
        rec = recall_score(y_val, preds, zero_division=0)
        f1 = f1_score(y_val, preds, zero_division=0)
        
        results.append({
            'threshold': threshold,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        })
    
    # Find best thresholds for different metrics
    best_acc = max(results, key=lambda x: x['accuracy'])
    best_f1 = max(results, key=lambda x: x['f1'])
    best_balanced = max(results, key=lambda x: (x['precision'] + x['recall']) / 2)
    
    print(f"\n📊 RESULTS ON VALIDATION SET:")
    print(f"\n  Original (threshold=0.5):")
    orig_pred = (probs_val > 0.5).astype(int)
    print(f"    Accuracy:  {accuracy_score(y_val, orig_pred)*100:.2f}%")
    print(f"    Precision: {precision_score(y_val, orig_pred)*100:.2f}%")
    print(f"    Recall:    {recall_score(y_val, orig_pred)*100:.2f}%")
    print(f"    F1-Score:  {f1_score(y_val, orig_pred)*100:.2f}%")
    
    print(f"\n  Best for Accuracy (threshold={best_acc['threshold']:.3f}):")
    print(f"    Accuracy:  {best_acc['accuracy']*100:.2f}% (+{(best_acc['accuracy']-accuracy_score(y_val, orig_pred))*100:.2f}%)")
    print(f"    Precision: {best_acc['precision']*100:.2f}%")
    print(f"    Recall:    {best_acc['recall']*100:.2f}%")
    print(f"    F1-Score:  {best_acc['f1']*100:.2f}%")
    
    print(f"\n  Best for F1-Score (threshold={best_f1['threshold']:.3f}):")
    print(f"    Accuracy:  {best_f1['accuracy']*100:.2f}%")
    print(f"    Precision: {best_f1['precision']*100:.2f}%")
    print(f"    Recall:    {best_f1['recall']*100:.2f}%")
    print(f"    F1-Score:  {best_f1['f1']*100:.2f}% (+{(best_f1['f1']-f1_score(y_val, orig_pred))*100:.2f}%)")
    
    # Evaluate on TEST set with optimal threshold
    print(f"\n" + "="*70)
    print(f"FINAL EVALUATION ON TEST SET")
    print("="*70)
    
    # Predict on test set IN BATCHES
    all_probs_test = []
    
    print(f"  Predicting test set in batches...")
    
    with torch.no_grad():
        for i in range(0, len(X_test_norm), batch_size):
            batch = X_test_norm[i:i+batch_size]
            X_batch = torch.FloatTensor(batch).to(device)
            
            logits = model(X_batch)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs_test.extend(probs)
            
            del X_batch, logits, probs
            torch.cuda.empty_cache()
    
    probs_test = np.array(all_probs_test)
    
    # Use best F1 threshold
    optimal_threshold = best_f1['threshold']
    preds_test_optimal = (probs_test > optimal_threshold).astype(int)
    preds_test_default = (probs_test > 0.5).astype(int)
    
    print(f"\n  With DEFAULT threshold (0.5):")
    print(f"    Accuracy:  {accuracy_score(y_test, preds_test_default)*100:.2f}%")
    print(f"    Precision: {precision_score(y_test, preds_test_default)*100:.2f}%")
    print(f"    Recall:    {recall_score(y_test, preds_test_default)*100:.2f}%")
    print(f"    F1-Score:  {f1_score(y_test, preds_test_default)*100:.2f}%")
    
    print(f"\n  With OPTIMAL threshold ({optimal_threshold:.3f}):")
    acc_opt = accuracy_score(y_test, preds_test_optimal)
    prec_opt = precision_score(y_test, preds_test_optimal)
    rec_opt = recall_score(y_test, preds_test_optimal)
    f1_opt = f1_score(y_test, preds_test_optimal)
    
    print(f"    Accuracy:  {acc_opt*100:.2f}% (+{(acc_opt-accuracy_score(y_test, preds_test_default))*100:.2f}%)")
    print(f"    Precision: {prec_opt*100:.2f}%")
    print(f"    Recall:    {rec_opt*100:.2f}%")
    print(f"    F1-Score:  {f1_opt*100:.2f}%")
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm_opt = confusion_matrix(y_test, preds_test_optimal)
    tn, fp, fn, tp = cm_opt.ravel()
    
    print(f"\n  Confusion Matrix (optimal threshold):")
    print(f"    TN: {tn:4d}  |  FP: {fp:3d}")
    print(f"    FN: {fn:3d}  |  TP: {tp:4d}")
    
    # Visualize
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Metrics vs Threshold
    plt.subplot(1, 3, 1)
    plt.plot([r['threshold'] for r in results], [r['accuracy'] for r in results], 'b-', label='Accuracy')
    plt.plot([r['threshold'] for r in results], [r['f1'] for r in results], 'g-', label='F1-Score')
    plt.plot([r['threshold'] for r in results], [r['precision'] for r in results], 'r-', label='Precision')
    plt.plot([r['threshold'] for r in results], [r['recall'] for r in results], 'orange', label='Recall')
    plt.axvline(0.5, color='black', linestyle='--', alpha=0.5, label='Default (0.5)')
    plt.axvline(optimal_threshold, color='green', linestyle='--', linewidth=2, label=f'Optimal ({optimal_threshold:.3f})')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Metrics vs Threshold (Validation Set)')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Plot 2: Precision-Recall Trade-off
    plt.subplot(1, 3, 2)
    plt.plot([r['recall'] for r in results], [r['precision'] for r in results], 'b-')
    plt.scatter([best_f1['recall']], [best_f1['precision']], c='green', s=100, zorder=5, label='Optimal')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Trade-off')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Plot 3: Prediction Distribution
    plt.subplot(1, 3, 3)
    plt.hist(probs_test[y_test==0], bins=50, alpha=0.5, label='ADL', color='blue')
    plt.hist(probs_test[y_test==1], bins=50, alpha=0.5, label='Fall', color='red')
    plt.axvline(0.5, color='black', linestyle='--', label='Default (0.5)')
    plt.axvline(optimal_threshold, color='green', linestyle='--', linewidth=2, label=f'Optimal ({optimal_threshold:.3f})')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Count')
    plt.title('Test Set Distribution')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('results/threshold_optimization.png', dpi=150)
    print(f"\n✅ Visualization saved to: results/threshold_optimization.png")
    
    # Save optimal threshold
    import json
    result_dict = {
        'optimal_threshold': float(optimal_threshold),
        'default_threshold': 0.5,
        'val_accuracy_gain': float(best_f1['accuracy'] - accuracy_score(y_val, orig_pred)),
        'test_accuracy_default': float(accuracy_score(y_test, preds_test_default)),
        'test_accuracy_optimal': float(acc_opt),
        'test_accuracy_gain': float(acc_opt - accuracy_score(y_test, preds_test_default)),
        'test_metrics_optimal': {
            'accuracy': float(acc_opt),
            'precision': float(prec_opt),
            'recall': float(rec_opt),
            'f1': float(f1_opt)
        }
    }
    
    with open('results/optimal_threshold.json', 'w') as f:
        json.dump(result_dict, f, indent=2)
    
    print(f"✅ Optimal threshold saved to: results/optimal_threshold.json")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\n✅ Optimal Threshold: {optimal_threshold:.3f}")
    print(f"✅ Accuracy Gain: +{(acc_opt-accuracy_score(y_test, preds_test_default))*100:.2f}%")
    print(f"✅ New Test Accuracy: {acc_opt*100:.2f}%")
    print(f"\n💡 Use this threshold in future predictions:")
    print(f"   predictions = (probabilities > {optimal_threshold:.3f}).astype(int)")
    print("\n" + "="*70)

if __name__ == '__main__':
    optimize_threshold()

