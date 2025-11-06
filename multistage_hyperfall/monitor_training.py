"""
Monitor Training Progress
=========================

Quick script to check if training is running and view latest results
"""

import os
import json
import time

def check_training_status():
    """Check current training status"""
    print("="*70)
    print("MULTISTAGE-HYPERFALL TRAINING MONITOR")
    print("="*70)
    
    # Check if results file exists
    results_file = 'results/multistage_hyperfall_results.json'
    model_file = 'models/best_multistage_hyperfall.pth'
    
    if os.path.exists(results_file):
        print("\nTraining COMPLETED!")
        print("-" * 70)
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        print(f"\nFinal Test Results:")
        print(f"  Accuracy:  {results['test_accuracy']*100:.2f}%")
        print(f"  Precision: {results['test_precision']*100:.2f}%")
        print(f"  Recall:    {results['test_recall']*100:.2f}%")
        print(f"  F1-Score:  {results['test_f1']*100:.2f}%")
        print(f"  AUC-ROC:   {results['test_auc']*100:.2f}%")
        
        print(f"\nBest Validation Accuracy: {results['best_val_accuracy']*100:.2f}%")
        
        cm = results['confusion_matrix']
        tn, fp = cm[0]
        fn, tp = cm[1]
        
        print(f"\nConfusion Matrix:")
        print(f"  TN: {tn}  FP: {fp}")
        print(f"  FN: {fn}  TP: {tp}")
        
        if results['test_accuracy'] >= 0.98:
            print("\nSUCCESS! ACHIEVED 98%+ ACCURACY!")
        else:
            print(f"\nCurrent: {results['test_accuracy']*100:.2f}%")
            print("Recommendation: Continue training or tune hyperparameters")
        
    elif os.path.exists(model_file):
        print("\nTraining IN PROGRESS...")
        print("-" * 70)
        print(f"  Model checkpoint exists: {model_file}")
        print("  Waiting for final results...")
        
    else:
        print("\nTraining NOT STARTED or NO CHECKPOINTS YET")
        print("-" * 70)
        print("  Check if training process is running")
        print("  Expected files:")
        print(f"    - {model_file}")
        print(f"    - {results_file}")
    
    print("\n" + "="*70)

if __name__ == '__main__':
    check_training_status()





