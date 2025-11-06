"""
Monitor V2 Training Progress
=============================

Use this to check training progress without interrupting it.
"""

import os
import json
import time
from datetime import datetime

def monitor_training():
    """Monitor training progress"""
    
    results_dir = 'results_v2'
    checkpoint_file = os.path.join(results_dir, 'best_model_v2.pth')
    results_file = os.path.join(results_dir, 'training_results_v2.json')
    
    print("\n" + "="*70)
    print("MONITORING V2 TRAINING PROGRESS")
    print("="*70 + "\n")
    
    # Check if training has started
    if not os.path.exists(results_dir):
        print("  Status: Training not started yet")
        print(f"  Waiting for results directory: {results_dir}")
        return
    
    # Check for checkpoint
    if os.path.exists(checkpoint_file):
        import torch
        
        try:
            checkpoint = torch.load(checkpoint_file, map_location='cpu')
            
            print(f"  Status: TRAINING IN PROGRESS")
            print(f"  Current Best Epoch: {checkpoint['epoch']}")
            print(f"  Current Best Val Accuracy: {checkpoint['val_accuracy']*100:.2f}%")
            print(f"  Checkpoint saved at: {time.ctime(os.path.getmtime(checkpoint_file))}")
            
            # Estimate progress
            config = checkpoint['config']
            total_epochs = config['epochs']
            current_epoch = checkpoint['epoch']
            progress = current_epoch / total_epochs * 100
            
            print(f"\n  Progress: {current_epoch}/{total_epochs} epochs ({progress:.1f}%)")
            print(f"  [{'='*int(progress//2)}{' '*(50-int(progress//2))}] {progress:.1f}%")
            
        except Exception as e:
            print(f"  Could not load checkpoint: {e}")
    else:
        print("  Status: No checkpoint yet (training just started)")
    
    # Check for final results
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r') as f:
                results = json.load(f)
            
            print("\n" + "="*70)
            print("TRAINING COMPLETE!")
            print("="*70 + "\n")
            
            test_metrics = results['test_metrics']
            print(f"  Best Epoch: {results['best_epoch']}")
            print(f"  Training Time: {results['training_time_seconds']/3600:.2f} hours")
            print(f"\n  Final Test Results:")
            print(f"    Accuracy:  {test_metrics['accuracy']*100:.2f}%")
            print(f"    Precision: {test_metrics['precision']*100:.2f}%")
            print(f"    Recall:    {test_metrics['recall']*100:.2f}%")
            print(f"    F1-Score:  {test_metrics['f1']*100:.2f}%")
            print(f"    AUC:       {test_metrics['auc']*100:.2f}%")
            
            cm = test_metrics['confusion_matrix']
            print(f"\n  Confusion Matrix:")
            print(f"    TN: {cm['tn']}  |  FP: {cm['fp']}")
            print(f"    FN: {cm['fn']}  |  TP: {cm['tp']}")
            
            # Compare with V1
            v1_acc = 92.31
            v1_acc_thresh = 92.72
            v2_acc = test_metrics['accuracy'] * 100
            
            print(f"\n  Comparison:")
            print(f"    V1 Baseline:           {v1_acc:.2f}%")
            print(f"    V1 + Threshold Opt:    {v1_acc_thresh:.2f}%")
            print(f"    V2 (Current):          {v2_acc:.2f}%")
            print(f"    Improvement:           +{v2_acc - v1_acc_thresh:.2f}%")
            
            if v2_acc >= 94.0:
                print(f"\n  STATUS: TARGET ACHIEVED! (94%+)")
                print(f"  Next: Implement Stage 2 for 96%+")
            elif v2_acc >= 93.5:
                print(f"\n  STATUS: Almost there! (93.5%+)")
                print(f"  Consider training longer or fine-tuning")
            else:
                print(f"\n  STATUS: Below target")
                print(f"  May need to adjust hyperparameters")
            
        except Exception as e:
            print(f"  Could not load results: {e}")
    
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    monitor_training()





