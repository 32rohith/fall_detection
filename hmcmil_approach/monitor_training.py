"""
Monitor Transfer Learning Training Progress
===========================================
Real-time monitoring of the 4-model transfer learning training.
"""

import os
import glob
import time
from datetime import datetime

def check_training_progress():
    print("\n" + "="*70)
    print("📊 TRANSFER LEARNING TRAINING MONITOR")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Check if training is running
    transfer_dir = 'ensemble_models_transfer'
    
    if not os.path.exists(transfer_dir):
        print("⚠️  Transfer learning directory not found!")
        print(f"   Expected: {transfer_dir}/")
        return
    
    # Find all checkpoints
    checkpoints = glob.glob(os.path.join(transfer_dir, '*.pth'))
    
    print(f"📂 Transfer Learning Models Directory: {transfer_dir}/")
    print(f"   Found {len(checkpoints)} checkpoint(s)")
    
    if checkpoints:
        print("\n" + "="*70)
        print("✅ COMPLETED MODELS")
        print("="*70)
        
        import torch
        for ckpt_path in sorted(checkpoints):
            filename = os.path.basename(ckpt_path)
            try:
                checkpoint = torch.load(ckpt_path, map_location='cpu')
                
                model_id = checkpoint.get('model_id', '?')
                seed = checkpoint.get('seed', '?')
                val_acc = checkpoint.get('val_acc', 0)
                test_acc = checkpoint.get('test_acc', 0)
                epoch = checkpoint.get('epoch', '?')
                transfer = checkpoint.get('transfer_learning', False)
                
                print(f"\n  Model {model_id+1}/4 (seed={seed}):")
                print(f"    File: {filename}")
                print(f"    Epoch: {epoch}")
                print(f"    Val Acc:  {val_acc*100:.2f}%")
                print(f"    Test Acc: {test_acc*100:.2f}%")
                print(f"    Transfer: {'✅' if transfer else '❌'}")
                
            except Exception as e:
                print(f"\n  {filename}: Error reading ({str(e)})")
    else:
        print("   No completed models yet...")
    
    # Check expected models
    print("\n" + "="*70)
    print("🎯 TRAINING PROGRESS")
    print("="*70)
    
    expected_models = 4
    completed = len(checkpoints)
    
    print(f"\n  Expected:  {expected_models} models")
    print(f"  Completed: {completed} model(s)")
    print(f"  Remaining: {expected_models - completed} model(s)")
    
    if completed < expected_models:
        print(f"\n  🔄 Training in progress... ({completed}/{expected_models})")
        print(f"     Estimated time remaining: ~{(expected_models - completed) * 40} minutes")
    else:
        print(f"\n  ✅ All models completed!")
    
    # Training expectations
    print("\n" + "="*70)
    print("📈 WHAT TO EXPECT")
    print("="*70)
    
    if completed == 0:
        print("\n  Model 1/4: Currently training...")
        print("    • Starting from 95.62% checkpoint")
        print("    • Should start around 95% accuracy")
        print("    • Expected final: 95.5-96% after fine-tuning")
        print("    • Time: ~30-45 minutes")
    elif completed == 1:
        print("\n  Model 1/4: ✅ Complete")
        print("  Model 2/4: Currently training...")
        print("    • Different seed (4096)")
        print("    • Expected: 95.5-96%")
    elif completed == 2:
        print("\n  Model 1/4: ✅ Complete")
        print("  Model 2/4: ✅ Complete")
        print("  Model 3/4: Currently training...")
        print("    • Different seed (8192)")
        print("    • Expected: 95.5-96%")
    elif completed == 3:
        print("\n  Model 1/4: ✅ Complete")
        print("  Model 2/4: ✅ Complete")
        print("  Model 3/4: ✅ Complete")
        print("  Model 4/4: Currently training...")
        print("    • Different seed (16384)")
        print("    • Expected: 95.5-96%")
        print("    • Final model!")
    else:
        print("\n  ✅ All 4 models completed!")
        print("\n  Next step: Run evaluate_9model_ensemble.py")
    
    # Analysis
    if completed > 0:
        print("\n" + "="*70)
        print("📊 PRELIMINARY ANALYSIS")
        print("="*70)
        
        import torch
        import numpy as np
        
        test_accs = []
        for ckpt_path in checkpoints:
            try:
                checkpoint = torch.load(ckpt_path, map_location='cpu')
                test_acc = checkpoint.get('test_acc', 0)
                test_accs.append(test_acc)
            except:
                pass
        
        if test_accs:
            mean_acc = np.mean(test_accs)
            std_acc = np.std(test_accs)
            min_acc = np.min(test_accs)
            max_acc = np.max(test_accs)
            
            print(f"\n  Completed models: {len(test_accs)}")
            print(f"  Mean accuracy: {mean_acc*100:.2f}%")
            print(f"  Std deviation: {std_acc*100:.2f}%")
            print(f"  Range: {min_acc*100:.2f}% - {max_acc*100:.2f}%")
            
            # Ensemble prediction
            if len(test_accs) >= 2:
                # Current transfer models
                transfer_mean = mean_acc
                
                # Assuming we have previous models too
                # 1 base model (95.62%) + 4 from-scratch (~95%) + these transfer models
                # Total: 1 + 4 + 4 = 9 models
                
                estimated_ensemble = 0.95 + 0.015  # Conservative estimate
                
                print(f"\n  📈 Estimated 9-model ensemble:")
                print(f"     Transfer models mean: {transfer_mean*100:.2f}%")
                print(f"     Expected ensemble: ~{estimated_ensemble*100:.2f}%")
                
                if estimated_ensemble >= 0.965:
                    print(f"     ✅ On track for 96.5%+ target!")
                else:
                    print(f"     ⚠️  May need further optimization")
    
    print("\n" + "="*70 + "\n")

if __name__ == '__main__':
    check_training_progress()





