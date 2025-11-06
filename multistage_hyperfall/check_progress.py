"""Quick Progress Checker"""
import os
import json
import glob

print("="*70)
print("MULTISTAGE-HYPERFALL TRAINING PROGRESS")
print("="*70)

# Check if training is complete
results_file = 'results/final_results.json'
model_file = 'models/best_multistage_hyperfall.pth'

if os.path.exists(results_file):
    print("\nSTATUS: TRAINING COMPLETE!")
    print("-"*70)
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    print(f"\nFINAL TEST RESULTS:")
    print(f"  Accuracy:  {results['test_accuracy']*100:.2f}%")
    print(f"  Precision: {results['test_precision']*100:.2f}%")
    print(f"  Recall:    {results['test_recall']*100:.2f}%")
    print(f"  F1-Score:  {results['test_f1']*100:.2f}%")
    print(f"  AUC-ROC:   {results['test_auc']*100:.2f}%")
    
    print(f"\nBest Val Accuracy: {results['best_val_accuracy']*100:.2f}%")
    
    if results['test_accuracy'] >= 0.98:
        print("\n>>> SUCCESS! ACHIEVED 98%+ ACCURACY! <<<")
    
    print(f"\nTimestamp: {results['timestamp']}")
    
elif os.path.exists(model_file):
    print("\nSTATUS: TRAINING IN PROGRESS...")
    print("-"*70)
    print(f"  Checkpoint found: {model_file}")
    
    # Check file modification time
    import time
    mtime = os.path.getmtime(model_file)
    age = time.time() - mtime
    print(f"  Last updated: {age/60:.1f} minutes ago")
    
    if age < 180:  # Less than 3 minutes
        print("  Status: ACTIVE (recently updated)")
    else:
        print("  Status: May have stopped (check manually)")
    
else:
    print("\nSTATUS: TRAINING NOT STARTED OR NO CHECKPOINTS YET")
    print("-"*70)
    print("  Waiting for first checkpoint...")

print("\n" + "="*70)

# Check for visualizations
viz_files = glob.glob('results/*.png')
if viz_files:
    print(f"\nVisualizations available ({len(viz_files)}):")
    for f in viz_files:
        print(f"  - {os.path.basename(f)}")





