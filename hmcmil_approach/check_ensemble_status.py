"""
Check Ensemble Training Status
===============================

Run this anytime to see progress!
"""

import os
import glob
from datetime import datetime

print("\n" + "="*60)
print("🔍 ENSEMBLE TRAINING STATUS")
print("="*60 + "\n")

# Check if ensemble_models directory exists
if not os.path.exists('ensemble_models'):
    print("❌ Ensemble training not started yet")
    print("   Run: python train_ensemble.py")
else:
    # Count completed models
    model_files = glob.glob('ensemble_models/*.pth')
    n_completed = len(model_files)
    
    print(f"✅ Models completed: {n_completed}/5\n")
    
    if n_completed == 0:
        print("⏳ Training in progress (Model 1)...")
        print("   First model takes ~35-45 minutes")
    elif n_completed < 5:
        print(f"⏳ Training in progress (Model {n_completed+1})...")
        print(f"   Estimated remaining: {(5-n_completed)*40} minutes")
        print("\n📊 Completed models:")
        
        for model_file in sorted(model_files):
            # Get file modification time
            mod_time = os.path.getmtime(model_file)
            mod_time_str = datetime.fromtimestamp(mod_time).strftime('%H:%M:%S')
            print(f"   ✅ {os.path.basename(model_file)} (saved at {mod_time_str})")
    else:
        print("🎉 ALL 5 MODELS TRAINED!\n")
        print("📊 Saved models:")
        
        for model_file in sorted(model_files):
            mod_time = os.path.getmtime(model_file)
            mod_time_str = datetime.fromtimestamp(mod_time).strftime('%H:%M:%S')
            print(f"   ✅ {os.path.basename(model_file)} (saved at {mod_time_str})")
        
        print("\n" + "="*60)
        print("🎯 NEXT STEP:")
        print("="*60)
        print("\nRun ensemble evaluation to get final 98%+ accuracy:")
        print("   python evaluate_ensemble.py\n")

print("="*60)





