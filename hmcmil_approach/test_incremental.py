"""
Quick test to verify Phase 1 training script is error-free
"""

import os
import sys
import torch
import warnings
warnings.filterwarnings('ignore')

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from data_preprocessing import SisFallPreprocessor
from data_augmentation import TimeSeriesAugmentation
from model_hmcmil import HMCMIL
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

print("\n🔍 Testing Phase 1 Incremental Training Setup")
print("=" * 60)

# Test 1: Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Device: {device}")

# Test 2: Data loading
print("\n📂 Testing data loading (first 2 subjects)...")
data_dir = '../SisFall_dataset'
preprocessor = SisFallPreprocessor(data_dir=data_dir, window_size=500, overlap=0.5)

# Mock load to test API
try:
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    print(f"✅ Data loading works: {len(X)} samples")
    
    # Use small subset for testing
    X = X[:100]
    y = y[:100]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(X_train_flat)
    X_train = scaler.transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_test = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
    
    print(f"✅ Splitting works: Train={len(X_train)}, Test={len(X_test)}")
    
except Exception as e:
    print(f"❌ Data loading failed: {e}")
    sys.exit(1)

# Test 3: Augmentation
print("\n🔄 Testing augmentation...")
try:
    augmenter = TimeSeriesAugmentation(aug_prob=0.3)
    x_sample = X_train[0]
    x_aug = augmenter(x_sample)
    print(f"✅ Augmentation works: {x_sample.shape} -> {x_aug.shape}")
except Exception as e:
    print(f"❌ Augmentation failed: {e}")
    sys.exit(1)

# Test 4: Model creation
print("\n🏗️  Testing model creation...")
try:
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
    print(f"✅ Model created successfully")
    
    # Test forward pass
    x_test_batch = torch.FloatTensor(X_train[:2]).to(device)
    with torch.no_grad():
        logits, features = model(x_test_batch, return_features=True)
    print(f"✅ Forward pass works: logits={logits.shape}, features={features.shape}")
    
except Exception as e:
    print(f"❌ Model creation/forward failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Loss computation
print("\n📉 Testing loss computation...")
try:
    from train_incremental import CombinedLossWithOHEM
    
    criterion = CombinedLossWithOHEM(
        alpha=0.7,
        gamma=2.5,
        temperature=0.07,
        ohem_ratio=0.5
    )
    
    logits_test = torch.randn(16, 1).to(device)
    features_test = torch.randn(16, 128).to(device)
    targets_test = torch.randint(0, 2, (16, 1)).float().to(device)
    
    loss, cls_loss, con_loss = criterion(logits_test, features_test, targets_test)
    print(f"✅ Loss computation works: total={loss.item():.4f}, cls={cls_loss:.4f}, con={con_loss:.4f}")
    
except Exception as e:
    print(f"❌ Loss computation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Checkpoint loading
print("\n💾 Testing checkpoint loading...")
checkpoint_path = 'results/best_hmcmil.pth'
if os.path.exists(checkpoint_path):
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Checkpoint loaded successfully from {checkpoint_path}")
        if 'val_acc' in checkpoint:
            print(f"   Baseline accuracy: {checkpoint['val_acc']*100:.2f}%")
    except Exception as e:
        print(f"❌ Checkpoint loading failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
else:
    print(f"⚠️  No checkpoint found at {checkpoint_path}")
    print(f"   Training will start from scratch")

# Test 7: Optimizer and scheduler
print("\n⚙️  Testing optimizer and scheduler...")
try:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5,
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )
    
    print(f"✅ Optimizer created: lr={optimizer.param_groups[0]['lr']:.2e}")
    print(f"✅ Scheduler created")
    
except Exception as e:
    print(f"❌ Optimizer/scheduler failed: {e}")
    sys.exit(1)

# Test 8: AMP scaler
print("\n⚡ Testing AMP scaler...")
try:
    scaler = torch.amp.GradScaler('cuda')
    print(f"✅ AMP scaler created")
except Exception as e:
    print(f"❌ AMP scaler failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("🎉 ALL TESTS PASSED!")
print("=" * 60)
print("\n✅ Ready to start Phase 1 training!")
print("   Run: cd hmcmil_approach && python train_incremental.py")
print("\n" + "=" * 60)





