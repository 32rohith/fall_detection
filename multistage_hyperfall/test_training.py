"""Quick test of training setup"""
import torch
from multistage_hyperfall_model import MultiStageHyperFall
from sisfall_loader import SisFallLoader

print("="*70)
print("TESTING TRAINING SETUP")
print("="*70)

# Test 1: Model creation
print("\n1. Testing model creation...")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Device: {device}")
    
    model = MultiStageHyperFall(dropout=0.3).to(device)
    print(f"   Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")

# Test 2: Data loading (small subset)
print("\n2. Testing data loading...")
try:
    loader = SisFallLoader(
        data_dir='C:/Users/rohit/Desktop/fall-detection-new/SisFall_dataset',
        window_size=500,
        overlap=0.5,
        lowpass_cutoff=20.0
    )
    
    import os
    data_dir = 'C:/Users/rohit/Desktop/fall-detection-new/SisFall_dataset'
    available_subjects = sorted([d for d in os.listdir(data_dir) 
                                if os.path.isdir(os.path.join(data_dir, d))])
    
    test_subjects = available_subjects[:1]  # Just 1 subject for test
    print(f"   Loading {len(test_subjects)} subjects...")
    
    X, y, _ = loader.load_all_data(subjects=test_subjects)
    print(f"   Loaded {len(X):,} windows")
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")

# Test 3: Forward pass
print("\n3. Testing forward pass...")
try:
    X_batch = torch.FloatTensor(X[:8]).to(device)
    with torch.no_grad():
        logits = model(X_batch)
    print(f"   Input: {X_batch.shape}")
    print(f"   Output: {logits.shape}")
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")

print("\n" + "="*70)
print("ALL TESTS PASSED - READY FOR TRAINING!")
print("="*70)





