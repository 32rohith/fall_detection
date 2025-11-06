"""
Quick test for V2 training setup
Test with 2 epochs only
"""

import sys
import torch

# Import and test
from train_v2 import *

print("\n" + "="*70)
print("TESTING V2 TRAINING SETUP")
print("="*70 + "\n")

# Test model creation
print("1. Testing model creation...")
model = MultiStageHyperFallV2(dropout=0.2)
total_params = sum(p.numel() for p in model.parameters())
print(f"   Model created: {total_params:,} parameters ({total_params/1e6:.2f}M)")

# Test forward pass
print("\n2. Testing forward pass...")
x = torch.randn(4, 9, 500)
logits = model(x)
print(f"   Input: {x.shape}")
print(f"   Output: {logits.shape}")
print(f"   Forward pass successful!")

# Test augmentation
print("\n3. Testing augmentation...")
augmenter = AdvancedAugmentation()
x_aug = augmenter(x.numpy()[0], prob=0.8)
print(f"   Original shape: {x.numpy()[0].shape}")
print(f"   Augmented shape: {x_aug.shape}")
print(f"   Augmentation successful!")

# Test dataset
print("\n4. Testing dataset...")
X_dummy = np.random.randn(10, 9, 500)
y_dummy = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
dataset = AugmentedDataset(X_dummy, y_dummy, augmenter=augmenter, augment=True)
print(f"   Dataset size: {len(dataset)}")
x_sample, y_sample = dataset[0]
print(f"   Sample shape: {x_sample.shape}")
print(f"   Dataset successful!")

# Test balance
print("\n5. Testing balance_dataset...")
subjects_dummy = np.array(['S1']*5 + ['S2']*5)
X_bal, y_bal, subj_bal = balance_dataset(X_dummy, y_dummy, subjects_dummy, target_ratio=0.65)
print(f"   Original: {len(X_dummy)} samples")
print(f"   Balanced: {len(X_bal)} samples")
print(f"   Balance successful!")

# Test split
print("\n6. Testing subject_independent_split...")
X_train, X_val, X_test, y_train, y_val, y_test, _, _, _ = subject_independent_split(
    X_dummy, y_dummy, subjects_dummy, train_ratio=0.5, val_ratio=0.25, seed=42
)
print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"   Split successful!")

# Test loss
print("\n7. Testing loss function...")
criterion = FocalLoss(alpha=0.25, gamma=2.0, label_smoothing=0.1)
logits_test = torch.randn(4, 1)
targets_test = torch.FloatTensor([[0], [1], [0], [1]])
loss = criterion(logits_test, targets_test)
print(f"   Loss: {loss.item():.4f}")
print(f"   Loss function successful!")

print("\n" + "="*70)
print("ALL TESTS PASSED!")
print("="*70)
print("\nV2 training setup is ready!")
print("You can now run: python train_v2.py")
print("="*70 + "\n")





