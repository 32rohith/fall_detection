"""
Quick test to verify training script works without errors
Tests 2 epochs to catch any runtime issues before long training
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from train_from_checkpoint import *

def test_training():
    print("="*60)
    print("🧪 TESTING TRAINING SCRIPT")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Paths
    data_dir = '../SisFall_dataset'
    save_dir = 'test_results'
    checkpoint_path = 'results/best_hmcmil.pth'
    
    print("📁 Loading data...")
    preprocessor = SisFallPreprocessor(data_dir)
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Use only 1000 samples for quick test
    X = X[:1000]
    y = y[:1000]
    print(f"  Using {len(X)} samples for test")
    
    # Split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42, stratify=y_train_val
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(X_test.shape[0], -1)).reshape(X_test.shape)
    
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create datasets
    print("\n📦 Creating datasets...")
    train_dataset = AugmentedDataset(X_train, y_train, augment=True, aug_prob=0.6)
    val_dataset = AugmentedDataset(X_val, y_val, augment=False)
    test_dataset = AugmentedDataset(X_test, y_test, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Create model
    print("\n🧠 Creating model...")
    model = HMCMIL(
        in_channels=9, timesteps=500, embed_dim=128, num_heads=8,
        per_scale_layers=6, fusion_layers=4, dropout=0.2,
        n_wavelets=8, projection_dim=128
    ).to(device)
    
    # Load checkpoint
    print(f"\n📥 Loading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  ✅ Loaded!")
    
    # Create trainer
    print("\n🎯 Creating trainer...")
    trainer = EnhancedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        save_dir=save_dir
    )
    
    # Test training for 2 epochs
    print("\n🚀 Testing 2 epochs...")
    print("="*60)
    
    try:
        trainer.train(num_epochs=2, patience=10)
        print("\n" + "="*60)
        print("✅ TEST PASSED! All systems working!")
        print("="*60)
        return True
    except Exception as e:
        print("\n" + "="*60)
        print(f"❌ TEST FAILED: {e}")
        print("="*60)
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_training()
    sys.exit(0 if success else 1)





