"""
Statistical Features Stream for Fall Detection
===============================================

Stream 1 of MultiStage-HyperFall

Extracts 14 validated statistical features from sensor data:
- Magnitude features: SMA, SVM, max, min
- Variability features: std, range, IQR
- Dynamic features: jerk, zero-crossing rate
- Energy features: signal energy

These features are proven effective for fall detection in literature.
"""

import numpy as np
import torch
import torch.nn as nn

class StatisticalFeatureExtractor:
    """
    Extract 14 statistical features from sensor windows
    
    Features (per window):
    1-3. Max acceleration (X, Y, Z)
    4-6. Min acceleration (X, Y, Z)
    7. SMA (Signal Magnitude Area)
    8. SVM (Signal Vector Magnitude)
    9. Std of magnitude
    10. Range of magnitude
    11. Mean jerk magnitude
    12. Max jerk magnitude
    13. Zero-crossing rate
    14. Signal energy
    """
    
    def __init__(self):
        pass
    
    def extract_from_window(self, window):
        """
        Extract features from a single window
        
        Args:
            window: (9, T) sensor data [ADXL_xyz, Gyro_xyz, MMA_xyz]
        
        Returns:
            features: (14,) feature vector
        """
        # Use ADXL accelerometer (channels 0-2)
        accel = window[0:3, :]  # (3, T)
        
        # Feature 1-3: Max acceleration per axis
        max_x, max_y, max_z = np.max(accel, axis=1)
        
        # Feature 4-6: Min acceleration per axis
        min_x, min_y, min_z = np.min(accel, axis=1)
        
        # Compute magnitude
        magnitude = np.linalg.norm(accel, axis=0)  # (T,)
        
        # Feature 7: SMA (Signal Magnitude Area) - sum of absolute values
        sma = np.sum(np.abs(accel)) / accel.shape[1]
        
        # Feature 8: SVM (Signal Vector Magnitude) - mean of magnitude
        svm = np.mean(magnitude)
        
        # Feature 9: Standard deviation of magnitude
        std_mag = np.std(magnitude)
        
        # Feature 10: Range of magnitude
        range_mag = np.ptp(magnitude)
        
        # Feature 11-12: Jerk (derivative of acceleration)
        jerk = np.diff(accel, axis=1)  # (3, T-1)
        jerk_magnitude = np.linalg.norm(jerk, axis=0)  # (T-1,)
        mean_jerk = np.mean(jerk_magnitude)
        max_jerk = np.max(jerk_magnitude)
        
        # Feature 13: Zero-crossing rate (sign changes in acceleration)
        zcr = np.mean(np.abs(np.diff(np.sign(accel[2, :]))) > 0)  # Z-axis
        
        # Feature 14: Signal energy
        energy = np.sum(magnitude ** 2) / len(magnitude)
        
        # Stack features
        features = np.array([
            max_x, max_y, max_z,
            min_x, min_y, min_z,
            sma, svm,
            std_mag, range_mag,
            mean_jerk, max_jerk,
            zcr, energy
        ], dtype=np.float32)
        
        return features
    
    def extract_from_batch(self, windows):
        """
        Extract features from a batch of windows
        
        Args:
            windows: (N, 9, T) sensor data
        
        Returns:
            features: (N, 14) feature matrix
        """
        N = windows.shape[0]
        features = np.zeros((N, 14), dtype=np.float32)
        
        for i in range(N):
            features[i] = self.extract_from_window(windows[i])
        
        return features


class StatisticalFeatureClassifier(nn.Module):
    """
    Simple neural network for statistical features
    
    Architecture:
    - Input: 14 features
    - Hidden: [64, 32]
    - Output: 1 (binary classification)
    """
    
    def __init__(self, input_dim=14, hidden_dims=[64, 32], dropout=0.3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: (N, 14) feature matrix
        
        Returns:
            logits: (N, 1) predictions
        """
        return self.network(x)


def test_statistical_features():
    """Test statistical feature extraction"""
    import sys
    import os
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, parent_dir)
    from sisfall_loader import SisFallLoader
    
    print("="*70)
    print("🧪 TESTING STATISTICAL FEATURES")
    print("="*70)
    
    # Load data
    data_dir = 'C:/Users/rohit/Desktop/fall-detection-new/SisFall_dataset'
    loader = SisFallLoader(
        data_dir=data_dir,
        window_size=500,
        overlap=0.5,
        lowpass_cutoff=20.0
    )
    
    # Load small subset
    available_subjects = sorted([d for d in os.listdir(data_dir) 
                                if os.path.isdir(os.path.join(data_dir, d))])
    test_subjects = available_subjects[:3]  # 3 subjects
    
    print(f"\nLoading {len(test_subjects)} subjects...")
    X, y, subjects = loader.load_all_data(subjects=test_subjects)
    
    print(f"\n  Loaded {len(X):,} windows")
    print(f"  ADL: {(y==0).sum():,}, Fall: {(y==1).sum():,}")
    
    # Extract features
    print("\n" + "="*70)
    print("📊 EXTRACTING STATISTICAL FEATURES")
    print("="*70)
    
    extractor = StatisticalFeatureExtractor()
    features = extractor.extract_from_batch(X)
    
    print(f"\n  Features shape: {features.shape}")
    print(f"  Feature names:")
    feature_names = [
        "Max X", "Max Y", "Max Z",
        "Min X", "Min Y", "Min Z",
        "SMA", "SVM",
        "Std Mag", "Range Mag",
        "Mean Jerk", "Max Jerk",
        "ZCR", "Energy"
    ]
    
    for i, name in enumerate(feature_names):
        print(f"    {i+1:2d}. {name:12s}: [{features[:, i].min():.2f}, {features[:, i].max():.2f}]")
    
    # Check feature differences between ADL and Fall
    print("\n" + "="*70)
    print("📈 FEATURE STATISTICS (ADL vs Fall)")
    print("="*70)
    
    adl_features = features[y == 0]
    fall_features = features[y == 1]
    
    print(f"\n{'Feature':<15} {'ADL Mean':>12} {'Fall Mean':>12} {'Difference':>12}")
    print("-" * 55)
    
    for i, name in enumerate(feature_names):
        adl_mean = adl_features[:, i].mean()
        fall_mean = fall_features[:, i].mean()
        diff = fall_mean - adl_mean
        
        print(f"{name:<15} {adl_mean:>12.2f} {fall_mean:>12.2f} {diff:>12.2f}")
    
    # Test classifier
    print("\n" + "="*70)
    print("🧠 TESTING STATISTICAL CLASSIFIER")
    print("="*70)
    
    model = StatisticalFeatureClassifier(input_dim=14, hidden_dims=[64, 32], dropout=0.3)
    
    # Convert to torch
    X_features = torch.FloatTensor(features[:100])
    
    # Forward pass
    with torch.no_grad():
        logits = model(X_features)
    
    print(f"\n  Model input: {X_features.shape}")
    print(f"  Model output: {logits.shape}")
    print(f"  Logits range: [{logits.min():.3f}, {logits.max():.3f}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    print("\n" + "="*70)
    print("✅ STEP 3 COMPLETE!")
    print("="*70)
    print(f"\n  Features extracted: 14")
    print(f"  Model size: {total_params:,} parameters")
    print(f"  Next: Train Week 1 model (Statistical features only)")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    test_statistical_features()





