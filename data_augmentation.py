"""
Advanced Time-Series Data Augmentation for Fall Detection
- Jittering (add noise)
- Scaling (magnitude warping)
- Rotation (sensor axis rotation)
- Time Warping
- Window Slicing
- Permutation
"""

import numpy as np
import torch


class TimeSeriesAugmentation:
    """Advanced augmentation techniques for time-series sensor data"""
    
    def __init__(self, aug_prob=0.5):
        """
        Args:
            aug_prob: Probability of applying each augmentation
        """
        self.aug_prob = aug_prob
    
    def jitter(self, x, sigma=0.03):
        """Add Gaussian noise to simulate sensor noise"""
        if np.random.random() > self.aug_prob:
            return x
        
        noise = np.random.normal(loc=0., scale=sigma, size=x.shape)
        return x + noise
    
    def scaling(self, x, sigma=0.1):
        """Scale the magnitude of signals"""
        if np.random.random() > self.aug_prob:
            return x
        
        factor = np.random.normal(loc=1., scale=sigma, size=(x.shape[0], 1))
        return x * factor
    
    def rotation(self, x):
        """
        Rotate sensor data in 3D space
        Applies to accelerometer and gyroscope triplets
        """
        if np.random.random() > self.aug_prob:
            return x
        
        # Random rotation angles
        angles = np.random.uniform(-np.pi/6, np.pi/6, size=3)  # ±30 degrees
        
        # Rotation matrices for each axis
        def rot_x(theta):
            return np.array([[1, 0, 0],
                           [0, np.cos(theta), -np.sin(theta)],
                           [0, np.sin(theta), np.cos(theta)]])
        
        def rot_y(theta):
            return np.array([[np.cos(theta), 0, np.sin(theta)],
                           [0, 1, 0],
                           [-np.sin(theta), 0, np.cos(theta)]])
        
        def rot_z(theta):
            return np.array([[np.cos(theta), -np.sin(theta), 0],
                           [np.sin(theta), np.cos(theta), 0],
                           [0, 0, 1]])
        
        # Combined rotation matrix
        R = rot_z(angles[2]) @ rot_y(angles[1]) @ rot_x(angles[0])
        
        x_aug = x.copy()
        
        # Apply to ADXL345 (0:3)
        x_aug[0:3, :] = R @ x[0:3, :]
        
        # Apply to ITG3200 (3:6)
        x_aug[3:6, :] = R @ x[3:6, :]
        
        # Apply to MMA8451Q (6:9)
        x_aug[6:9, :] = R @ x[6:9, :]
        
        return x_aug
    
    def time_warp(self, x, sigma=0.2, knot=4):
        """
        Time warping: randomly warp the time dimension
        """
        if np.random.random() > self.aug_prob:
            return x
        
        orig_steps = x.shape[1]
        
        # Generate random warping curve
        warp_steps = np.arange(orig_steps)
        random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot+2,))
        
        warp_knots = np.linspace(0, orig_steps-1, knot+2)
        time_warp = np.interp(warp_steps, warp_knots, warp_knots * random_warps)
        time_warp = np.clip(time_warp, 0, orig_steps-1).astype(int)
        
        # Apply warping
        return x[:, time_warp]
    
    def window_slice(self, x, reduce_ratio=0.9):
        """
        Randomly slice a window from the signal
        """
        if np.random.random() > self.aug_prob:
            return x
        
        target_len = int(x.shape[1] * reduce_ratio)
        start = np.random.randint(0, x.shape[1] - target_len)
        
        # Extract slice and resize back to original length
        sliced = x[:, start:start+target_len]
        
        # Interpolate back to original length
        indices = np.linspace(0, target_len-1, x.shape[1])
        indices_orig = np.arange(target_len)
        
        result = np.zeros_like(x)
        for i in range(x.shape[0]):
            result[i, :] = np.interp(indices, indices_orig, sliced[i, :])
        
        return result
    
    def permutation(self, x, max_segments=5):
        """
        Randomly permute segments of the time series
        """
        if np.random.random() > self.aug_prob:
            return x
        
        num_segments = np.random.randint(2, max_segments+1)
        orig_steps = x.shape[1]
        
        seg_len = orig_steps // num_segments
        segments = []
        
        for i in range(num_segments):
            start = i * seg_len
            end = start + seg_len if i < num_segments-1 else orig_steps
            segments.append(x[:, start:end])
        
        # Shuffle segments
        np.random.shuffle(segments)
        
        return np.concatenate(segments, axis=1)
    
    def __call__(self, x):
        """
        Apply random augmentations
        
        Args:
            x: (9, 500) numpy array
        
        Returns:
            Augmented array
        """
        # Apply augmentations in sequence with probability
        x = self.jitter(x)
        x = self.scaling(x)
        x = self.rotation(x)
        x = self.time_warp(x)
        x = self.window_slice(x)
        
        return x


class MixUp:
    """
    MixUp augmentation for time series
    Mixes two samples with random weight
    """
    
    def __init__(self, alpha=0.2):
        self.alpha = alpha
    
    def __call__(self, x1, x2, y1, y2):
        """
        Args:
            x1, x2: Input samples
            y1, y2: Labels
        
        Returns:
            Mixed sample and label
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0
        
        x_mixed = lam * x1 + (1 - lam) * x2
        y_mixed = lam * y1 + (1 - lam) * y2
        
        return x_mixed, y_mixed


class TestTimeAugmentation:
    """
    Test-Time Augmentation (TTA)
    Apply multiple augmentations at test time and average predictions
    """
    
    def __init__(self, n_augmentations=5):
        """
        Args:
            n_augmentations: Number of augmented versions to generate
        """
        self.n_augmentations = n_augmentations
        self.augmenter = TimeSeriesAugmentation(aug_prob=0.3)  # Lower prob for TTA
    
    def __call__(self, x):
        """
        Args:
            x: (9, 500) numpy array
        
        Returns:
            List of augmented versions (including original)
        """
        versions = [x]  # Include original
        
        for _ in range(self.n_augmentations - 1):
            versions.append(self.augmenter(x.copy()))
        
        return versions


if __name__ == '__main__':
    print("Testing Time-Series Augmentation...")
    
    # Test sample
    x = np.random.randn(9, 500)
    
    augmenter = TimeSeriesAugmentation(aug_prob=1.0)
    
    print(f"Original shape: {x.shape}")
    print(f"Original mean: {x.mean():.4f}, std: {x.std():.4f}")
    
    # Test each augmentation
    x_jitter = augmenter.jitter(x.copy())
    print(f"Jitter: mean={x_jitter.mean():.4f}, std={x_jitter.std():.4f}")
    
    x_scale = augmenter.scaling(x.copy())
    print(f"Scaling: mean={x_scale.mean():.4f}, std={x_scale.std():.4f}")
    
    x_rot = augmenter.rotation(x.copy())
    print(f"Rotation: mean={x_rot.mean():.4f}, std={x_rot.std():.4f}")
    
    x_warp = augmenter.time_warp(x.copy())
    print(f"Time Warp: shape={x_warp.shape}")
    
    x_slice = augmenter.window_slice(x.copy())
    print(f"Window Slice: shape={x_slice.shape}")
    
    x_perm = augmenter.permutation(x.copy())
    print(f"Permutation: shape={x_perm.shape}")
    
    # Test TTA
    tta = TestTimeAugmentation(n_augmentations=5)
    versions = tta(x)
    print(f"\nTTA: Generated {len(versions)} versions")
    
    print("\n✅ Augmentation test passed!")

