"""
Threshold-Based Pre-Filter for Fall Detection
==============================================

Stage 1 of MultiStage-HyperFall pipeline

Filters out obvious ADL cases based on acceleration and gyroscope magnitude:
- If max(accel) < 0.8g → ADL (no fall possible)
- If max(accel) > 2.0g AND max(gyro) > 3.0 rad/s → Likely fall
- Otherwise → Route to neural network

Expected to prune 65% of samples (mostly ADL)
"""

import numpy as np

class ThresholdFilter:
    """
    Threshold-based pre-filter for fall detection
    
    Args:
        adl_threshold: Maximum acceleration for confident ADL (g)
        fall_accel_threshold: Minimum acceleration for probable fall (g)
        fall_gyro_threshold: Minimum angular velocity for probable fall (rad/s)
    """
    
    def __init__(self, 
                 adl_threshold=0.8,
                 fall_accel_threshold=2.0,
                 fall_gyro_threshold=3.0):
        self.adl_threshold = adl_threshold
        self.fall_accel_threshold = fall_accel_threshold
        self.fall_gyro_threshold = fall_gyro_threshold
        
        # Statistics
        self.total_samples = 0
        self.adl_filtered = 0
        self.fall_direct = 0
        self.neural_routed = 0
    
    def filter_window(self, window):
        """
        Apply threshold filter to a single window
        
        Args:
            window: (9, T) sensor data [ADXL_xyz, Gyro_xyz, MMA_xyz]
        
        Returns:
            decision: 0 (ADL), 1 (Fall), or None (route to neural)
            confidence: 'high' or 'uncertain'
        """
        # Extract accelerometer data (use both ADXL and MMA)
        adxl = window[0:3, :]  # ADXL345 channels
        mma = window[6:9, :]   # MMA8451Q channels
        gyro = window[3:6, :]  # ITG3200 channels
        
        # Compute magnitudes
        mag_adxl = np.linalg.norm(adxl, axis=0)
        mag_mma = np.linalg.norm(mma, axis=0)
        mag_gyro = np.linalg.norm(gyro, axis=0)
        
        # Get maximum values
        max_adxl = np.max(mag_adxl)
        max_mma = np.max(mag_mma)
        max_gyro_deg = np.max(mag_gyro)  # in °/s
        max_gyro_rad = max_gyro_deg * (np.pi / 180.0)  # convert to rad/s
        
        # Use the larger acceleration magnitude
        max_accel = max(max_adxl, max_mma)
        
        self.total_samples += 1
        
        # Rule 1: Low acceleration → Confident ADL
        if max_accel < self.adl_threshold:
            self.adl_filtered += 1
            return 0, 'high'
        
        # Rule 2: High acceleration AND high rotation → Probable Fall
        if max_accel > self.fall_accel_threshold and max_gyro_rad > self.fall_gyro_threshold:
            self.fall_direct += 1
            return 1, 'high'
        
        # Rule 3: Uncertain → Route to neural network
        self.neural_routed += 1
        return None, 'uncertain'
    
    def filter_batch(self, windows):
        """
        Apply threshold filter to a batch of windows
        
        Args:
            windows: (N, 9, T) sensor data
        
        Returns:
            decisions: (N,) array: 0 (ADL), 1 (Fall), or -1 (route to neural)
            confidences: (N,) array: 'high' or 'uncertain'
            indices_for_neural: List of indices that need neural processing
        """
        N = windows.shape[0]
        decisions = np.full(N, -1, dtype=np.int32)  # -1 = uncertain
        confidences = np.array(['uncertain'] * N, dtype=object)
        indices_for_neural = []
        
        for i in range(N):
            decision, confidence = self.filter_window(windows[i])
            
            if decision is not None:
                decisions[i] = decision
                confidences[i] = confidence
            else:
                indices_for_neural.append(i)
        
        return decisions, confidences, indices_for_neural
    
    def get_statistics(self):
        """Get filtering statistics"""
        if self.total_samples == 0:
            return {
                'total': 0,
                'adl_filtered': 0,
                'fall_direct': 0,
                'neural_routed': 0,
                'prune_rate': 0.0
            }
        
        prune_rate = (self.adl_filtered + self.fall_direct) / self.total_samples
        
        return {
            'total': self.total_samples,
            'adl_filtered': self.adl_filtered,
            'fall_direct': self.fall_direct,
            'neural_routed': self.neural_routed,
            'adl_prune_pct': (self.adl_filtered / self.total_samples) * 100,
            'fall_direct_pct': (self.fall_direct / self.total_samples) * 100,
            'neural_pct': (self.neural_routed / self.total_samples) * 100,
            'prune_rate': prune_rate * 100
        }
    
    def reset_statistics(self):
        """Reset filtering statistics"""
        self.total_samples = 0
        self.adl_filtered = 0
        self.fall_direct = 0
        self.neural_routed = 0


def test_threshold_filter():
    """Test the threshold filter"""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sisfall_loader import SisFallLoader
    
    print("="*70)
    print("🧪 TESTING THRESHOLD FILTER")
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
    test_subjects = available_subjects[:5]  # 5 subjects
    
    print(f"\nLoading {len(test_subjects)} subjects...")
    X, y, subjects = loader.load_all_data(subjects=test_subjects)
    
    print(f"\n  Loaded {len(X):,} windows")
    print(f"  ADL: {(y==0).sum():,}, Fall: {(y==1).sum():,}")
    
    # Test threshold filter
    print("\n" + "="*70)
    print("📊 APPLYING THRESHOLD FILTER")
    print("="*70)
    
    filter = ThresholdFilter(
        adl_threshold=0.8,
        fall_accel_threshold=2.0,
        fall_gyro_threshold=3.0
    )
    
    decisions, confidences, neural_indices = filter.filter_batch(X)
    
    stats = filter.get_statistics()
    
    print(f"\n  Total samples: {stats['total']:,}")
    print(f"  ADL filtered (confident): {stats['adl_filtered']:,} ({stats['adl_prune_pct']:.1f}%)")
    print(f"  Fall detected (confident): {stats['fall_direct']:,} ({stats['fall_direct_pct']:.1f}%)")
    print(f"  Routed to neural: {stats['neural_routed']:,} ({stats['neural_pct']:.1f}%)")
    print(f"\n  ✅ Pruned: {stats['prune_rate']:.1f}% of samples")
    
    # Accuracy of direct decisions
    print("\n" + "="*70)
    print("🎯 ACCURACY OF THRESHOLD DECISIONS")
    print("="*70)
    
    confident_mask = decisions != -1
    confident_decisions = decisions[confident_mask]
    confident_labels = y[confident_mask]
    
    if len(confident_decisions) > 0:
        accuracy = (confident_decisions == confident_labels).mean()
        
        adl_correct = ((confident_decisions == 0) & (confident_labels == 0)).sum()
        adl_total = (confident_labels == 0).sum()
        fall_correct = ((confident_decisions == 1) & (confident_labels == 1)).sum()
        fall_total = (confident_labels == 1).sum()
        
        print(f"\n  Overall accuracy: {accuracy*100:.2f}%")
        print(f"  ADL correct: {adl_correct}/{adl_total} ({adl_correct/max(adl_total,1)*100:.1f}%)")
        print(f"  Fall correct: {fall_correct}/{fall_total} ({fall_correct/max(fall_total,1)*100:.1f}%)")
    
    # What goes to neural network
    print("\n" + "="*70)
    print("🧠 SAMPLES FOR NEURAL NETWORK")
    print("="*70)
    
    neural_labels = y[neural_indices]
    neural_adl = (neural_labels == 0).sum()
    neural_fall = (neural_labels == 1).sum()
    
    print(f"\n  Total for neural: {len(neural_indices):,}")
    print(f"  ADL: {neural_adl:,} ({neural_adl/len(neural_indices)*100:.1f}%)")
    print(f"  Fall: {neural_fall:,} ({neural_fall/len(neural_indices)*100:.1f}%)")
    
    print("\n" + "="*70)
    print("✅ STEP 2 COMPLETE!")
    print("="*70)
    print(f"\n  Computational savings: ~{stats['prune_rate']:.0f}%")
    print(f"  Next: Build statistical features for neural processing")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    test_threshold_filter()





