"""
SisFall Dataset Loader - EXACT Conversion from Official README
===============================================================

Official SisFall Dataset Format:
- 9 columns (raw bits):
  1-3: ADXL345 Accel X,Y,Z (13-bit, ±16g)
  4-6: ITG3200 Gyro X,Y,Z (16-bit, ±2000°/s)
  7-9: MMA8451Q Accel X,Y,Z (14-bit, ±8g)
- Sampling: 200 Hz
- Window: 500 samples = 2.5 seconds
- Files: <CODE>_<SUBJECT>_<TRIAL>.txt (e.g., F05_SA01_R04.txt)
- Labels: Fxx → Fall (1), Dxx → ADL (0)

This loader:
1. Reads raw bit values from .txt files
2. Converts to physical units (exact from README)
3. Creates sliding windows
4. Returns (X, y, subjects) arrays
"""

import os
import numpy as np
from glob import glob
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class SisFallLoader:
    """
    Official SisFall Dataset Loader
    
    Args:
        data_dir: Path to SisFall_dataset directory
        window_size: Samples per window (default: 500 = 2.5s @ 200Hz)
        overlap: Overlap fraction (default: 0.5)
        lowpass_cutoff: Low-pass filter cutoff (Hz), None to disable
    """
    
    def __init__(self, data_dir, window_size=500, overlap=0.5, lowpass_cutoff=20.0):
        self.data_dir = data_dir
        self.window_size = window_size
        self.stride = int(window_size * (1 - overlap))
        self.lowpass_cutoff = lowpass_cutoff
        
        print(f"[SisFall Loader]")
        print(f"  Window: {window_size} samples ({window_size/200:.2f}s @ 200Hz)")
        print(f"  Stride: {self.stride} samples (overlap: {overlap*100:.0f}%)")
        print(f"  Low-pass: {lowpass_cutoff}Hz" if lowpass_cutoff else "  Low-pass: Disabled")
    
    def convert_raw_to_physical(self, data):
        """
        Convert raw values to physical units
        
        Note: SisFall data is ALREADY ZERO-CENTERED (offsets subtracted)
        We just need to apply scale factors:
        
        - ADXL345: 13-bit, ±16g → value * (32.0 / 8192.0)
        - ITG3200: 16-bit, ±2000°/s → value * (4000.0 / 65536.0)
        - MMA8451Q: 14-bit, ±8g → value * (16.0 / 16384.0)
        
        Args:
            data: (T, 9) zero-centered values
        
        Returns:
            (T, 9) physical values: [ADXL_xyz, Gyro_xyz, MMA_xyz]
        """
        # Data is already zero-centered, just apply scale factors
        adxl = data[:, 0:3].astype(np.float32)
        gyro = data[:, 3:6].astype(np.float32)
        mma  = data[:, 6:9].astype(np.float32)
        
        # Apply scaling factors
        accel_adxl = adxl * (32.0 / 8192.0)      # ±16g
        gyro_deg   = gyro * (4000.0 / 65536.0)   # ±2000°/s
        accel_mma  = mma  * (16.0 / 16384.0)     # ±8g
        
        # Stack: [ADXL(3), Gyro(3), MMA(3)]
        return np.hstack([accel_adxl, gyro_deg, accel_mma])  # (T, 9)
    
    def apply_lowpass_filter(self, signal, cutoff_hz=20.0, fs=200.0):
        """
        Apply 4th-order Butterworth low-pass filter
        
        Args:
            signal: (T, C) array
            cutoff_hz: Cutoff frequency
            fs: Sampling frequency
        
        Returns:
            Filtered signal (T, C)
        """
        from scipy.signal import butter, filtfilt
        
        nyquist = fs / 2.0
        normalized_cutoff = cutoff_hz / nyquist
        
        # Design filter
        b, a = butter(4, normalized_cutoff, btype='low', analog=False)
        
        # Apply filter to each channel
        filtered = np.zeros_like(signal)
        for i in range(signal.shape[1]):
            filtered[:, i] = filtfilt(b, a, signal[:, i])
        
        return filtered
    
    def load_file(self, filepath):
        """
        Load single SisFall .txt file
        
        Args:
            filepath: Path to .txt file
        
        Returns:
            data: (T, 9) physical units
            label: 0 (ADL) or 1 (Fall)
            subject: Subject ID (e.g., 'SA01')
        """
        # Extract metadata from filename
        filename = os.path.basename(filepath)
        parts = filename.replace('.txt', '').split('_')
        
        activity_code = parts[0]  # e.g., 'F05' or 'D01'
        subject = parts[1]  # e.g., 'SA01'
        
        # Label: F=Fall (1), D=ADL (0)
        label = 1 if activity_code.startswith('F') else 0
        
        # Load raw data (comma-separated, semicolon-terminated)
        try:
            # Read lines manually to handle semicolon termination
            with open(filepath, 'r') as f:
                lines = f.readlines()
            
            # Parse each line: remove semicolon, split by comma
            data_list = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # Remove semicolon if present
                if line.endswith(';'):
                    line = line[:-1]
                # Split by comma and convert to int
                values = [int(v.strip()) for v in line.split(',')]
                if len(values) == 9:
                    data_list.append(values)
            
            if len(data_list) == 0:
                return None, None, None
            
            raw_data = np.array(data_list, dtype=np.int32)
            
        except Exception as e:
            # Silent fail - too many warnings clutter output
            return None, None, None
        
        # Convert to physical units
        data = self.convert_raw_to_physical(raw_data)
        
        # Apply low-pass filter if enabled
        if self.lowpass_cutoff is not None:
            data = self.apply_lowpass_filter(data, cutoff_hz=self.lowpass_cutoff)
        
        return data, label, subject
    
    def create_windows(self, data, label):
        """
        Create sliding windows from continuous signal
        
        Args:
            data: (T, 9) signal
            label: Scalar label
        
        Returns:
            windows: (N, 9, window_size)
            labels: (N,)
        """
        T = data.shape[0]
        
        # Calculate number of windows
        num_windows = (T - self.window_size) // self.stride + 1
        
        if num_windows <= 0:
            return None, None
        
        windows = []
        labels = []
        
        for i in range(num_windows):
            start = i * self.stride
            end = start + self.window_size
            
            if end > T:
                break
            
            # Extract window and transpose to (9, window_size)
            window = data[start:end, :].T  # (9, window_size)
            windows.append(window)
            labels.append(label)
        
        return np.array(windows), np.array(labels)
    
    def load_all_data(self, subjects=None):
        """
        Load all SisFall data
        
        Args:
            subjects: List of subjects to load (None = all)
        
        Returns:
            X: (N, 9, window_size) windows
            y: (N,) labels
            subject_ids: (N,) subject per window
        """
        print("\n[Loading SisFall Dataset]")
        
        # Find all subject directories
        all_subjects = sorted([d for d in os.listdir(self.data_dir) 
                              if os.path.isdir(os.path.join(self.data_dir, d))])
        
        if subjects is not None:
            all_subjects = [s for s in all_subjects if s in subjects]
        
        print(f"  Subjects: {len(all_subjects)}")
        print(f"  {all_subjects[:10]}..." if len(all_subjects) > 10 else f"  {all_subjects}")
        
        all_windows = []
        all_labels = []
        all_subject_ids = []
        
        # Load each subject
        for subject in tqdm(all_subjects, desc="Loading"):
            subject_dir = os.path.join(self.data_dir, subject)
            
            # Find all .txt files for this subject
            txt_files = glob(os.path.join(subject_dir, '*.txt'))
            
            for filepath in txt_files:
                # Load file
                data, label, subj = self.load_file(filepath)
                
                if data is None:
                    continue
                
                # Create windows
                windows, labels = self.create_windows(data, label)
                
                if windows is None:
                    continue
                
                all_windows.append(windows)
                all_labels.append(labels)
                all_subject_ids.extend([subject] * len(labels))
        
        # Concatenate
        X = np.concatenate(all_windows, axis=0)
        y = np.concatenate(all_labels, axis=0)
        subject_ids = np.array(all_subject_ids)
        
        print(f"\n[Dataset Statistics]")
        print(f"  Total windows: {len(X):,}")
        print(f"  Shape: {X.shape}")
        print(f"  ADL (0): {(y==0).sum():,} ({(y==0).sum()/len(y)*100:.1f}%)")
        print(f"  Fall (1): {(y==1).sum():,} ({(y==1).sum()/len(y)*100:.1f}%)")
        print(f"  Subjects: {len(np.unique(subject_ids))}")
        
        return X, y, subject_ids
    
    def get_subject_split(self, seed=42):
        """
        Get subject-independent train/val/test split
        
        Returns:
            train_subjects: List of training subject IDs
            val_subjects: List of validation subject IDs
            test_subjects: List of test subject IDs
        """
        # Define all subjects
        YOUNG = [f'SA{i:02d}' for i in range(1, 24)]    # SA01-SA23
        ELDERLY = [f'SE{i:02d}' for i in range(1, 16)]  # SE01-SE15
        ALL_SUBJECTS = YOUNG + ELDERLY  # 38 total
        
        # Shuffle
        import random
        random.seed(seed)
        shuffled = ALL_SUBJECTS.copy()
        random.shuffle(shuffled)
        
        # Split: 70% train, 15% val, 15% test
        n_total = len(shuffled)
        n_train = int(n_total * 0.70)  # 27 subjects
        n_val = int(n_total * 0.15)    # 6 subjects
        
        train_subjects = shuffled[:n_train]
        val_subjects = shuffled[n_train:n_train+n_val]
        test_subjects = shuffled[n_train+n_val:]
        
        print("\n[Subject Split (Subject-Independent)]")
        print(f"  Train: {len(train_subjects)} subjects - {train_subjects[:5]}...")
        print(f"  Val:   {len(val_subjects)} subjects - {val_subjects}")
        print(f"  Test:  {len(test_subjects)} subjects - {test_subjects}")
        
        return train_subjects, val_subjects, test_subjects


def test_loader():
    """Test the SisFall loader"""
    import sys
    
    # Dataset path
    data_dir = 'C:/Users/rohit/Desktop/fall-detection-new/SisFall_dataset'
    
    if not os.path.exists(data_dir):
        print(f"❌ Dataset not found: {data_dir}")
        print(f"   Please check the path!")
        sys.exit(1)
    
    print("="*70)
    print("🧪 TESTING SISFALL LOADER")
    print("="*70)
    
    # Create loader
    loader = SisFallLoader(
        data_dir=data_dir,
        window_size=500,
        overlap=0.5,
        lowpass_cutoff=20.0
    )
    
    # Get available subjects
    available_subjects = sorted([d for d in os.listdir(data_dir) 
                                if os.path.isdir(os.path.join(data_dir, d))])
    
    print(f"\n  Available subjects in dataset: {len(available_subjects)}")
    print(f"  {available_subjects}")
    
    # Load a small subset for testing (first 3 subjects)
    print("\n" + "="*70)
    print(f"📂 LOADING TEST SUBSET ({min(3, len(available_subjects))} subjects)")
    print("="*70)
    
    test_subjects = available_subjects[:min(3, len(available_subjects))]
    X, y, subjects = loader.load_all_data(subjects=test_subjects)
    
    print("\n" + "="*70)
    print("✅ LOADER TEST COMPLETE")
    print("="*70)
    print(f"\n  Data shape: {X.shape}")
    print(f"  Labels shape: {y.shape}")
    print(f"  Subjects: {np.unique(subjects)}")
    
    # Check data ranges
    print(f"\n  ADXL Accel range: [{X[:, 0:3].min():.2f}, {X[:, 0:3].max():.2f}] g")
    print(f"  Gyro range: [{X[:, 3:6].min():.2f}, {X[:, 3:6].max():.2f}] °/s")
    print(f"  MMA Accel range: [{X[:, 6:9].min():.2f}, {X[:, 6:9].max():.2f}] g")
    
    # Sample window
    print(f"\n  Sample window (Fall): {X[y==1][0].shape}")
    print(f"  Sample window (ADL): {X[y==0][0].shape}")
    
    print("\n" + "="*70)
    print("🎯 READY FOR WEEK 1 TRAINING!")
    print("="*70)
    
    return X, y, subjects


if __name__ == '__main__':
    test_loader()

