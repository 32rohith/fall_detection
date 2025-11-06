"""
SisFall Dataset Preprocessing for GNN-Transformer
- Bit-to-physical unit conversion
- Sliding window generation (500 samples, 50% overlap)
- Dataset balancing (max 800 ADL per subject)
- Subject-stratified split (excluding SE06 for final test)
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pickle


class SisFallPreprocessor:
    def __init__(self, data_dir='SisFall_dataset', window_size=500, overlap=0.5, max_adl_per_subject=800):
        """
        Args:
            data_dir: Path to SisFall dataset
            window_size: 500 samples = 2.5s at 200Hz
            overlap: 0.5 = 50% overlap (stride=250)
            max_adl_per_subject: Max ADL windows per subject (800 for balance)
        """
        self.data_dir = data_dir
        self.window_size = window_size
        self.stride = int(window_size * (1 - overlap))
        self.max_adl_per_subject = max_adl_per_subject
        
        # Conversion factors (bits → physical units)
        self.adxl345_scale = (2 * 16) / (2 ** 13)  # ±16g, 13-bit
        self.itg3200_scale = (2 * 2000) / (2 ** 16)  # ±2000°/s, 16-bit
        self.mma8451q_scale = (2 * 8) / (2 ** 14)  # ±8g, 14-bit
        
        print(f"[Preprocessor] Window: {window_size}, Stride: {self.stride}, Overlap: {overlap*100}%")
    
    def convert_bits_to_physical_units(self, data):
        """
        Convert raw bit values to physical units (g for acc, °/s for gyro)
        
        Args:
            data: (N, 9) numpy array from .txt file
        
        Returns:
            converted: (N, 9) array in physical units
        """
        converted = data.copy()
        
        # ADXL345 (columns 0-2): Acceleration in g
        converted[:, 0:3] *= self.adxl345_scale
        
        # ITG3200 (columns 3-5): Angular velocity in °/s
        converted[:, 3:6] *= self.itg3200_scale
        
        # MMA8451Q (columns 6-8): Acceleration in g
        converted[:, 6:9] *= self.mma8451q_scale
        
        return converted
    
    def load_file(self, filepath):
        """Load and convert a single .txt file"""
        try:
            # Read file (handle semicolons)
            with open(filepath, 'r') as f:
                lines = f.readlines()
            
            data_rows = []
            for line in lines:
                line = line.strip().replace(';', '')
                if not line:
                    continue
                values = [float(x.strip()) for x in line.split(',')]
                if len(values) == 9:
                    data_rows.append(values)
            
            data = np.array(data_rows, dtype=np.float32)
            
            # Convert to physical units
            data = self.convert_bits_to_physical_units(data)
            
            return data
        
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None
    
    def create_sliding_windows(self, data):
        """
        Create sliding windows from continuous data
        
        Args:
            data: (N, 9) array
        
        Returns:
            windows: (num_windows, 9, window_size) array
        """
        if len(data) < self.window_size:
            return np.array([])
        
        windows = []
        for i in range(0, len(data) - self.window_size + 1, self.stride):
            window = data[i:i + self.window_size]
            # Shape: (500, 9) → transpose to (9, 500)
            windows.append(window.T)
        
        return np.array(windows)
    
    def load_all_data(self):
        """
        Load all SisFall data with sliding windows
        
        Returns:
            windows: List of dicts with 'data', 'label', 'subject', 'activity'
        """
        all_windows = []
        
        subjects = sorted([d for d in os.listdir(self.data_dir) 
                          if os.path.isdir(os.path.join(self.data_dir, d)) 
                          and (d.startswith('SA') or d.startswith('SE'))])
        
        print(f"\n[DataLoader] Found {len(subjects)} subjects: {subjects}")
        
        for subject in tqdm(subjects, desc="Loading subjects"):
            subject_path = os.path.join(self.data_dir, subject)
            
            for filename in os.listdir(subject_path):
                if not filename.endswith('.txt'):
                    continue
                
                filepath = os.path.join(subject_path, filename)
                
                # Parse activity (D01-D19 = ADL, F01-F15 = Fall)
                activity = filename.split('_')[0]
                label = 0 if activity.startswith('D') else 1
                
                # Load and window
                data = self.load_file(filepath)
                if data is None:
                    continue
                
                windows = self.create_sliding_windows(data)
                
                for window in windows:
                    all_windows.append({
                        'data': window,
                        'label': label,
                        'subject': subject,
                        'activity': activity
                    })
        
        print(f"\n[DataLoader] Total windows: {len(all_windows)}")
        
        # Convert to arrays
        X = np.array([w['data'] for w in all_windows])
        y = np.array([w['label'] for w in all_windows])
        subjects = np.array([w['subject'] for w in all_windows])
        
        n_falls = np.sum(y == 1)
        n_adls = np.sum(y == 0)
        print(f"  Falls: {n_falls}, ADLs: {n_adls}, Ratio: {n_falls/n_adls:.3f}")
        
        return X, y, subjects
    
    def balance_dataset(self, X, y, subjects):
        """
        Balance dataset by limiting ADL windows per subject
        Keep ALL fall windows
        
        Args:
            X, y, subjects: Arrays from load_all_data()
        
        Returns:
            Balanced X, y, subjects
        """
        unique_subjects = np.unique(subjects)
        balanced_indices = []
        
        for subject in unique_subjects:
            subj_mask = subjects == subject
            subj_falls = np.where(subj_mask & (y == 1))[0]
            subj_adls = np.where(subj_mask & (y == 0))[0]
            
            # Keep ALL falls
            balanced_indices.extend(subj_falls)
            
            # Sample UP TO max_adl_per_subject ADLs
            if len(subj_adls) > self.max_adl_per_subject:
                sampled_adls = np.random.choice(subj_adls, self.max_adl_per_subject, replace=False)
            else:
                sampled_adls = subj_adls
            
            balanced_indices.extend(sampled_adls)
        
        balanced_indices = np.array(balanced_indices)
        
        X_balanced = X[balanced_indices]
        y_balanced = y[balanced_indices]
        subjects_balanced = subjects[balanced_indices]
        
        n_falls = np.sum(y_balanced == 1)
        n_adls = np.sum(y_balanced == 0)
        print(f"\n[Balanced] Falls: {n_falls}, ADLs: {n_adls}, Ratio: {n_falls/n_adls:.3f}")
        
        return X_balanced, y_balanced, subjects_balanced
    
    def subject_stratified_split(self, X, y, subjects, val_size=0.15, test_size=0.15):
        """
        Split data by subject (no subject leakage)
        SE06 is excluded and reserved for final Phase 3 test
        
        Args:
            X, y, subjects: Balanced data
            val_size: Validation fraction (of remaining 37 subjects)
            test_size: Test fraction (of remaining 37 subjects)
        
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        # Exclude SE06 completely
        se06_mask = subjects == 'SE06'
        
        if np.any(se06_mask):
            print(f"\n[Split] Excluding SE06 ({np.sum(se06_mask)} windows) for Phase 3 test")
            X = X[~se06_mask]
            y = y[~se06_mask]
            subjects = subjects[~se06_mask]
        
        # Split remaining 37 subjects
        unique_subjects = np.unique(subjects)
        n_subjects = len(unique_subjects)
        
        print(f"[Split] Splitting {n_subjects} subjects (train/val/test)")
        
        # First split: Train vs (Val+Test)
        gss1 = GroupShuffleSplit(n_splits=1, test_size=val_size + test_size, random_state=42)
        train_idx, temp_idx = next(gss1.split(X, y, groups=subjects))
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_temp, y_temp = X[temp_idx], y[temp_idx]
        subjects_train = subjects[train_idx]
        subjects_temp = subjects[temp_idx]
        
        # Second split: Val vs Test
        relative_test_size = test_size / (val_size + test_size)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=relative_test_size, random_state=42)
        val_idx, test_idx = next(gss2.split(X_temp, y_temp, groups=subjects_temp))
        
        X_val, y_val = X_temp[val_idx], y_temp[val_idx]
        X_test, y_test = X_temp[test_idx], y_temp[test_idx]
        
        train_subjects = np.unique(subjects_train)
        val_subjects = np.unique(subjects_temp[val_idx])
        test_subjects = np.unique(subjects_temp[test_idx])
        
        print(f"  Train: {len(train_subjects)} subjects - {list(train_subjects)}")
        print(f"  Val: {len(val_subjects)} subjects - {list(val_subjects)}")
        print(f"  Test: {len(test_subjects)} subjects - {list(test_subjects)}")
        
        print(f"\n[Data Shapes]")
        print(f"  Train: {X_train.shape}, Falls: {np.sum(y_train==1)}/{len(y_train)}")
        print(f"  Val: {X_val.shape}, Falls: {np.sum(y_val==1)}/{len(y_val)}")
        print(f"  Test: {X_test.shape}, Falls: {np.sum(y_test==1)}/{len(y_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def normalize_data(self, X_train, X_val, X_test):
        """
        Normalize using StandardScaler (per-channel)
        Fit on train, transform val/test
        """
        print("\n[Normalizing] Per-channel StandardScaler...")
        
        # Flatten to (num_samples * 9, 500) for per-channel normalization
        n_train = X_train.shape[0]
        n_val = X_val.shape[0]
        n_test = X_test.shape[0]
        
        X_train_flat = X_train.reshape(-1, self.window_size)
        X_val_flat = X_val.reshape(-1, self.window_size)
        X_test_flat = X_test.reshape(-1, self.window_size)
        
        scaler = StandardScaler()
        X_train_flat = scaler.fit_transform(X_train_flat)
        X_val_flat = scaler.transform(X_val_flat)
        X_test_flat = scaler.transform(X_test_flat)
        
        # Reshape back
        X_train = X_train_flat.reshape(n_train, 9, self.window_size)
        X_val = X_val_flat.reshape(n_val, 9, self.window_size)
        X_test = X_test_flat.reshape(n_test, 9, self.window_size)
        
        return X_train, X_val, X_test


if __name__ == '__main__':
    # Test preprocessing pipeline
    preprocessor = SisFallPreprocessor(data_dir='SisFall_dataset', max_adl_per_subject=800)
    
    # Load all data
    X, y, subjects = preprocessor.load_all_data()
    
    # Balance dataset
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Split (excluding SE06)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.subject_stratified_split(X, y, subjects)
    
    # Normalize
    X_train, X_val, X_test = preprocessor.normalize_data(X_train, X_val, X_test)
    
    print("\n✅ Preprocessing pipeline test complete!")
    print(f"   Train shape: {X_train.shape}")
    print(f"   Val shape: {X_val.shape}")
    print(f"   Test shape: {X_test.shape}")
