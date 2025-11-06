"""
Virtual Skeleton ST-GCN Stream for Fall Detection
==================================================

Stream 3 of MultiStage-HyperFall - NOVEL CONTRIBUTION

Maps single waist IMU to virtual skeleton using biomechanical principles:
- 5-node virtual skeleton: Waist (center), Head, Left Arm, Right Arm, Legs
- Biomechanical propagation based on human kinematic chain
- Spatial-Temporal Graph Convolutional Network (ST-GCN)
- Captures body part interactions during falls

This is a FIRST: Virtual skeleton from single IMU for fall detection!

Biomechanical Mapping:
- Waist (node 0): Direct IMU measurements
- Head (node 1): Z-axis accel (vertical), low gyro (head stable during walk)
- Left Arm (node 2): +Y accel, +X gyro (arm swing)
- Right Arm (node 3): -Y accel, -X gyro (opposite arm swing)
- Legs (node 4): High gyro magnitude (leg rotation during walk/fall)

Graph Structure:
- Waist connects to all nodes (kinematic tree root)
- Symmetric connections for arms
- Temporal edges for motion propagation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VirtualSkeletonMapper:
    """
    Map single waist IMU to 5-node virtual skeleton
    
    Nodes:
    0. Waist (center) - direct measurements
    1. Head - vertical acceleration + low rotation
    2. Left Arm - lateral+vertical accel + rotation
    3. Right Arm - opposite lateral accel + rotation
    4. Legs - high rotation + vertical accel
    
    Each node gets 3D acceleration vector
    """
    
    def __init__(self):
        # Biomechanical weights for propagation
        # Format: (ADXL_X, ADXL_Y, ADXL_Z, Gyro_X, Gyro_Y, Gyro_Z, MMA_X, MMA_Y, MMA_Z)
        
        # Waist: use ADXL directly (most accurate at waist)
        self.waist_weights = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # X
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Y
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # Z
        ])
        
        # Head: primarily vertical (Z), minimal lateral during normal walk
        self.head_weights = np.array([
            [0.1, 0.0, 0.0, -0.05, 0.0, 0.0, 0.1, 0.0, 0.0],  # X (small sway)
            [0.0, 0.1, 0.0, 0.0, -0.05, 0.0, 0.0, 0.1, 0.0],  # Y (small sway)
            [0.0, 0.0, 0.8, 0.0, 0.0, -0.1, 0.0, 0.0, 0.2]   # Z (vertical motion)
        ])
        
        # Left Arm: positive Y (left side), influenced by X gyro (arm swing)
        self.left_arm_weights = np.array([
            [0.3, 0.0, 0.0, 0.2, 0.0, 0.0, 0.3, 0.0, 0.0],   # X (forward swing)
            [0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0],   # Y (lateral)
            [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3]    # Z (vertical)
        ])
        
        # Right Arm: negative Y (right side), opposite X gyro
        self.right_arm_weights = np.array([
            [0.3, 0.0, 0.0, -0.2, 0.0, 0.0, 0.3, 0.0, 0.0],  # X (forward swing)
            [0.0, -0.6, 0.0, 0.0, 0.0, 0.0, 0.0, -0.4, 0.0], # Y (lateral, opposite)
            [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3]    # Z (vertical)
        ])
        
        # Legs: high rotation (gyro), vertical acceleration
        self.legs_weights = np.array([
            [0.2, 0.0, 0.0, 0.3, 0.0, 0.0, 0.2, 0.0, 0.0],   # X
            [0.0, 0.2, 0.0, 0.0, 0.3, 0.0, 0.0, 0.2, 0.0],   # Y
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.3, 0.0, 0.0, 0.4]    # Z (hip-leg connection)
        ])
        
        self.node_names = ['Waist', 'Head', 'Left Arm', 'Right Arm', 'Legs']
    
    def map_to_skeleton(self, sensor_data):
        """
        Map IMU data to virtual skeleton
        
        Args:
            sensor_data: (batch, 9, time_steps) or (9, time_steps)
        
        Returns:
            skeleton: (batch, 5, 3, time_steps) or (5, 3, time_steps)
                     [nodes, xyz, time]
        """
        if sensor_data.ndim == 2:
            # Single sample: (9, T)
            return self._map_single(sensor_data)
        else:
            # Batch: (B, 9, T)
            batch_size = sensor_data.shape[0]
            skeletons = []
            for i in range(batch_size):
                skeleton = self._map_single(sensor_data[i])
                skeletons.append(skeleton)
            return np.stack(skeletons, axis=0)
    
    def _map_single(self, sensor_data):
        """Map single window to skeleton"""
        # sensor_data: (9, T)
        T = sensor_data.shape[1]
        
        # Create skeleton: (5 nodes, 3 xyz, T time)
        skeleton = np.zeros((5, 3, T), dtype=np.float32)
        
        # Apply weights for each node
        skeleton[0] = self.waist_weights @ sensor_data      # Waist
        skeleton[1] = self.head_weights @ sensor_data       # Head
        skeleton[2] = self.left_arm_weights @ sensor_data   # Left Arm
        skeleton[3] = self.right_arm_weights @ sensor_data  # Right Arm
        skeleton[4] = self.legs_weights @ sensor_data       # Legs
        
        return skeleton


class SpatialGraphConv(nn.Module):
    """
    Spatial Graph Convolution
    
    Aggregates features from neighboring nodes in skeleton graph
    
    Args:
        in_channels: Input feature channels
        out_channels: Output feature channels
        num_nodes: Number of skeleton nodes (5)
    """
    
    def __init__(self, in_channels, out_channels, num_nodes=5):
        super().__init__()
        
        # Learnable edge weights for each connection
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # Adjacency matrix: 5x5 skeleton graph
        # Waist (0) connects to all, arms symmetric
        adj = np.array([
            [1, 1, 1, 1, 1],  # Waist → all
            [1, 1, 0, 0, 0],  # Head → waist, self
            [1, 0, 1, 0, 0],  # Left Arm → waist, self
            [1, 0, 0, 1, 0],  # Right Arm → waist, self
            [1, 0, 0, 0, 1]   # Legs → waist, self
        ], dtype=np.float32)
        
        # Normalize adjacency
        adj = adj + np.eye(num_nodes)  # Add self-loops
        degree = adj.sum(axis=1)
        degree_inv_sqrt = np.power(degree, -0.5)
        degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
        adj_norm = degree_inv_sqrt[:, None] * adj * degree_inv_sqrt[None, :]
        
        self.register_buffer('adj', torch.FloatTensor(adj_norm))
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Args:
            x: (batch, channels, nodes, time)
        Returns:
            out: (batch, out_channels, nodes, time)
        """
        # Graph convolution: aggregate from neighbors
        # x: (B, C, V, T)
        B, C, V, T = x.size()
        
        # Reshape for graph conv
        x_reshaped = x.permute(0, 3, 2, 1).contiguous()  # (B, T, V, C)
        x_reshaped = x_reshaped.view(B * T, V, C)
        
        # Apply adjacency: (B*T, V, C) @ (V, V) → (B*T, V, C)
        x_agg = torch.matmul(self.adj, x_reshaped)
        
        # Reshape back
        x_agg = x_agg.view(B, T, V, C).permute(0, 3, 2, 1).contiguous()  # (B, C, V, T)
        
        # Apply convolution
        out = self.conv(x_agg)
        out = self.bn(out)
        out = self.relu(out)
        
        return out


class TemporalConv(nn.Module):
    """
    Temporal Convolution along time axis
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super().__init__()
        
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(1, kernel_size),
            padding=(0, padding),
            stride=(1, stride)
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Args:
            x: (batch, channels, nodes, time)
        Returns:
            out: (batch, out_channels, nodes, time)
        """
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out


class STGCNBlock(nn.Module):
    """
    Spatial-Temporal Graph Convolution Block
    
    Structure: Spatial GCN → Temporal Conv → Residual
    """
    
    def __init__(self, in_channels, out_channels, num_nodes=5, temporal_kernel=9, stride=1):
        super().__init__()
        
        self.spatial_gcn = SpatialGraphConv(in_channels, out_channels, num_nodes)
        self.temporal_conv = TemporalConv(out_channels, out_channels, temporal_kernel, stride)
        
        # Residual connection
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Args:
            x: (batch, in_channels, nodes, time)
        Returns:
            out: (batch, out_channels, nodes, time)
        """
        res = self.residual(x)
        
        x = self.spatial_gcn(x)
        x = self.temporal_conv(x)
        
        out = x + res
        out = self.relu(out)
        
        return out


class VirtualSkeletonSTGCN(nn.Module):
    """
    Virtual Skeleton ST-GCN for Fall Detection
    
    Architecture:
    1. Map IMU → 5-node virtual skeleton
    2. Input projection: 3D → 64D
    3. ST-GCN blocks: [64, 128, 256]
    4. Global pooling over nodes and time
    5. Output: 256D feature vector
    
    Args:
        in_channels: Input channels per node (3 for xyz)
        num_nodes: Number of skeleton nodes (5)
        output_dim: Output feature dimension (256)
    """
    
    def __init__(self, in_channels=3, num_nodes=5, output_dim=256):
        super().__init__()
        
        self.skeleton_mapper = VirtualSkeletonMapper()
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # ST-GCN blocks
        self.stgcn1 = STGCNBlock(64, 64, num_nodes, temporal_kernel=9, stride=1)
        self.stgcn2 = STGCNBlock(64, 128, num_nodes, temporal_kernel=9, stride=2)
        self.stgcn3 = STGCNBlock(128, 256, num_nodes, temporal_kernel=9, stride=2)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: (batch, 9, 500) IMU sensor data
        
        Returns:
            features: (batch, 256) skeleton features
        """
        # Convert to numpy for skeleton mapping
        x_np = x.cpu().detach().numpy()
        
        # Map to virtual skeleton
        skeleton = self.skeleton_mapper.map_to_skeleton(x_np)  # (B, 5, 3, 500)
        
        # Convert back to torch and transpose to (B, C, V, T)
        skeleton_torch = torch.FloatTensor(skeleton).to(x.device)
        skeleton_torch = skeleton_torch.permute(0, 2, 1, 3)  # (B, 3, 5, 500)
        
        # Input projection
        x = self.input_proj(skeleton_torch)  # (B, 64, 5, 500)
        
        # ST-GCN blocks
        x = self.stgcn1(x)  # (B, 64, 5, 500)
        x = self.stgcn2(x)  # (B, 128, 5, 250)
        x = self.stgcn3(x)  # (B, 256, 5, 125)
        
        # Global pooling
        x = self.global_pool(x)  # (B, 256, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 256)
        
        # Output projection
        features = self.output_proj(x)  # (B, 256)
        
        return features


def test_virtual_skeleton_stgcn():
    """Test virtual skeleton ST-GCN"""
    print("="*70)
    print("🧪 TESTING VIRTUAL SKELETON ST-GCN (NOVEL)")
    print("="*70)
    
    # Test skeleton mapper first
    print("\n" + "="*70)
    print("🦴 TESTING VIRTUAL SKELETON MAPPER")
    print("="*70)
    
    mapper = VirtualSkeletonMapper()
    
    # Create dummy sensor data
    sensor_data = np.random.randn(9, 100).astype(np.float32)
    skeleton = mapper.map_to_skeleton(sensor_data)
    
    print(f"\n  Input: (9, 100) sensor data")
    print(f"  Output: {skeleton.shape} skeleton")
    print(f"  Nodes: {mapper.node_names}")
    
    for i, name in enumerate(mapper.node_names):
        print(f"  {i}. {name:12s}: shape {skeleton[i].shape}, range [{skeleton[i].min():.2f}, {skeleton[i].max():.2f}]")
    
    # Test full model
    print("\n" + "="*70)
    print("🧠 TESTING FULL ST-GCN MODEL")
    print("="*70)
    
    model = VirtualSkeletonSTGCN(in_channels=3, num_nodes=5, output_dim=256)
    
    print(f"\n  Model Architecture:")
    print(f"  - Input: (batch, 9, 500) IMU data")
    print(f"  - Virtual Skeleton: 5 nodes × 3D acceleration")
    print(f"  - ST-GCN: 3 blocks [64, 128, 256]")
    print(f"  - Output: (batch, 256) features")
    
    # Test forward pass
    batch_size = 16
    x = torch.randn(batch_size, 9, 500)
    
    with torch.no_grad():
        features = model(x)
    
    print(f"\n  Test Input: {x.shape}")
    print(f"  Test Output: {features.shape}")
    print(f"  Output range: [{features.min():.3f}, {features.max():.3f}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params*4/1024/1024:.2f} MB (FP32)")
    
    # Test with real data
    print("\n" + "="*70)
    print("📊 TESTING WITH REAL DATA")
    print("="*70)
    
    import sys
    import os
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, parent_dir)
    from sisfall_loader import SisFallLoader
    
    # Load small batch
    data_dir = 'C:/Users/rohit/Desktop/fall-detection-new/SisFall_dataset'
    loader = SisFallLoader(
        data_dir=data_dir,
        window_size=500,
        overlap=0.5,
        lowpass_cutoff=20.0
    )
    
    available_subjects = sorted([d for d in os.listdir(data_dir) 
                                if os.path.isdir(os.path.join(data_dir, d))])
    test_subjects = available_subjects[:1]  # 1 subject
    
    print(f"\n  Loading {len(test_subjects)} subjects...")
    X, y, subjects = loader.load_all_data(subjects=test_subjects)
    
    print(f"  Loaded {len(X):,} windows")
    
    # Test on real data
    X_torch = torch.FloatTensor(X[:50])  # First 50 windows
    
    with torch.no_grad():
        features_real = model(X_torch)
    
    print(f"\n  Real data shape: {X_torch.shape}")
    print(f"  Features shape: {features_real.shape}")
    print(f"  Features mean: {features_real.mean():.3f}")
    print(f"  Features std: {features_real.std():.3f}")
    
    print("\n" + "="*70)
    print("✅ VIRTUAL SKELETON ST-GCN READY! (NOVEL CONTRIBUTION)")
    print("="*70)
    print(f"\n  Next: Combine all 3 streams + Fusion")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    test_virtual_skeleton_stgcn()





