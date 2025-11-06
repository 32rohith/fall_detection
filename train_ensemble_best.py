"""
ENSEMBLE TRAINING FOR MAXIMUM ACCURACY
Strategy:
1. Train 3 models with different random seeds
2. Stop early at peak validation (epoch 15-20)
3. Ensemble predictions (average probabilities)
4. Expected: 93-95% accuracy

Key improvements:
- Smaller model (less overfitting)
- Stronger regularization
- Early stopping before collapse
- Ensemble diversity from different seeds
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from data_preprocessing import SisFallPreprocessor
from model_v3_optimized import OptimizedGNNTransformer, count_parameters
from utils import (
    FocalLoss, compute_metrics, 
    plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, plot_pr_curve, plot_adjacency_matrix,
    print_classification_report, save_metrics_to_csv
)

import warnings
warnings.filterwarnings('ignore')


class AugmentedDataset(Dataset):
    """Dataset with light augmentation"""
    def __init__(self, X, y, augment=True):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.augment = augment
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx]
        
        if self.augment and torch.rand(1) > 0.6:  # 40% augmentation (lighter)
            aug_type = torch.randint(0, 2, (1,)).item()
            
            if aug_type == 0:
                # Light Gaussian noise
                x = x + torch.randn_like(x) * 0.008
            else:
                # Light magnitude scaling
                scale = 0.97 + torch.rand(1) * 0.06
                x = x * scale
        
        return x, y


class LiteGNNTransformer(nn.Module):
    """
    Lighter version of v3 model for better generalization
    ~1.5M parameters (down from 2.43M)
    """
    def __init__(self, dropout=0.5):
        super().__init__()
        
        num_nodes = 9
        num_timesteps = 500
        gnn_hidden = 80        # Reduced from 96
        transformer_dim = 160  # Reduced from 192
        num_heads = 5          # Reduced from 6
        num_layers = 4         # Reduced from 5
        
        self.num_nodes = num_nodes
        self.gnn_hidden = gnn_hidden
        self.transformer_dim = transformer_dim
        
        # Learnable adjacency
        self.adjacency = nn.Parameter(torch.randn(num_nodes, num_nodes))
        
        # Multi-scale temporal (lighter)
        self.temp_conv1_s1 = nn.Conv1d(num_nodes, 48, kernel_size=3, padding=1)
        self.temp_conv2_s1 = nn.Conv1d(48, 64, kernel_size=3, padding=1)
        
        self.temp_conv1_s2 = nn.Conv1d(num_nodes, 48, kernel_size=7, padding=3)
        self.temp_conv2_s2 = nn.Conv1d(48, 64, kernel_size=7, padding=3)
        
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.multi_scale_fusion = nn.Conv1d(128, transformer_dim, kernel_size=1)
        
        # GNN (lighter)
        self.feature_proj = nn.Linear(num_timesteps, gnn_hidden)
        self.graph_conv1 = nn.Linear(gnn_hidden, gnn_hidden)
        self.graph_conv2 = nn.Linear(gnn_hidden, gnn_hidden)
        self.spatial_proj = nn.Linear(gnn_hidden, transformer_dim)
        
        # Fusion
        self.fusion_gate = nn.Parameter(torch.tensor([0.5]))
        
        # Transformer (lighter)
        self.pos_encoding = nn.Parameter(torch.randn(1, 250, transformer_dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=512,  # Reduced from 768
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def normalize_adjacency(self):
        A = torch.sigmoid(self.adjacency)
        A = (A + A.T) / 2
        A = A + torch.eye(A.size(0), device=A.device)
        D = torch.sum(A, dim=1)
        D_inv_sqrt = torch.pow(D, -0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.0
        D_mat = torch.diag(D_inv_sqrt)
        return D_mat @ A @ D_mat
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Multi-scale temporal
        x_s1 = F.relu(self.temp_conv1_s1(x))
        x_s1 = self.pool(x_s1)
        x_s1 = F.relu(self.temp_conv2_s1(x_s1))
        
        x_s2 = F.relu(self.temp_conv1_s2(x))
        x_s2 = self.pool(x_s2)
        x_s2 = F.relu(self.temp_conv2_s2(x_s2))
        
        x_multi = torch.cat([x_s1, x_s2], dim=1)
        x_temp = self.multi_scale_fusion(x_multi)
        
        # Spatial GNN
        A_norm = self.normalize_adjacency()
        x_spatial = self.feature_proj(x)
        
        h1 = F.relu(self.graph_conv1(x_spatial))
        h1 = F.dropout(h1, p=0.3, training=self.training)
        h2 = self.graph_conv2(h1)
        
        h2 = h2.mean(dim=1)
        x_spatial = self.spatial_proj(h2)
        x_spatial = x_spatial.unsqueeze(1).expand(-1, 250, -1)
        
        # Fusion
        x_temp = x_temp.permute(0, 2, 1)
        gate = torch.sigmoid(self.fusion_gate)
        x_fused = gate * x_temp + (1 - gate) * x_spatial
        
        # Transformer
        x_fused = x_fused + self.pos_encoding
        x_out = self.transformer(x_fused)
        
        # Pooling
        x_mean = x_out.mean(dim=1)
        x_max = x_out.max(dim=1)[0]
        x_global = (x_mean + x_max) / 2
        
        # Classification
        output = self.classifier(x_global)
        return output
    
    def get_adjacency_matrix(self):
        with torch.no_grad():
            return self.normalize_adjacency().cpu().numpy()


def train_single_model(model_id, train_loader, val_loader, device, save_dir, seed):
    """Train a single model with given seed"""
    
    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    print(f"\n{'='*120}")
    print(f"TRAINING MODEL {model_id}/3 (Seed: {seed})")
    print(f"{'='*120}")
    
    # Create model
    model = LiteGNNTransformer(dropout=0.5).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # Training setup
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=5e-4)
    
    def warmup_lambda(epoch):
        return epoch / 5 if epoch <= 5 else 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)
    
    scaler = GradScaler() if device.type == 'cuda' else None
    
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    max_patience = 10
    max_epochs = 40
    
    history = {'train_acc': [], 'val_acc': []}
    
    print(f"\n{'Epoch':>5} | {'Train Acc':>9} | {'Val Acc':>9} | {'Val F1':>9}")
    print(f"{'-'*50}")
    
    for epoch in range(1, max_epochs + 1):
        # Train
        model.train()
        train_correct = 0
        train_total = 0
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            if scaler:
                with autocast():
                    output = model(data)
                loss = criterion(output.float(), target)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            preds = (output.squeeze() > 0.5).float()
            train_correct += (preds == target).sum().item()
            train_total += target.size(0)
        
        train_acc = train_correct / train_total
        
        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                preds = (output.squeeze() > 0.5).float()
                val_correct += (preds == target).sum().item()
                val_total += target.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
        
        val_acc = val_correct / val_total
        val_metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_preds))
        
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # Schedulers
        if epoch <= 5:
            warmup_scheduler.step()
        else:
            plateau_scheduler.step(1 - val_acc)
        
        print(f"{epoch:5d} | {train_acc:9.4f} | {val_acc:9.4f} | {val_metrics['f1']:9.4f}")
        
        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc
            }, os.path.join(save_dir, f'model_{model_id}_best.pth'))
            print(f"       → ✓ BEST (Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"\n       → Early stopping at epoch {epoch}")
                break
    
    print(f"\n✅ Model {model_id} complete: Best Val Acc = {best_val_acc:.4f} at Epoch {best_epoch}")
    
    # Load best model
    checkpoint = torch.load(os.path.join(save_dir, f'model_{model_id}_best.pth'))
    model.load_state_dict(checkpoint['model'])
    
    return model, best_val_acc, history


def ensemble_predict(models, loader, device):
    """Get ensemble predictions by averaging probabilities"""
    all_probs = []
    all_labels = []
    
    for model in models:
        model.eval()
        probs = []
        labels = []
        
        with torch.no_grad():
            for data, target in loader:
                data = data.to(device)
                output = model(data)
                probs.extend(output.squeeze().cpu().numpy())
                labels.extend(target.numpy())
        
        all_probs.append(np.array(probs))
        all_labels = np.array(labels)
    
    # Average probabilities
    ensemble_probs = np.mean(all_probs, axis=0)
    ensemble_preds = (ensemble_probs > 0.5).astype(int)
    
    return all_labels, ensemble_preds, ensemble_probs


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = 'results/ensemble_best'
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n{'='*120}")
    print("ENSEMBLE TRAINING FOR MAXIMUM ACCURACY")
    print(f"{'='*120}")
    print(f"Strategy: Train 3 models → Ensemble → 93-95% expected")
    print(f"Device: {device}")
    print(f"{'='*120}")
    
    # Load data
    print("\n[1/3] Loading Data (SE06 excluded)...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Exclude SE06
    se06_mask = np.array(subjects) == 'SE06'
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    print(f"Total subjects: {len(np.unique(subjects_all))} (no SE06)")
    print(f"Total samples: {len(X_all)}, Falls: {y_all.sum()}/{len(y_all)}")
    
    # Split
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    
    # Normalize
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    
    # Create datasets
    train_dataset = AugmentedDataset(X_train_norm, y_train, augment=True)
    val_dataset = AugmentedDataset(X_val_norm, y_val, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"Train: {len(train_dataset)} samples")
    print(f"Val: {len(val_dataset)} samples")
    
    # Train 3 models
    print("\n[2/3] Training 3 Models with Different Seeds...")
    models = []
    individual_accs = []
    seeds = [42, 123, 456]
    
    for i, seed in enumerate(seeds, 1):
        model, acc, history = train_single_model(i, train_loader, val_loader, device, save_dir, seed)
        models.append(model)
        individual_accs.append(acc)
    
    # Ensemble evaluation
    print(f"\n[3/3] Ensemble Evaluation...")
    print(f"\n{'='*120}")
    print("INDIVIDUAL MODEL RESULTS:")
    print(f"{'='*120}")
    for i, acc in enumerate(individual_accs, 1):
        print(f"Model {i}: {acc:.4f} ({acc*100:.2f}%)")
    print(f"Average:  {np.mean(individual_accs):.4f} ({np.mean(individual_accs)*100:.2f}%)")
    
    print(f"\n{'='*120}")
    print("ENSEMBLE RESULTS:")
    print(f"{'='*120}")
    
    val_labels, val_preds, val_probs = ensemble_predict(models, val_loader, device)
    ensemble_metrics = compute_metrics(val_labels, val_preds, val_probs)
    
    print(f"Ensemble Accuracy:    {ensemble_metrics['accuracy']:.4f} ({ensemble_metrics['accuracy']*100:.2f}%)")
    print(f"Ensemble F1:          {ensemble_metrics['f1']:.4f}")
    print(f"Ensemble Precision:   {ensemble_metrics['precision']:.4f}")
    print(f"Ensemble Recall:      {ensemble_metrics['recall']:.4f}")
    print(f"Ensemble Sensitivity: {ensemble_metrics['sensitivity']:.4f}")
    print(f"Ensemble Specificity: {ensemble_metrics['specificity']:.4f}")
    print(f"Ensemble AUC:         {ensemble_metrics['auc']:.4f}")
    
    print_classification_report(val_labels, val_preds)
    
    # Visualizations
    print("\n[Generating Visualizations]...")
    viz_dir = os.path.join(save_dir, 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    
    plot_confusion_matrix(val_labels, val_preds, os.path.join(viz_dir, 'ensemble_confusion_matrix.png'))
    plot_roc_curve(val_labels, val_probs, os.path.join(viz_dir, 'ensemble_roc_curve.png'))
    plot_pr_curve(val_labels, val_probs, os.path.join(viz_dir, 'ensemble_pr_curve.png'))
    
    print(f"✅ Visualizations saved to {viz_dir}")
    
    # Final summary
    print(f"\n{'='*120}")
    if ensemble_metrics['accuracy'] >= 0.93:
        print(f"🚀 EXCELLENT! Ensemble Acc: {ensemble_metrics['accuracy']*100:.2f}% → TARGET ACHIEVED!")
    elif ensemble_metrics['accuracy'] >= 0.90:
        print(f"✅ VERY GOOD! Ensemble Acc: {ensemble_metrics['accuracy']*100:.2f}%")
    else:
        print(f"⚠️ Ensemble Acc: {ensemble_metrics['accuracy']*100:.2f}%")
    
    print(f"\n📊 Improvement from individual:")
    print(f"   Best individual: {max(individual_accs)*100:.2f}%")
    print(f"   Ensemble:        {ensemble_metrics['accuracy']*100:.2f}%")
    print(f"   Gain:            +{(ensemble_metrics['accuracy'] - max(individual_accs))*100:.2f}%")
    print(f"{'='*120}\n")


if __name__ == '__main__':
    main()
