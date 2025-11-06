"""
ENSEMBLE TRAINING v6 - Maximum Accuracy Strategy

Train multiple models with different:
- Random seeds
- Slight architecture variations
- Different dropout rates

Then average predictions for final boost (typically +1-3%)
Target: 96%+ accuracy
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from tqdm import tqdm
import pickle

from data_preprocessing import SisFallPreprocessor
from model_v6_ultrapro import UltraProGNNTransformer, count_parameters
from data_augmentation import TestTimeAugmentation
from train_ultrapro_v6 import FocalLossWithSmoothing, UltraProTrainer, AugmentedDataset
from utils import compute_metrics, print_classification_report

import warnings
warnings.filterwarnings('ignore')


class EnsembleTrainer:
    """Train multiple models and ensemble predictions"""
    
    def __init__(self, n_models=3, base_save_dir='results/ensemble_v6'):
        self.n_models = n_models
        self.base_save_dir = base_save_dir
        self.models = []
        self.model_configs = []
        
        os.makedirs(base_save_dir, exist_ok=True)
    
    def create_model_configs(self):
        """Create slightly different configs for diversity"""
        configs = []
        
        # Model 1: Slightly smaller, more regularization
        configs.append({
            'gnn_hidden': 96,
            'transformer_dim': 224,
            'num_heads': 8,
            'num_layers': 6,
            'dropout': 0.35,
            'drop_path': 0.15,
            'lr': 2e-4,
            'weight_decay': 2.5e-4
        })
        
        # Model 2: Baseline config
        configs.append({
            'gnn_hidden': 128,
            'transformer_dim': 256,
            'num_heads': 8,
            'num_layers': 6,
            'dropout': 0.3,
            'drop_path': 0.1,
            'lr': 2e-4,
            'weight_decay': 2e-4
        })
        
        # Model 3: Larger, less regularization
        configs.append({
            'gnn_hidden': 144,
            'transformer_dim': 288,
            'num_heads': 8,
            'num_layers': 6,
            'dropout': 0.25,
            'drop_path': 0.08,
            'lr': 1.5e-4,
            'weight_decay': 1.5e-4
        })
        
        return configs[:self.n_models]
    
    def train_single_model(self, model_id, config, train_loader, val_loader, test_loader, device, seed):
        """Train a single model with given config"""
        print(f"\n{'='*160}")
        print(f"TRAINING MODEL {model_id+1}/{self.n_models} (Seed: {seed})")
        print(f"Config: {config}")
        print(f"{'='*160}")
        
        # Set seed for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # Create model
        model = UltraProGNNTransformer(
            num_nodes=9,
            num_timesteps=500,
            gnn_hidden=config['gnn_hidden'],
            transformer_dim=config['transformer_dim'],
            num_heads=config['num_heads'],
            num_layers=config['num_layers'],
            dropout=config['dropout'],
            drop_path=config['drop_path']
        ).to(device)
        
        n_params = count_parameters(model)
        print(f"Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
        
        # Setup training
        criterion = FocalLossWithSmoothing(alpha=0.6, gamma=2.0, smoothing=0.1)
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay'],
            betas=(0.9, 0.999)
        )
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
        
        # Train
        save_dir = os.path.join(self.base_save_dir, f'model_{model_id+1}')
        trainer = UltraProTrainer(
            model, train_loader, val_loader, test_loader,
            criterion, optimizer, scheduler,
            device, save_dir, epochs=120, patience=20, grad_clip=0.5,
            use_swa=True, grad_accum_steps=2
        )
        
        best_acc = trainer.train()
        
        # Evaluate
        test_acc = trainer.evaluate_final(use_swa=True, use_tta=False)
        
        print(f"\nModel {model_id+1} Results:")
        print(f"  Best Val Acc: {best_acc:.4f}")
        print(f"  Test Acc: {test_acc:.4f}")
        
        # Load best model
        if trainer.swa is not None and trainer.swa.swa_model is not None:
            final_model = trainer.swa.swa_model
        else:
            checkpoint = torch.load(os.path.join(save_dir, 'best_model_v6.pth'))
            model.load_state_dict(checkpoint['model'])
            final_model = model
        
        return final_model, test_acc
    
    def ensemble_predict(self, models, loader, device, use_tta=True):
        """Make ensemble predictions by averaging"""
        print("\n[Ensemble Prediction]")
        
        tta = TestTimeAugmentation(n_augmentations=5) if use_tta else None
        all_labels = []
        all_ensemble_probs = []
        
        # Set all models to eval
        for model in models:
            model.eval()
        
        with torch.no_grad():
            for data, target in tqdm(loader, desc="Predicting"):
                data = data.to(device)
                all_labels.extend(target.numpy())
                
                batch_size = data.size(0)
                batch_probs = []
                
                for model in models:
                    if use_tta:
                        # TTA for each model
                        model_batch_probs = []
                        for i in range(batch_size):
                            sample = data[i].cpu().numpy()
                            tta_versions = tta(sample)
                            
                            sample_probs = []
                            for version in tta_versions:
                                version_tensor = torch.FloatTensor(version).unsqueeze(0).to(device)
                                output = model(version_tensor)
                                sample_probs.append(output.squeeze().item())
                            
                            model_batch_probs.append(np.mean(sample_probs))
                        
                        batch_probs.append(model_batch_probs)
                    else:
                        output = model(data)
                        batch_probs.append(output.squeeze().cpu().numpy())
                
                # Average across models
                ensemble_probs = np.mean(batch_probs, axis=0)
                all_ensemble_probs.extend(ensemble_probs)
        
        all_labels = np.array(all_labels)
        all_ensemble_probs = np.array(all_ensemble_probs)
        all_ensemble_preds = (all_ensemble_probs > 0.5).astype(int)
        
        return all_labels, all_ensemble_preds, all_ensemble_probs
    
    def train_ensemble(self, train_loader, val_loader, test_loader, device):
        """Train all models in ensemble"""
        print(f"\n{'='*160}")
        print(f"ENSEMBLE TRAINING: {self.n_models} MODELS")
        print(f"{'='*160}\n")
        
        self.model_configs = self.create_model_configs()
        individual_accs = []
        
        # Train each model
        for i in range(self.n_models):
            seed = 42 + i * 100
            model, test_acc = self.train_single_model(
                i, self.model_configs[i],
                train_loader, val_loader, test_loader,
                device, seed
            )
            self.models.append(model)
            individual_accs.append(test_acc)
        
        # Ensemble evaluation
        print(f"\n{'='*160}")
        print("ENSEMBLE EVALUATION (Averaging predictions)")
        print(f"{'='*160}")
        
        print("\n[Individual Model Accuracies]")
        for i, acc in enumerate(individual_accs):
            print(f"  Model {i+1}: {acc:.4f}")
        print(f"  Average: {np.mean(individual_accs):.4f}")
        
        # Ensemble prediction on test set
        print("\n[Ensemble Prediction on SE06 Test Set]")
        test_y_true, test_y_pred, test_y_prob = self.ensemble_predict(
            self.models, test_loader, device, use_tta=True
        )
        
        metrics = compute_metrics(test_y_true, test_y_pred, test_y_prob)
        
        print(f"\n[Ensemble Results]")
        print(f"  Accuracy:    {metrics['accuracy']:.4f}")
        print(f"  Precision:   {metrics['precision']:.4f}")
        print(f"  Recall:      {metrics['recall']:.4f}")
        print(f"  F1 Score:    {metrics['f1']:.4f}")
        print(f"  Specificity: {metrics['specificity']:.4f}")
        print(f"  Sensitivity: {metrics['sensitivity']:.4f}")
        print(f"  AUC:         {metrics['auc']:.4f}")
        
        print_classification_report(test_y_true, test_y_pred)
        
        # Save ensemble
        ensemble_data = {
            'models': [model.state_dict() for model in self.models],
            'configs': self.model_configs,
            'individual_accs': individual_accs,
            'ensemble_acc': metrics['accuracy']
        }
        torch.save(ensemble_data, os.path.join(self.base_save_dir, 'ensemble_models.pth'))
        
        print(f"\n✅ Ensemble saved to: {self.base_save_dir}")
        
        # Final comparison
        print(f"\n{'='*160}")
        print("FINAL COMPARISON")
        print(f"{'='*160}")
        print(f"  Best Individual Model: {max(individual_accs):.4f}")
        print(f"  Ensemble (Average):    {metrics['accuracy']:.4f}")
        print(f"  Improvement:           {(metrics['accuracy'] - max(individual_accs)):.4f} ({(metrics['accuracy'] - max(individual_accs))*100:.2f}%)")
        
        if metrics['accuracy'] >= 0.95:
            print(f"\n🎉 EXCELLENT! Ensemble Acc: {metrics['accuracy']:.2%} → TARGET ACHIEVED!")
        elif metrics['accuracy'] >= 0.93:
            print(f"\n✅ VERY GOOD! Ensemble Acc: {metrics['accuracy']:.2%}")
        
        print(f"{'='*160}\n")
        
        return metrics['accuracy']


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n[Device] {device}")
    
    # === 1. LOAD ALL DATA ===
    print("\n[1/3] Loading ALL 37 Subjects...")
    preprocessor = SisFallPreprocessor(
        data_dir='SisFall_dataset',
        window_size=500,
        overlap=0.5,
        max_adl_per_subject=800
    )
    
    X, y, subjects = preprocessor.load_all_data()
    X, y, subjects = preprocessor.balance_dataset(X, y, subjects)
    
    # Extract SE06 for final test
    se06_mask = np.array(subjects) == 'SE06'
    X_se06 = X[se06_mask]
    y_se06 = y[se06_mask]
    
    # Remaining 37 subjects
    X_all = X[~se06_mask]
    y_all = y[~se06_mask]
    subjects_all = np.array(subjects)[~se06_mask]
    
    # Split 37 subjects: 33 train, 4 val
    from sklearn.model_selection import GroupShuffleSplit
    splitter = GroupShuffleSplit(n_splits=1, test_size=4, random_state=42)
    train_idx, val_idx = next(splitter.split(X_all, y_all, subjects_all))
    
    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    X_val = X_all[val_idx]
    y_val = y_all[val_idx]
    
    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_se06_flat = X_se06.reshape(X_se06.shape[0], -1)
    
    X_train_norm = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    X_se06_norm = scaler.transform(X_se06_flat).reshape(X_se06.shape)
    
    print(f"\n[Data Shapes]")
    print(f"  Train: {X_train_norm.shape}, Falls: {y_train.sum()}/{len(y_train)}")
    print(f"  Val: {X_val_norm.shape}, Falls: {y_val.sum()}/{len(y_val)}")
    print(f"  SE06 Test: {X_se06_norm.shape}, Falls: {y_se06.sum()}/{len(y_se06)}")
    
    # === 2. CREATE DATALOADERS ===
    print(f"\n[2/3] Creating DataLoaders...")
    
    train_dataset = AugmentedDataset(X_train_norm, y_train, augment=True, aug_prob=0.5)
    val_dataset = AugmentedDataset(X_val_norm, y_val, augment=False)
    test_dataset = AugmentedDataset(X_se06_norm, y_se06, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    
    # === 3. TRAIN ENSEMBLE ===
    print(f"\n[3/3] Training Ensemble...")
    ensemble_trainer = EnsembleTrainer(n_models=3, base_save_dir='results/ensemble_v6_final')
    final_acc = ensemble_trainer.train_ensemble(train_loader, val_loader, test_loader, device)


if __name__ == '__main__':
    main()

