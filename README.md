# 🧠 GNN-Transformer Fall Detection (SisFall Dataset)

## **Novel Architecture: Graph Neural Network + Transformer Hybrid**

This project implements a **first-of-its-kind** GNN-Transformer hybrid model for fall detection using the SisFall dataset, combining:
1. **Graph Neural Network (GNN)** - Models spatial relationships between 9 sensor axes
2. **Transformer Encoder** - Captures temporal dynamics in time-series data
3. **Learnable Adjacency Matrix** - Discovers inter-sensor correlations (interpretable!)

---

## **📁 Project Structure**

```
fall-detection-new/
├── SisFall_dataset/          # Raw .txt files
├── data_preprocessing.py     # Data loading, windowing, balancing, splitting
├── model.py                  # GNN-Transformer architecture
├── utils.py                  # Focal Loss, metrics, visualizations
├── train.py                  # Training script (AMP enabled)
├── requirements.txt          # Dependencies
└── results/                  # Training outputs
    └── gnn_transformer_phase1/
        ├── best_model.pth
        ├── training_history.csv
        └── visualizations/
            ├── training_curves.png
            ├── confusion_matrix.png
            ├── roc_curve.png
            ├── pr_curve.png
            └── adjacency_matrix.png  # 🔥 Learned sensor relationships!
```

---

## **🔧 Architecture Details**

### **Input**: `(batch, 9 sensors, 500 timesteps)`

### **Processing Pipeline**:

1. **Per-Timestep GNN** (Spatial)
   - Each of 500 timesteps processed as a 9-node graph
   - Learnable adjacency matrix (9×9) discovers sensor correlations
   - 2-layer Graph Convolution: `(batch*500, 9, 1) → (batch*500, 9, 64)`
   - Aggregate across sensors: `(batch, 500, 64)`

2. **Temporal CNN** (Temporal)
   - 1D convolutions on time axis: `(batch, 9, 500) → (batch, 128, 250)`
   - Max pooling to reduce timesteps

3. **Fusion**
   - Project spatial features: `(batch, 64, 250) → (batch, 128, 250)`
   - Residual connection: `spatial + temporal`

4. **Transformer Encoder**
   - Positional encoding + 4-layer multi-head attention
   - Sequence length: 250, Hidden dim: 128

5. **Classification**
   - Global average pooling → FC layers → Sigmoid
   - Output: `(batch, 1)` probability

### **Model Size**: ~1.3M parameters (lightweight!)

---

## **🚀 Quick Start**

### **1. Install Dependencies**
```bash
pip install -r requirements.txt
```

### **2. Verify Data Structure**
Ensure `SisFall_dataset/` contains subject folders (SA01-SA23, SE01-SE15) with .txt files.

### **3. Run Training (Phase 1)**
```bash
python train.py
```

**Expected Output**:
- Real-time metrics per epoch (Acc, Precision, Recall, F1, Specificity, Sensitivity, AUC)
- Best model saved to `results/gnn_transformer_phase1/best_model.pth`
- All visualizations generated at the end

---

## **📊 Key Features**

### **Data Preprocessing**
- ✅ Bit-to-physical unit conversion (ADXL345, ITG3200, MMA8451Q)
- ✅ Sliding windows: 500 samples, 50% overlap
- ✅ Balanced dataset: Max 800 ADL windows per subject, ALL falls kept
- ✅ Subject-stratified split (no leakage)
- ✅ **SE06 excluded** (reserved for Phase 3 elderly test)

### **Training**
- ✅ **Focal Loss** (α=0.6, γ=2.0) for class imbalance
- ✅ **AdamW optimizer** (lr=3e-4→1e-4 with 5-epoch warmup)
- ✅ **AMP (Automatic Mixed Precision)** for 2x faster training
- ✅ Gradient clipping (max_norm=1.0)
- ✅ Early stopping (patience=10)

### **Metrics Printed Per Epoch**
- Accuracy, Precision, Recall, F1 Score
- Specificity, Sensitivity, AUC
- Both train and validation sets

### **Visualizations (Generated at End)**
- Training curves (loss, accuracy, F1, AUC)
- Confusion matrix
- ROC curve
- Precision-Recall curve
- **Adjacency matrix heatmap** (shows which sensors interact most!)

---

## **🎯 Phase 1 Target: >97% Validation Accuracy**

### **Current Dataset Split**:
- **Train**: ~30 subjects (excluding SE06)
- **Validation**: ~4 subjects
- **Test**: ~3 subjects
- **SE06**: Held out for Phase 3 (elderly with falls)

### **Expected Performance**:
- Validation Accuracy: **>97%**
- Validation F1: **>0.90**
- Training Speed: ~60-90s per epoch (with AMP on CUDA)

---

## **🔬 Novel Contributions for Publication**

1. **First GNN-Transformer hybrid for SisFall** (unprecedented approach)
2. **Learnable sensor adjacency matrix** (interpretable - shows acc-gyro correlations)
3. **Spatio-temporal modeling** (GNN for space, Transformer for time)
4. **Lightweight architecture** (~1.3M params vs. FIBiLS 3.1M)
5. **Subject-independent evaluation** with elderly-specific test set

---

## **📈 Next Steps (After Phase 1)**

### **Phase 2: LOSO (Leave-One-Subject-Out)**
- 37-fold cross-validation (excluding SE06)
- Target: **>98% overall accuracy**

### **Phase 3: SE06 Final Test**
- Test on held-out elderly subject with falls
- Target: **>96% accuracy**

---

## **🔍 Key Insights from Learned Adjacency Matrix**

After training, inspect `visualizations/adjacency_matrix.png` to see:
- **Which sensor pairs are most correlated** (e.g., ADXL_X ↔ ITG_X)
- **Cross-sensor relationships** (accelerometer-gyroscope fusion)
- **Interpretability**: High weights indicate strong dependencies

---

## **📝 Citation**

If you use this code, please cite:
```
@article{gnn_transformer_fall_detection,
  title={Graph Neural Network-Transformer Hybrid for Fall Detection},
  author={Your Name},
  journal={TBD},
  year={2025}
}
```

---

## **🛠️ Troubleshooting**

### **Issue: Training slow**
- Ensure CUDA is enabled (`torch.cuda.is_available()`)
- Check AMP is working (should see "AMP: Enabled" in logs)

### **Issue: Low accuracy**
- Check data loading: Verify shapes are `(batch, 9, 500)`
- Check adjacency matrix: If all weights ~0.5, increase GNN layers
- Try increasing Transformer layers (4→6)

### **Issue: Out of memory**
- Reduce batch size: `64 → 32`
- Reduce num_timesteps after pooling: `250 → 125`

---

## **📧 Contact**

For questions or collaborations, reach out via GitHub issues.

---

**Built with ❤️ using PyTorch 2.0+ and Graph Neural Networks**









