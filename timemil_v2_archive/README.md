# TimeMIL v2 Archive

This folder contains the **TimeMIL (Time-Aware Multiple Instance Learning)** approach that achieved **94.76% test accuracy**.

## 📁 Contents

### Model Files
- `model_timemil.py` - TimeMIL architecture with Wavelet Positional Encoding
- `train_timemil.py` - Original training script (v1)
- `train_timemil_v2.py` - Improved training script (v2) - **Final version**

### Results
- `timemil_final/` - TimeMIL v1 results (90.63% val, 86.29% test on SE06)
- `timemil_v2_improved/` - TimeMIL v2 results (**94.76% test**, 94.23% val)

## 🎯 Best Performance (v2)

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **94.76%** |
| **Test AUC** | **99.20%** |
| **Test Recall** | **95.63%** |
| **Test Precision** | 91.47% |
| **Test F1** | 93.50% |

## 📊 Key Features

1. **Learnable Wavelet Positional Encoding** - Multi-scale temporal features
2. **MIL Attention Pooling** - Automatic fall moment localization
3. **8-Layer Transformer** - Deeper architecture than v1
4. **Recall-Focused Loss** - Alpha=0.7, Gamma=2.5
5. **Strong Augmentation** - 60% probability time-series augmentation

## 📝 Notes

- Trained on all 38 subjects (70/15/15 split)
- Removed SE06 holdout approach
- 150 epochs, early stopping at epoch 130
- Best model saved at epoch 100

---

**Status:** Archived - Superseded by HMC-MIL approach for 98%+ accuracy target

