# HMC-MIL: Hierarchical Multi-Scale Contrastive MIL

**Target: 98%+ Accuracy on SisFall Dataset**

This folder contains the **HMC-MIL (Hierarchical Multi-Scale Contrastive Multiple Instance Learning)** approach - a unified framework designed to achieve 98%+ accuracy.

## 🎯 Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│ STAGE 1: Multi-Scale Feature Extraction                │
│ ├─ Fine Scale:   token_size=15 (fast movements)        │
│ ├─ Medium Scale: token_size=25 (transitions)           │
│ └─ Coarse Scale: token_size=40 (slow patterns)         │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 2: Hierarchical Transformer Processing           │
│ ├─ Per-Scale Transformers (intra-scale attention)      │
│ └─ Cross-Scale Fusion (inter-scale attention)          │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 3: Hierarchical MIL Aggregation                  │
│ ├─ Token-level MIL (per scale)                         │
│ ├─ Scale-level MIL (across scales)                     │
│ └─ Global MIL pooling                                  │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 4: Contrastive + Classification                  │
│ Loss = 0.7×Focal + 0.3×SupCon                         │
└─────────────────────────────────────────────────────────┘
```

## 🔬 Novel Contributions

1. ✅ **Hierarchical Multi-Scale MIL** - First application to fall detection
2. ✅ **Cross-Scale Fusion Transformer** - Inter-scale attention mechanism
3. ✅ **Supervised Contrastive Learning with MIL** - Better fall/ADL separation
4. ✅ **Multi-Level Attention Aggregation** - Token → Scale → Global hierarchy

## 📁 Files

- `model_hmcmil.py` - HMC-MIL architecture
- `train_hmcmil.py` - Training script with SupCon loss
- `results/` - Training results and visualizations

## 📊 Expected Performance

| Component | Contribution | Cumulative |
|-----------|-------------|------------|
| Baseline (TimeMIL v2) | - | 94.76% |
| + Multi-Scale | +1.5% | 96.26% |
| + Hierarchical MIL | +0.8% | 97.06% |
| + Cross-Scale Fusion | +0.7% | 97.76% |
| + SupCon Loss | +0.5% | **98.26%** |

## 🚀 Training

```bash
python hmcmil_approach/train_hmcmil.py
```

**Training Time:** ~7 hours (100 epochs)

---

**Status:** In Development

