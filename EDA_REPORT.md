# 🔬 Nakba Image Classification - Professional EDA Report

**Competition**: Nakba-NLP 2026 Workshop @ LREC 2026  
**Task**: Binary Classification - Destroyed/Damaged Infrastructure vs Intact  
**Generated**: 2026-02-06

---

## 📊 Dataset Overview

| Metric | Train | Validation | Total |
|--------|-------|------------|-------|
| **Samples** | 1,400 | 199 | 1,599 |
| **Split Ratio** | 87.6% | 12.4% | 100% |

### Class Distribution

| Class | Train | Train % | Val | Val % |
|-------|-------|---------|-----|-------|
| **not_destruction** | 906 | 64.7% | 129 | 64.8% |
| **destruction** | 494 | 35.3% | 70 | 35.2% |
| **Imbalance Ratio** | **1.83:1** | | **1.84:1** | |

> ✅ **Good**: Train/Val distributions are consistent (~65%/35%)

![Class Distribution](./EDA_Results/class_distribution.png)

---

## 🖼️ Image Properties

| Property | Min | Max | Mean |
|----------|-----|-----|------|
| **Width** | 352 px | 2048 px | ~952 px |
| **Height** | 243 px | 2294 px | ~1253 px |
| **Aspect Ratio** | ~0.3 | ~3.0 | ~0.8 |
| **File Size** | ~10 KB | ~1.2 MB | ~170 KB |

![Image Dimensions](./EDA_Results/image_dimensions.png)

---

## ⚠️ Key Findings & Risks

### 1. 🔴 HIGH: Small Dataset (1,599 images)
- **Risk**: High overfitting potential
- **Solutions**:
  - ✓ Transfer learning (pretrained ImageNet models)
  - ✓ Heavy data augmentation
  - ✓ Mixup/Cutmix regularization
  - ✓ 5-fold Cross-Validation
  - ✓ Dropout + Weight decay

### 2. 🟡 MEDIUM: Class Imbalance (1.83:1)
- **Risk**: Model may bias toward majority class
- **Solutions**:
  - ✓ Class-weighted loss function
  - ✓ Focal Loss
  - ✓ Oversampling minority class
  - ✓ Evaluate with F1-Score, not Accuracy

### 3. ⚠️ WARNING: Potential Data Leakage
- **Finding**: 118 authors appear in BOTH train and val sets
- **Risk**: Inflated validation scores
- **Solutions**:
  - ✓ Author-stratified splitting
  - ✓ Test performance by author
  - ✓ Re-split by author for rigorous eval

![Author Analysis](./EDA_Results/author_analysis.png)

### 4. 🟡 MEDIUM: Variable Image Sizes
- **Finding**: Large variance (352-2048 x 243-2294)
- **Solutions**:
  - ✓ Resize to standard size (224, 384, 512)
  - ✓ Test center crop vs resize vs padding
  - ✓ Progressive resizing strategy

---

## 🎯 Modeling Recommendations

### Quick Baseline (0.5 day)
```python
Model: ResNet50/EfficientNet-B0 (ImageNet pretrained)
Augmentations: RandomHorizontalFlip, Normalize
Optimizer: Adam, lr=1e-4, cosine scheduler
Expected: ~80% accuracy
```

### Strong Baseline (1-2 days)
```python
Model: EfficientNet-B4 / ConvNeXt-Base
Augmentations: RandAugment, Mixup, Cutmix
Loss: Focal Loss / Class-weighted CE
Optimizer: AdamW, lr=3e-4, weight_decay=0.01
Expected: ~85-88% accuracy
```

### Competition Solution (3-5 days)
```python
Models: Ensemble (EfficientNetV2-L + ConvNeXt-L + ViT-L + Swin-L)
Training: 5-Fold Stratified CV
Strategy: Progressive resizing (224→384→512)
Inference: Test Time Augmentation (TTA)
Ensemble: Stacking/Blending
Expected: ~90%+ accuracy
```

---

## 📌 Key Hyperparameters to Tune

| Parameter | Range |
|-----------|-------|
| Image size | 224, 384, 512 |
| Batch size | 8, 16, 32 |
| Learning rate | 1e-4 to 5e-5 |
| Weight decay | 1e-4 to 1e-2 |
| Dropout | 0.2 to 0.5 |
| Mixup alpha | 0.2 to 0.4 |

---

## 📈 Evaluation Metrics

| Priority | Metric | Notes |
|----------|--------|-------|
| 🥇 Primary | **F1-Score (macro)** | Handles class imbalance |
| 🥈 Secondary | Accuracy | Overall performance |
| 📊 Track | Precision, Recall | Per-class analysis |
| 📊 Track | Confusion Matrix | Error analysis |

---

## 🛠️ Recommended Libraries

| Purpose | Library |
|---------|---------|
| Pretrained models | `timm` |
| Augmentations | `albumentations` |
| Training loop | `pytorch-lightning` |
| Experiment tracking | `wandb` / `mlflow` |

---

## 📁 Sample Images

![Sample Images](./EDA_Results/sample_images.png)

---

## 📂 Generated Files

| File | Description |
|------|-------------|
| `eda_professional.py` | Main EDA script |
| `eda_visualization.py` | Visualization generator |
| `EDA_Results/eda_results.json` | Full analysis results |
| `EDA_Results/class_distribution.png` | Class distribution chart |
| `EDA_Results/image_dimensions.png` | Image dimension analysis |
| `EDA_Results/sample_images.png` | Sample images per class |
| `EDA_Results/author_analysis.png` | Author overlap analysis |
