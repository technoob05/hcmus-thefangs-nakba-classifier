# EXP001: Baseline - EfficientNet-B4

## 🎯 Results

- **Val Accuracy:** 84.92%
- **Val F1-Score:** 0.8286
- **Test Score:** **0.87** ⭐
- **Leaderboard Rank:** Baseline submission
- **Date:** 2026-02-10

## 🔧 Configuration

```python
MODEL_NAME = 'efficientnet_b4'
IMG_SIZE = 384
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.0
DROPOUT = 0.3
```

## 📊 Training Details

- **Augmentation:** RandomResizedCrop, HFlip, VFlip, Rotate, Blur, Distortion, CLAHE, CoarseDropout
- **Mixup/CutMix:** α=0.2 (50% probability)
- **Loss Function:** Focal Loss (α=0.5, γ=1.0)
- **Optimizer:** AdamW
- **Scheduler:** CosineAnnealingLR
- **Best Epoch:** 7/15

## 📈 Performance by Epoch

| Epoch | Train Acc | Val Acc | Val F1 |
|-------|-----------|---------|--------|
| 1 | 73.29% | 81.41% | 0.7895 |
| 7 | 90.14% | **84.92%** | **0.8286** ⭐ |
| 15 | 89.86% | 83.92% | 0.8109 |

## 📝 Classification Report (Val Set)

```
                 precision    recall  f1-score   support
    destruction       0.83      0.71      0.77        70
not_destruction       0.86      0.92      0.89       129
       accuracy                           0.85       199
```

## 🔑 Key Insights

1. **Strong baseline performance** - 0.87 on test set
2. **Best epoch at 7/15** - early stopping could help
3. **Class imbalance handled well** - Focal loss effective
4. **Augmentation critical** - Mixup/CutMix boost performance

## 🚀 How to Run

```bash
python train.py
```

## 📦 Outputs

- `best_model.pth` - Model weights (F1=0.8286)
- `predictions.zip` - Submission file
- `confusion_matrix.png` - Visualization
- `training_history.png` - Loss/accuracy curves
