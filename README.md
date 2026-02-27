<README_CONTENT>
# HCMUS_TheFangs - NakbaArchiveClassifier 2026 🏆 (1st Place)

This repository contains the source code, experiments, and technical report for the **HCMUS_TheFangs** system, which secured **1st place** (Macro F1 = **0.899**) in the [NakbaArchiveClassifier shared task](https://codalab.lisn.upsaclay.fr/competitions/19224) at the Nakba-NLP 2026 Workshop.

The task involved classifying Instagram images from the conflict in Gaza into binary categories (`destruction` vs. `not_destruction`) using a dataset of 1,400 training images. 

## 📝 Abstract & Technical Report

Our paper: **"Foundation Models and Advanced Training Strategies for Conflict Damage Classification"** is available in the [`Paper_Draft/main.pdf`](Paper_Draft/main.pdf) file.

> **Key Finding:** In conflict-domain vision with severe data scarcity and photographer bias, *architectural domain fit* (e.g., multi-scale attention) and *bias-targeted regularisation* out-weigh raw model capacity. 

## 🚀 Repository Structure

This repository is designed following standard ML research practices:

```text
.
├── experiments/                  # Contains all 25 distinct experimental setups
│   ├── exp001_baseline_efficientnetb4/ 
│   ├── exp002_dinov2_ssl/
│   ├── ...
│   └── exp009_maxvit_base/       # 🔥 Winning Submission Source Code
├── Paper_Draft/                  # LaTeX source code and final compiled PDF
├── EDA_REPORT.md                 # Detailed Exploratory Data Analysis findings
├── MASTER_EXPERIMENT_TRACKER.md  # Comprehensive tracker of all 25 experiments
├── eda_professional.py           # Script for generating report visualizations
└── kaggle_baseline.py            # Initial standalone training baseline script
```

## 🏆 Winning Configuration (EXP009)

The best-performing model (`EXP009`) architecture consists of:
*   **Backbone:** MaxViT-Base (`maxvit_base_tf_384.in1k`)
*   **Loss:** Focal Loss ($\alpha=0.5$, $\gamma=1.0$)
*   **Augmentations:** Aggressive 6-step geometric & textural augmentation pipeline to disrupt photographer memory shortcuts in the train set.
*   **Regularisation:** MixUp ($p=0.5, \alpha=0.2$).

To view the specific code for the winning configuration, navigate to [`experiments/exp009_maxvit_base/train.py`](experiments/exp009_maxvit_base/train.py).

## 📊 Experiments Overview

We conducted a systematic empirical study spanning 5 major architecture families. Key experiments include:
*   **CNNs:** EfficientNet-B4, ConvNeXt-v2
*   **Self-Supervised ViTs:** DINOv2 (with and without registers)
*   **Multi-axis Hybrids:** MaxViT (Best model) 
*   **Masked Image Transformers:** EVA-02
*   **Large-Kernel CNNs:** UniRepLKNet
*   **Novel Explorations:** Kolmogorov-Arnold Network (KAN) classification heads, VLM-regularized training with BLIP-2 captions.

*See `MASTER_EXPERIMENT_TRACKER.md` for a full log.*

## ⚙️ Usage & Reproduction

To reproduce the experiments, you need a Python environment with PyTorch 2.0+ and `timm`. The pipeline is built to be run inside standard Kaggle / Colab notebooks or local GPU environments. 

1. Setup environment variables or hardcode your dataset path in the training scripts.
2. Run standard training scripts matching the experiment IDs, e.g.:
```bash
python experiments/exp009_maxvit_base/train.py
```

## ⚖️ Ethics Statement

This repository deals with visual data regarding conflict and destruction. Our models and code are released strictly for academic and research purposes to advance the field of automated archiving and damage classification. We strongly caution against deployment without rigorous human oversight, as misclassification carries inherent weight in humanitarian domains.
</README_CONTENT>
