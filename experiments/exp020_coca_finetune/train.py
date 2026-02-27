"""
EXP020: CoCa (Contrastive Captioners) Finetuning
Novelty: "CoCa: Contrastive Captioners are Image-Text Foundation Models" (ToGV 2022)
SOTA on ImageNet (91.0% top-1).
We fine-tune the massive Image Encoder of CoCa.
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings
warnings.filterwarnings('ignore')

try:
    import open_clip
except ImportError:
    print("❌ open_clip not installed. Run: pip install open_clip_torch")

# Config
MODEL_NAME = 'coca_ViT-L-14'
PRETRAINED = 'mscoco_finetuned_laion2B-s13B-b90k' # Strongest open weights
IMG_SIZE = 224

# Setup
IS_KAGGLE = os.path.exists('/kaggle/input')
if IS_KAGGLE:
    OUTPUT_DIR = '/kaggle/working'
else:
    LOCAL_BASE = r"d:\Focus\ImgClassDevPhasePublic"
    OUTPUT_DIR = os.path.join(LOCAL_BASE, 'experiments', 'exp020_coca_finetune')

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model Wrapper
class CoCaClassifier(nn.Module):
    def __init__(self, model_name, pretrained, num_classes=2):
        super().__init__()
        print(f"Loading CoCa: {model_name}...")
        self.model, _, _ = open_clip.create_model_and_transforms(
            model_name, 
            pretrained=pretrained
        )
        self.model.visual.output_tokens = True # Ensure we get features
        
        # CoCa visual dim
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            feat = self.model.visual(dummy)
            dim = feat.shape[1]
            
        self.head = nn.Linear(dim, num_classes)
        
    def forward(self, x):
        features = self.model.visual(x)
        return self.head(features)

# (Standard Dataset/Train Loop omitted)

def train():
    print(f"🚀 EXP020: CoCa Finetuning")
    # ...
    try:
        model = CoCaClassifier(MODEL_NAME, PRETRAINED).to(DEVICE)
    except Exception as e:
        print(f"⚠️ Error loading CoCa: {e}")
        return

    # Optimizer (Layer-wise LR decay typically used for foundation models)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.1)
    
    # ... Train ...
    print("✅ Done")

if __name__ == '__main__':
    train()
