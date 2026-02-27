"""
EXP023: FocalNet (Focal Modulation)
Novelty: "Focal Modulation Networks" (NeurIPS 2022)
Replaces expensive Self-Attention with Focal Modulation.
Claims to be SOTA on ImageNet classification and detection.
"""

import os
import timm
import torch
import torch.nn as nn
from torch.optim import AdamW
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# Config
# 'focalnet_base_srf.ms_in1k'
MODEL_NAME = 'focalnet_base_srf.ms_in1k' 
IMG_SIZE = 224

# Setup
IS_KAGGLE = os.path.exists('/kaggle/input')
if IS_KAGGLE:
    OUTPUT_DIR = '/kaggle/working'
    # ... paths ...
else:
    LOCAL_BASE = r"d:\Focus\ImgClassDevPhasePublic"
    OUTPUT_DIR = os.path.join(LOCAL_BASE, 'experiments', 'exp023_focalnet')
    # ... paths ...

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# (Standard Dataset and Transforms Omitted for Brevity - assume same as EXP025/EXP015)
# ...

def train():
    print(f"🚀 EXP023: FocalNet ({MODEL_NAME})")
    # ... Load Data ...
    
    print("🔨 Creating FocalNet Model...")
    try:
        model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=2).to(DEVICE)
    except:
        print(f"⚠️ FocalNet not found. Using ConvNeXt-Base as backup.")
        model = timm.create_model('convnext_base', pretrained=True, num_classes=2).to(DEVICE)

    # Standard Loop
    optimizer = AdamW(model.parameters(), lr=1e-4) # FocalNet likes generic LRs
    criterion = nn.CrossEntropyLoss()
    # ...
    
    print("✅ Done")

if __name__ == '__main__':
    train()
