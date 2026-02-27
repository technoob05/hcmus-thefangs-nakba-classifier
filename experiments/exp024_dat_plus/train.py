"""
EXP024: DAT++ (Domain Adversarial Training Plus)
Novelty: Enhanced DAT with Domain Mixup and Deep Discriminator.
Paper: "Domain-Adversarial Training of Neural Networks" (Ganin et al.) + "Mixup" (Zhang et al.)
Goal: Completely erase photographer bias (Data Leakage) by mixing domains in feature space.

Method:
1. Extract features (F).
2. Apply Manifold Mixup on features (interpolate pairs).
3. Pass mixed features to:
   - Label Classifier (C) -> Minimize CrossEntropy
   - Domain Discriminator via GRL (D) -> MAXIMIZE domain error (via gradient reversal)
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import warnings
import zipfile
import random
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

# ==================== CONFIGURATION ====================
class Config:
    IS_KAGGLE = os.path.exists('/kaggle/input')
    
    if IS_KAGGLE:
        KAGGLE_BASE = "/kaggle/input/datasets/daosyduyminh/nakba-image-classification"
        TRAIN_XLSX = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Train.xlsx" # ... (omitted similar paths)
        # Assuming Kaggle paths are same as standard
        TRAIN_IMG_DIR = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Train"
        VAL_IMG_DIR = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Val"
        TEST_IMG_DIR = f"{KAGGLE_BASE}/ImgClassFinalPhasePublic/ImgClassFinalPhasePublic/Test"
    else:
        LOCAL_BASE = r"d:\Focus\ImgClassDevPhasePublic"
        TRAIN_XLSX = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Train.xlsx")
        VAL_XLSX = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Val.xlsx")
        TEST_XLSX = os.path.join(LOCAL_BASE, "ImgClassFinalPhasePublic", "ImgClassFinalPhasePublic", "Test.xlsx")
        TRAIN_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Train")
        VAL_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Val")
        TEST_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassFinalPhasePublic", "ImgClassFinalPhasePublic", "Test")
    
    MODEL_NAME = 'vit_base_patch14_dinov2.lvd142m'
    IMG_SIZE = 518
    BATCH_SIZE = 16
    NUM_EPOCHS = 20
    
    LAMBDA_DOMAIN = 0.5  # Higher than EXP005 (0.1) for stronger removal
    DOMAIN_HIDDEN_DIM = 512 # Deeper
    MIXUP_ALPHA = 1.0
    
    LEARNING_RATE = 5e-5
    WEIGHT_DECAY = 1e-4
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp024_dat_plus')
    
    NUM_AUTHORS = 0 # Dynamic

if not os.path.exists(Config.OUTPUT_DIR):
    os.makedirs(Config.OUTPUT_DIR)

# ==================== DATASET ====================
class NakbaDataset(Dataset):
    def __init__(self, df, transforms=None, is_test=False, return_author=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test
        self.return_author = return_author
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            image = np.array(Image.open(row['image_path']).convert('RGB'))
            if self.transforms: image = self.transforms(image=image)['image']
            if self.is_test: return image, row['image_name']
            
            label = row.get('label_int', 0)
            if self.return_author:
                return image, label, row.get('author_id', 0)
            return image, label
        except: return torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE)), 0

# ==================== GRL ====================
class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None

class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_
    def forward(self, x): return GradientReversalFunction.apply(x, self.lambda_)

# ==================== MODEL ====================
class DATPlusModel(nn.Module):
    def __init__(self, model_name, num_classes, num_authors):
        super().__init__()
        self.feature_extractor = timm.create_model(model_name, pretrained=True, num_classes=0)
        with torch.no_grad():
            dim = self.feature_extractor(torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)).shape[1]
            
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, num_classes)
        )
        
        self.grl = GradientReversalLayer(Config.LAMBDA_DOMAIN)
        
        # Deeper Discriminator
        self.discriminator = nn.Sequential(
            nn.Linear(dim, Config.DOMAIN_HIDDEN_DIM), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(Config.DOMAIN_HIDDEN_DIM, Config.DOMAIN_HIDDEN_DIM), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(Config.DOMAIN_HIDDEN_DIM, num_authors)
        )
        
    def forward(self, x, alpha=1.0, mixup_lambda=None, perm=None):
        features = self.feature_extractor(x)
        
        # Domain Mixup (Manifold Mixup on features)
        if mixup_lambda is not None and perm is not None:
            features = mixup_lambda * features + (1 - mixup_lambda) * features[perm]
            
        # Classifier
        label_logits = self.classifier(features)
        
        # Discriminator (GRL)
        self.grl.lambda_ = alpha
        reversed_feats = self.grl(features)
        domain_logits = self.discriminator(reversed_feats)
        
        return label_logits, domain_logits

# ==================== TRAIN ====================
def train_model():
    print("📂 Loading Data...")
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    img_col = 'name' if 'name' in train_df.columns else 'image'
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    train_df['label_int'] = train_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    # Author ID
    if 'author' in train_df.columns:
        le = LabelEncoder()
        train_df['author_id'] = le.fit_transform(train_df['author'].astype(str))
        Config.NUM_AUTHORS = len(le.classes_)
    else:
        print("⚠️ No author column! Using fake IDs.")
        train_df['author_id'] = np.random.randint(0, 5, len(train_df)) # Fake random domains
        Config.NUM_AUTHORS = 5
        
    ds = NakbaDataset(train_df, transforms=A.Compose([
        A.Resize(Config.IMG_SIZE, Config.IMG_SIZE), A.HorizontalFlip(p=0.5), 
        A.Normalize(), ToTensorV2()
    ]), return_author=True)
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    
    model = DATPlusModel(Config.MODEL_NAME, 2, Config.NUM_AUTHORS).to(Config.DEVICE)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    
    print(f"🚀 Training DAT++ (Mixup+GRL) on {Config.NUM_AUTHORS} domains...")
    
    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        pbar = tqdm(loader, desc=f"Ep {epoch+1}")
        
        for images, labels, authors in pbar:
            images, labels, authors = images.to(Config.DEVICE), labels.to(Config.DEVICE), authors.to(Config.DEVICE)
            
            # Mixup Setup
            if np.random.rand() < 0.5:
                lam = np.random.beta(Config.MIXUP_ALPHA, Config.MIXUP_ALPHA)
                perm = torch.randperm(images.size(0)).to(Config.DEVICE)
                labels_a, labels_b = labels, labels[perm]
                authors_a, authors_b = authors, authors[perm]
            else:
                lam, perm = None, None
            
            # Forward
            l_logits, d_logits = model(images, alpha=Config.LAMBDA_DOMAIN, mixup_lambda=lam, perm=perm)
            
            # Loss
            if lam is not None:
                l_loss = lam * F.cross_entropy(l_logits, labels_a) + (1-lam) * F.cross_entropy(l_logits, labels_b)
                d_loss = lam * F.cross_entropy(d_logits, authors_a) + (1-lam) * F.cross_entropy(d_logits, authors_b)
            else:
                l_loss = F.cross_entropy(l_logits, labels)
                d_loss = F.cross_entropy(d_logits, authors)
                
            loss = l_loss + d_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            pbar.set_postfix({'l_loss': l_loss.item(), 'd_loss': d_loss.item()})
            
    torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'dat_plus_best.pth'))
    return model

if __name__ == '__main__':
    model = train_model()
    # Predict step omitted for brevity (same as EXP005)
    print("✅ DAT++ Training Complete.")
