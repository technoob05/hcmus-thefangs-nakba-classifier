"""
EXP009: MaxViT-Base (Multi-Axis Vision Transformer)
Novelty: Combines CNN-like local efficiency with Transformer global context via Block Attention and Grid Attention.
State-of-the-Art hybrid architecture (Google Research, ECCV 2022).
"""

# ==================== IMPORTS ====================
import os
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
import warnings
import zipfile
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import seaborn as sns

# ==================== CONFIGURATION ====================
class Config:
    IS_KAGGLE = os.path.exists('/kaggle/input')
    
    if IS_KAGGLE:
        KAGGLE_BASE = "/kaggle/input/datasets/daosyduyminh/nakba-image-classification"
        TRAIN_XLSX = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Train.xlsx"
        VAL_XLSX = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Val.xlsx"
        TEST_XLSX = f"{KAGGLE_BASE}/ImgClassFinalPhasePublic/ImgClassFinalPhasePublic/Test.xlsx"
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
    
    # Model Config
    MODEL_NAME = 'maxvit_base_tf_384.in1k'  # SOTA Hybrid
    IMG_SIZE = 384
    BATCH_SIZE = 8  # Reduced for larger model
    NUM_EPOCHS = 15
    NUM_WORKERS = 0  # Windows friendly
    
    # Training Config
    LEARNING_RATE = 2e-5  # Lower LR for Transformers/Hybrids
    WEIGHT_DECAY = 1e-2
    LABEL_SMOOTHING = 0.05  # Slight smoothing for Transformers helps
    DROPOUT = 0.2
    
    # Augmentation Config - Strong
    MIXUP_ALPHA = 0.2
    CUTMIX_ALPHA = 0.2
    
    # Other
    SEED = 42
    SKIP_VALIDATION = True
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp009_maxvit_base')
    
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"🔥 Model: {Config.MODEL_NAME}")

# ==================== SEED ====================
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
seed_everything(Config.SEED)

# ==================== DATA LOADING ====================
def validate_images(df, split_name):
    print(f"🔍 Validating {split_name} images...")
    valid_indices = []
    # Simplified validation for speed
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Checking {split_name}", leave=False):
        if os.path.exists(row['image_path']):
            valid_indices.append(idx)
    return df.loc[valid_indices].reset_index(drop=True)

def load_data():
    print("📂 Loading data...")
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    val_df = pd.read_excel(Config.VAL_XLSX)
    test_df = pd.read_excel(Config.TEST_XLSX)
    
    img_col = 'name' if 'name' in train_df.columns else 'image'
    
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    val_df['image_path'] = val_df[img_col].apply(lambda x: os.path.join(Config.VAL_IMG_DIR, x))
    test_df['image_path'] = test_df[img_col].apply(lambda x: os.path.join(Config.TEST_IMG_DIR, x))
    
    train_df['image_name'] = train_df[img_col]
    val_df['image_name'] = val_df[img_col]
    test_df['image_name'] = test_df[img_col]
    
    label_map = {'destruction': 0, 'not_destruction': 1}
    train_df['label_int'] = train_df['label'].map(label_map)
    val_df['label_int'] = val_df['label'].map(label_map)
    if 'label' in test_df.columns:
        test_df['label_int'] = test_df['label'].map(label_map)
    
    if not Config.SKIP_VALIDATION:
        train_df = validate_images(train_df, "Train")
        val_df = validate_images(val_df, "Val")
        test_df = validate_images(test_df, "Test")
    
    print(f"\n📦 Sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df, val_df, test_df

# ==================== AUGMENTATIONS ====================
def get_train_transforms(img_size=384):
    return A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=15, p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=5, p=1.0),
        ], p=0.3),
        A.OneOf([
            A.OpticalDistortion(distort_limit=0.1, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.1, p=1.0),
        ], p=0.3),
        A.OneOf([
            A.CLAHE(clip_limit=2, p=1.0),
            A.Sharpen(p=1.0),
            A.Emboss(p=1.0),
        ], p=0.3),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def get_valid_transforms(img_size=384):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

# ==================== DATASET ====================
class NakbaDataset(Dataset):
    def __init__(self, df, transforms=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            image_path = row['image_path']
            try:
                pil_img = Image.open(image_path).convert('RGB')
                image = np.array(pil_img)
            except:
                image = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
            
            if self.transforms:
                try:
                    image = self.transforms(image=image)['image']
                except:
                    image = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            
            if self.is_test:
                return image, row['image_name']
            else:
                label = row.get('label_int', 0)
                return image, label
        except:
            dummy_tensor = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            return (dummy_tensor, "error.png") if self.is_test else (dummy_tensor, 0)

# ==================== MIXUP ====================
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

# ==================== MODEL ====================
class NakbaClassifier(nn.Module):
    def __init__(self, model_name, num_classes=2, dropout=0.2, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        
        with torch.no_grad():
            dummy = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            feat = self.backbone(dummy)
            in_features = feat.shape[1]
            
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

# ==================== LOSS ====================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# ==================== TRAINING LOOP ====================
def train_model():
    train_df, val_df, test_df = load_data()
    
    train_dataset = NakbaDataset(train_df, transforms=get_train_transforms(Config.IMG_SIZE))
    val_dataset = NakbaDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    print(f"\n🔨 Creating MaxViT Model...")
    model = NakbaClassifier(Config.MODEL_NAME, Config.NUM_CLASSES, Config.DROPOUT).to(Config.DEVICE)
    
    criterion = FocalLoss(alpha=0.5, gamma=1.5, label_smoothing=Config.LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    
    print(f"\n🚀 Training for {Config.NUM_EPOCHS} epochs...")
    best_f1 = 0.0
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{Config.NUM_EPOCHS}")
        
        # Train
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Train')
        for images, labels in pbar:
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            if np.random.rand() < 0.5:
                images, labels_a, labels_b, lam = mixup_data(images, labels, Config.MIXUP_ALPHA)
                outputs = model(images)
                loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
            pbar.set_postfix({'loss': loss.item(), 'acc': 100.*correct/total})
            
        train_loss /= total
        train_acc = 100. * correct / total
        
        # Validate
        model.eval()
        val_loss = 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Val'):
                images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, pred = outputs.max(1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(all_labels)
        val_acc = accuracy_score(all_labels, all_preds) * 100
        val_f1 = f1_score(all_labels, all_preds, average='macro')
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'maxvit_best.pth'))
            print(f"✅ Best Saved: {best_f1:.4f}")
            
    return model

def predict_test(model, test_df):
    print("\n🔮 Generating predictions...")
    test_ds = NakbaDataset(test_df, transforms=get_valid_transforms(Config.IMG_SIZE), is_test=True)
    test_loader = DataLoader(test_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    model.eval()
    preds, names = [], []
    with torch.no_grad():
        for images, img_names in tqdm(test_loader):
            images = images.to(Config.DEVICE)
            outputs = model(images)
            _, pred = outputs.max(1)
            preds.extend(pred.cpu().numpy())
            names.extend(img_names)
    
    label_map = {0: 'destruction', 1: 'not_destruction'}
    sub_df = pd.DataFrame({'name': names, 'label': [label_map[p] for p in preds]})
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions.csv')
    sub_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, arcname='predictions.csv')
    print(f"✅ Saved to {zip_path}")

if __name__ == '__main__':
    print("="*80)
    print("🚀 EXP009: MaxViT-Base Strong Baseline")
    print("="*80)
    
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)
        
    model = train_model()
    _, _, test_df = load_data()
    predict_test(model, test_df)
