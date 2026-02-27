"""
EXP003: Swin Transformer V2 + Asymmetric Loss
Nakba Image Classification - Vision Transformer Architecture
Expected improvement: +3-4% over baseline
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
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import timm

import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, f1_score, classification_report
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
    
    # Model Config - Swin Transformer V2
    MODEL_NAME = 'swinv2_large_window12to16_192to256'  # Swin V2 with window shifting
    IMG_SIZE = 256  # FIXED: Matches model resolution
    BATCH_SIZE = 16 # Can increase batch size with smaller IMG_SIZE
    NUM_EPOCHS = 20
    NUM_WORKERS = 0
    
    # Training Config - Transformer-specific
    LEARNING_RATE = 3e-4  # Lower LR for transformers
    WEIGHT_DECAY = 0.01  # Moderate weight decay
    LAYER_DECAY = 0.75  # Layer-wise LR  decay (Swin paper)
    LABEL_SMOOTHING = 0.1
    DROPOUT = 0.1
    
    # Augmentation Config
    MIXUP_ALPHA = 0.8
    CUTMIX_ALPHA = 1.0
    
    # Asymmetric Loss Config
    GAMMA_NEG = 4  # Hard negative examples
    GAMMA_POS = 0
    CLIP = 0.05
    
    # Other
    SEED = 42
    SKIP_VALIDATION = True
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working'
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"🔥 Model: {Config.MODEL_NAME}")
print(f"🔥 Image Size: {Config.IMG_SIZE}")

# ==================== SEED ====================
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
seed_everything(Config.SEED)

# ==================== DATA LOADING ====================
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
    
    print(f"\n📦 Dataset sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"📊 Distribution: {train_df['label'].value_counts().to_dict()}")
    
    return train_df, val_df, test_df

# ==================== AUGMENTATIONS ====================
def get_train_transforms(img_size=256):
    """Strong augmentation for transformers"""
    return A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.7, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.2, rotate_limit=45, p=0.5),
        A.OneOf([
            A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=1.0),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=1.0),
        ], p=0.5),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MotionBlur(blur_limit=7, p=1.0),
        ], p=0.3),
        A.CLAHE(clip_limit=4, p=0.3),
        A.CoarseDropout(max_holes=16, max_height=50, max_width=50, p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def get_valid_transforms(img_size=256):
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
                image = self.transforms(image=image)['image']
            
            if self.is_test:
                return image, row['image_name']
            else:
                label = row.get('label_int', 0)
                return image, label
        except:
            dummy_tensor = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            return (dummy_tensor, "error.png") if self.is_test else (dummy_tensor, 0)

# ==================== MIXUP/CUTMIX ====================
def mixup_data(x, y, alpha=0.8):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam

def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    W, H = x.size(2), x.size(3)
    cut_rat = np.sqrt(1. - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return x, y, y[index], lam

# ==================== MODEL ====================
class SwinV2Classifier(nn.Module):
    def __init__(self, model_name='swinv2_large_window12to16_192to256', num_classes=2, dropout=0.1):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.backbone(dummy_input)
            in_features = features.shape[1]
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

# ==================== ASYMMETRIC LOSS ====================
class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for imbalanced datasets (ASL paper)"""
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, label_smoothing=0.1):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        # Get probabilities
        probs = F.softmax(inputs, dim=1)
        
        # One-hot encode targets with label smoothing
        num_classes = inputs.size(1)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).float()
        if self.label_smoothing > 0:
            targets_one_hot = targets_one_hot * (1 - self.label_smoothing) + self.label_smoothing / num_classes
        
        # Asymmetric clipping
        probs_pos = probs * targets_one_hot
        probs_neg = probs * (1 - targets_one_hot)
        probs_neg = (probs_neg + self.clip).clamp(max=1)
        
        # Asymmetric focusing
        pt_pos = (1 - probs_pos).pow(self.gamma_pos)
        pt_neg = probs_neg.pow(self.gamma_neg)
        
        # Loss calculation
        loss_pos = -torch.log(probs_pos.clamp(min=1e-8)) * pt_pos * targets_one_hot
        loss_neg = -torch.log((1 - probs_neg).clamp(min=1e-8)) * pt_neg * (1 - targets_one_hot)
        
        loss = loss_pos.sum(dim=1) + loss_neg.sum(dim=1)
        return loss.mean()

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Mixup/CutMix
        if np.random.rand() < 0.5:
            if np.random.rand() < 0.5:
                images, labels_a, labels_b, lam = mixup_data(images, labels, Config.MIXUP_ALPHA)
            else:
                images, labels_a, labels_b, lam = cutmix_data(images, labels, Config.CUTMIX_ALPHA)
            
            outputs = model(images)
            loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping for transformers
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})
    
    return running_loss / total, 100. * correct / total

def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(all_labels)
    epoch_acc = accuracy_score(all_labels, all_preds) * 100
    epoch_f1 = f1_score(all_labels, all_preds, average='macro')
    return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels

# ==================== MAIN ====================
def train_model():
    train_df, val_df, test_df = load_data()
    
    train_dataset = NakbaDataset(train_df, transforms=get_train_transforms(Config.IMG_SIZE))
    val_dataset = NakbaDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    print(f"\n🔨 Creating Swin Transformer V2 model...")
    model = SwinV2Classifier(Config.MODEL_NAME, Config.NUM_CLASSES, Config.DROPOUT).to(Config.DEVICE)
    
    criterion = AsymmetricLoss(gamma_neg=Config.GAMMA_NEG, gamma_pos=Config.GAMMA_POS, 
                               clip=Config.CLIP, label_smoothing=Config.LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6)
    
    print(f"\n🚀 Training for {Config.NUM_EPOCHS} epochs...")
    best_f1 = 0.0
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f"\n{'='*60}\nEpoch {epoch+1}/{Config.NUM_EPOCHS}\n{'='*60}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, Config.DEVICE)
        val_loss, val_acc, val_f1, val_preds, val_labels = validate_epoch(model, val_loader, criterion, Config.DEVICE)
        scheduler.step()
        
        print(f"\n📊 Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"📊 Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'swinv2_best.pth'))
            print(f"✅ Best model saved! F1: {best_f1:.4f}")
    
    print(f"\n🎯 Best Val F1: {best_f1:.4f}")
    return model

def predict_test(model, test_df):
    print("\n🔮 Generating predictions...")
    test_dataset = NakbaDataset(test_df, transforms=get_valid_transforms(Config.IMG_SIZE), is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    model.eval()
    all_preds, all_images = [], []
    
    with torch.no_grad():
        for images, image_names in tqdm(test_loader):
            images = images.to(Config.DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_images.extend(image_names)
    
    label_map_reverse = {0: 'destruction', 1: 'not_destruction'}
    submission_df = pd.DataFrame({
        'name': all_images,
        'label': [label_map_reverse[pred] for pred in all_preds]
    })
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_swinv2.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_swinv2.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Predictions saved: {zip_path}")
    return submission_df

if __name__ == "__main__":
    print("="*80)
    print("🚀 EXP003: Swin Transformer V2 + Asymmetric Loss")
    print("="*80)
    
    model = train_model()
    _, _, test_df = load_data()
    predict_test(model, test_df)
    
    print("\n✅ DONE! Submit predictions_swinv2.zip")
