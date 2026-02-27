"""
EXP011: ConvNeXt V2 (Fully Convolutional Masked AutoEncoder)
Novelty: Combines the scalability of Masked AutoEncoders (MAE) with ConvNet architecture.
Pure CNN that outperforms traditional Transformers on many benchmarks.
"""

# ==================== IMPORTS ====================
import os
import sys
import numpy as np
import pandas as pd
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
from sklearn.metrics import accuracy_score, f1_score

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
    MODEL_NAME = 'convnextv2_base.fcmae_ft_in22k_in1k'
    IMG_SIZE = 384
    BATCH_SIZE = 12
    NUM_EPOCHS = 18
    NUM_WORKERS = 0
    
    # Training Config
    LEARNING_RATE = 5e-5
    WEIGHT_DECAY = 1e-2
    DROPOUT = 0.2
    LABEL_SMOOTHING = 0.1
    
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp011_convnext_v2')
    NUM_CLASSES = 2

# ==================== UTILS ====================
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
seed_everything(Config.SEED)

# ==================== DATA LOADING ====================
def load_data():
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
    
    return train_df, val_df, test_df

# ==================== AUGMENTATIONS ====================
def get_transforms(img_size=384, mode="train"):
    if mode == "train":
        return A.Compose([
            A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.ShiftScaleRotate(p=0.5),
            A.OneOf([
                A.GaussNoise(p=1.0),
                A.GaussianBlur(p=1.0),
            ], p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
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
            pil_img = Image.open(row['image_path']).convert('RGB')
            image = np.array(pil_img)
            
            if self.transforms:
                image = self.transforms(image=image)['image']
            
            if self.is_test:
                return image, row['image_name']
            else:
                return image, row.get('label_int', 0)
        except:
            dummy = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            return (dummy, "error.png") if self.is_test else (dummy, 0)

# ==================== MODEL ====================
class ConvNeXtV2Classifier(nn.Module):
    def __init__(self, model_name, num_classes=2):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        with torch.no_grad():
            dummy = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            feat = self.backbone(dummy)
            in_features = feat.shape[1]
            
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features, eps=1e-6),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        return self.classifier(self.backbone(x))

# ==================== MAIN ====================
if __name__ == '__main__':
    print(f"🚀 EXP011: ConvNeXt V2 ({Config.MODEL_NAME})")
    
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)
        
    train_df, val_df, test_df = load_data()
    
    train_loader = DataLoader(NakbaDataset(train_df, get_transforms(Config.IMG_SIZE, "train")),
                              batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(NakbaDataset(val_df, get_transforms(Config.IMG_SIZE, "val")),
                            batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    model = ConvNeXtV2Classifier(Config.MODEL_NAME).to(Config.DEVICE)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS)
    
    best_f1 = 0
    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        t_loss = 0
        for imgs, lbls in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            imgs, lbls = imgs.to(Config.DEVICE), lbls.to(Config.DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            
        model.eval()
        preds, acts = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(Config.DEVICE)
                out = model(imgs)
                preds.extend(out.argmax(1).cpu().numpy())
                acts.extend(lbls.numpy())
                
        f1 = f1_score(acts, preds, average='macro')
        print(f"Epoch {epoch+1}: F1={f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'convnextv2_best.pth'))
        scheduler.step()
            
    print(f"🏆 Best F1: {best_f1:.4f}")
    
    # Predict
    model.load_state_dict(torch.load(os.path.join(Config.OUTPUT_DIR, 'convnextv2_best.pth')))
    model.eval()
    
    test_loader = DataLoader(NakbaDataset(test_df, get_transforms(Config.IMG_SIZE, "val"), is_test=True),
                             batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    preds, names = [], []
    for imgs, nms in tqdm(test_loader, desc="Predicting"):
        imgs = imgs.to(Config.DEVICE)
        with torch.no_grad():
            out = model(imgs)
        preds.extend(out.argmax(1).cpu().numpy())
        names.extend(nms)
        
    label_map = {0: 'destruction', 1: 'not_destruction'}
    sub = pd.DataFrame({'name': names, 'label': [label_map[p] for p in preds]})
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions.csv')
    sub.to_csv(csv_path, index=False)
    
    with zipfile.ZipFile(os.path.join(Config.OUTPUT_DIR, 'predictions.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, arcname='predictions.csv')
    
    print("✅ DONE")
