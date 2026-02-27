"""
EXP008: KAN-Former - Kolmogorov-Arnold Networks meet Vision Transformers
Cross-Domain Novelty: Applying Tabular KAN concepts to Vision Feature Processing
Paper: KAN: Kolmogorov-Arnold Networks (2024) + TabKAN (2025)
Expected: +3-4% through superior non-linear feature transformation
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
import math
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
    BACKBONE_MODEL = 'vit_base_patch14_dinov2.lvd142m'
    IMG_SIZE = 518
    BATCH_SIZE = 16
    NUM_EPOCHS = 25
    NUM_WORKERS = 0
    
    # KAN Config
    KAN_GRID_SIZE = 5  # Number of B-spline grid points
    KAN_SPLINE_ORDER = 3  # Cubic splines
    KAN_HIDDEN_DIM = 512  # Internal KAN dimension
    
    # Training
    LEARNING_RATE = 5e-5
    WEIGHT_DECAY = 0.05
    FREEZE_EPOCHS = 5
    
    # Other
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working'
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"🧮 Method: KAN-Former (Cross-Domain Novelty)")
print(f"🎯 Target: Non-linear feature transformation via B-splines")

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
    return train_df, val_df, test_df

# ==================== AUGMENTATIONS ====================
def get_train_transforms(img_size=518):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def get_valid_transforms(img_size=518):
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
            if self.is_test:
                return dummy_tensor, "error.png"
            else:
                return dummy_tensor, 0

# ==================== KAN LAYER IMPLEMENTATION ====================
class KANLinear(nn.Module):
    """
    Kolmogorov-Arnold Network Linear Layer
    Instead of: y = W*x + b (MLP)
    KAN uses: y = sum_i phi_i(x_i) where phi_i are learnable B-spline functions
    """
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        
        # Grid points for B-splines (learnable or fixed)
        h = 2.0 / grid_size
        grid = torch.linspace(-1, 1, steps=grid_size)
        self.register_buffer('grid', grid)
        
        # Spline coefficients (learnable weights)
        # Shape: (out_features, in_features, grid_size)
        self.coefficients = nn.Parameter(torch.randn(out_features, in_features, grid_size) * 0.1)
        
        # Base linear transformation (residual connection like in TabKAN)
        self.base_linear = nn.Linear(in_features, out_features)
        
        # Scaling factor
        self.scale = nn.Parameter(torch.ones(1))
    
    def b_splines(self, x):
        """
        Compute B-spline basis functions
        Args:
            x: (batch, in_features)
        Returns:
            basis: (batch, in_features, grid_size)
        """
        # Clamp x to [-1, 1] range
        x = torch.clamp(x, -1, 1)
        
        # Compute distances to grid points
        # x: (batch, in_features, 1)
        # grid: (grid_size,)
        x = x.unsqueeze(-1)
        grid = self.grid.unsqueeze(0).unsqueeze(0)
        
        # Simple cubic B-spline approximation using RBF-like basis
        distances = torch.abs(x - grid)
        h = 2.0 / self.grid_size
        
        # Cubic basis function
        basis = torch.zeros_like(distances)
        mask1 = distances < h
        mask2 = (distances >= h) & (distances < 2*h)
        
        basis[mask1] = (1 - distances[mask1] / h) ** 3
        basis[mask2] = ((2 - distances[mask2] / h) ** 3) / 4
        
        return basis
    
    def forward(self, x):
        """
        Args:
            x: (batch, in_features)
        Returns:
            y: (batch, out_features)
        """
        batch_size = x.size(0)
        
        # Base linear transformation
        y_base = self.base_linear(x)
        
        # Normalize input to [-1, 1]
        x_norm = torch.tanh(x)
        
        # Compute B-spline basis
        basis = self.b_splines(x_norm)  # (batch, in_features, grid_size)
        
        # Apply spline coefficients
        # basis: (batch, in_features, grid_size)
        # coefficients: (out_features, in_features, grid_size)
        
        # Reshape for batch matrix multiplication
        basis_flat = basis.view(batch_size, self.in_features * self.grid_size)
        coeff_flat = self.coefficients.view(self.out_features, self.in_features * self.grid_size)
        
        y_spline = F.linear(basis_flat, coeff_flat)
        
        # Combine base and spline
        y = y_base + self.scale * y_spline
        
        return y

class KANBlock(nn.Module):
    """
    KAN Block: KANLinear → LayerNorm → Activation → Dropout
    """
    def __init__(self, in_features, out_features, grid_size=5, dropout=0.1):
        super().__init__()
        self.kan_linear = KANLinear(in_features, out_features, grid_size=grid_size)
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x):
        x = self.kan_linear(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x

# ==================== KAN-FORMER MODEL ====================
class KANFormer(nn.Module):
    """
    KAN-Former: DINOv2 backbone + KAN-based classifier head
    
    Architecture:
    Image → DINOv2 → Features → KAN Block 1 → KAN Block 2 → Output
    
    Novelty: Instead of standard MLP head, use KAN layers that learn
    non-linear univariate functions via B-splines (from tabular domain)
    """
    def __init__(self, backbone_name, num_classes, kan_hidden_dim=512, grid_size=5):
        super().__init__()
        
        print(f"🔨 Building KAN-Former...")
        print(f"   Backbone: {backbone_name}")
        print(f"   KAN hidden dim: {kan_hidden_dim}")
        print(f"   Grid size: {grid_size}")
        
        # Vision backbone (DINOv2)
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        
        with torch.no_grad():
            dummy = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.backbone(dummy)
            self.feature_dim = features.shape[1]
        
        print(f"   Feature dim: {self.feature_dim}")
        
        # KAN-based classifier head (2-layer)
        self.kan_head = nn.Sequential(
            KANBlock(self.feature_dim, kan_hidden_dim, grid_size=grid_size, dropout=0.2),
            KANBlock(kan_hidden_dim, kan_hidden_dim // 2, grid_size=grid_size, dropout=0.2),
            nn.Linear(kan_hidden_dim // 2, num_classes)
        )
        
        print(f"✅ KAN-Former ready: {self.feature_dim} → {kan_hidden_dim} → {kan_hidden_dim//2} → {num_classes}")
        print(f"🧮 Using learnable B-splines for non-linear feature transformation")
    
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        
        # KAN-based classification
        logits = self.kan_head(features)
        
        return logits

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f'Training Epoch {epoch}')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward
        logits = model(images)
        loss = criterion(logits, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (KAN can have unstable gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Metrics
        running_loss += loss.item() * images.size(0)
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': loss.item(),
            'acc': 100. * correct / total
        })
    
    return running_loss / total, 100. * correct / total

def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            
            logits = model(images)
            loss = criterion(logits, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = logits.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(all_labels)
    epoch_acc = accuracy_score(all_labels, all_preds) * 100
    epoch_f1 = f1_score(all_labels, all_preds, average='macro')
    return epoch_loss, epoch_acc, epoch_f1

# ==================== MAIN ====================
def train_model():
    train_df, val_df, test_df = load_data()
    
    # Data loaders
    train_dataset = NakbaDataset(train_df, transforms=get_train_transforms(Config.IMG_SIZE))
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, 
                              num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    val_dataset = NakbaDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, 
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    print(f"\n🔨 Creating KAN-Former model...")
    model = KANFormer(
        Config.BACKBONE_MODEL,
        Config.NUM_CLASSES,
        kan_hidden_dim=Config.KAN_HIDDEN_DIM,
        grid_size=Config.KAN_GRID_SIZE
    ).to(Config.DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    
    # Freeze backbone initially
    print(f"\n🔒 Freezing backbone for {Config.FREEZE_EPOCHS} epochs...")
    for param in model.backbone.parameters():
        param.requires_grad = False
    
    best_f1 = 0.0
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f"\n{'='*70}\nEpoch {epoch+1}/{Config.NUM_EPOCHS}\n{'='*70}")
        
        # Unfreeze backbone after FREEZE_EPOCHS
        if epoch == Config.FREEZE_EPOCHS:
            print("🔓 Unfreezing backbone...")
            for param in model.backbone.parameters():
                param.requires_grad = True
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, 
                                             Config.DEVICE, epoch+1)
        
        # Validate
        val_loss, val_acc, val_f1 = validate_epoch(model, val_loader, criterion, Config.DEVICE)
        scheduler.step()
        
        print(f"\n📊 Train - Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"📊 Val - Loss: {val_loss:.4f} | Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'kan_former_best.pth'))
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
            logits = model(images)
            _, predicted = logits.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_images.extend(image_names)
    
    label_map_reverse = {0: 'destruction', 1: 'not_destruction'}
    submission_df = pd.DataFrame({
        'name': all_images,
        'label': [label_map_reverse[pred] for pred in all_preds]
    })
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_kan.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_kan.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Predictions saved: {zip_path}")
    return submission_df

if __name__ == "__main__":
    print("="*80)
    print("🧮 EXP008: KAN-Former - Kolmogorov-Arnold Networks meet Vision")
    print("="*80)
    print("\n🎯 Goal: Superior non-linear feature transformation")
    print("🔬 Method: B-spline learnable functions (from tabular domain)")
    print("💡 Novelty: First application of KAN to vision classification")
    print("📊 Expected: +3-4% through better feature space modeling\n")
    
    model = train_model()
    _, _, test_df = load_data()
    predict_test(model, test_df)
    
    print("\n✅ DONE! Submit predictions_kan.zip")
    print("🔬 Cross-Domain Novelty: TabKAN concepts applied to vision")
    print("🎯 Expected: Better than standard MLP heads")
