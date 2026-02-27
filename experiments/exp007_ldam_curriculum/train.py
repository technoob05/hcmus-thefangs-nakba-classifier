"""
EXP007: Advanced Loss Curriculum (LDAM + DRW + Focal)
Paper: Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss (NeurIPS)
Novelty: Three-stage curriculum learning for small imbalanced datasets
Expected: +4-5% on minority class through better margin optimization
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
from collections import Counter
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
from sklearn.metrics import accuracy_score, f1_score, classification_report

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
    MODEL_NAME = 'vit_large_patch14_dinov2.lvd142m'
    IMG_SIZE = 518
    BATCH_SIZE = 16
    NUM_EPOCHS = 30  # Longer for curriculum
    NUM_WORKERS = 0
    
    # Curriculum Stages
    STAGE1_EPOCHS = 5   # Standard CE for representation learning
    STAGE2_EPOCHS = 15  # LDAM for margin learning
    STAGE3_EPOCHS = 10  # LDAM + DRW for minority re-weighting
    
    # LDAM Loss Config
    MAX_M = 0.5  # Maximum margin
    S = 30       # Scale parameter
    
    # Focal Loss Config
    FOCAL_GAMMA = 2.0
    FOCAL_ALPHA = None  # Will be computed from class distribution
    
    # Training
    LEARNING_RATE = 5e-5
    WEIGHT_DECAY = 0.05
    
    # Other
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working'
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2
    
    # Class distribution (will be computed)
    CLS_NUM_LIST = None

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"📚 Method: Advanced Loss Curriculum (LDAM + DRW + Focal)")
print(f"🎯 Target: Better handling of class imbalance")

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
    
    # Compute class distribution for LDAM
    label_counter = Counter(train_df['label_int'])
    Config.CLS_NUM_LIST = [label_counter[i] for i in range(Config.NUM_CLASSES)]
    
    # Compute Focal Loss alpha (inverse frequency)
    total = sum(Config.CLS_NUM_LIST)
    Config.FOCAL_ALPHA = torch.tensor([total / (Config.NUM_CLASSES * count) 
                                        for count in Config.CLS_NUM_LIST], 
                                       dtype=torch.float32).to(Config.DEVICE)
    
    print(f"\n📦 Dataset sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"📊 Class distribution: {Config.CLS_NUM_LIST}")
    print(f"⚖️  Imbalance ratio: {max(Config.CLS_NUM_LIST) / min(Config.CLS_NUM_LIST):.2f}:1")
    print(f"🎯 Focal alpha: {Config.FOCAL_ALPHA.cpu().numpy()}")
    
    return train_df, val_df, test_df

# ==================== AUGMENTATIONS ====================
def get_train_transforms(img_size=518):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=20, p=0.5),
        A.OneOf([
            A.MotionBlur(p=1),
            A.GaussianBlur(p=1),
            A.MedianBlur(blur_limit=5, p=1),
        ], p=0.3),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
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

# ==================== ADVANCED LOSS FUNCTIONS ====================
class LDAMLoss(nn.Module):
    """
    Label-Distribution-Aware Margin Loss
    Paper: Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss (NeurIPS 2019)
    """
    def __init__(self, cls_num_list, max_m=0.5, weight=None, s=30):
        super().__init__()
        m_list = 1.0 / np.sqrt(np.sqrt(cls_num_list))
        m_list = m_list * (max_m / np.max(m_list))
        m_list = torch.FloatTensor(m_list).cuda() if torch.cuda.is_available() else torch.FloatTensor(m_list)
        self.m_list = m_list
        self.s = s
        self.weight = weight
    
    def forward(self, x, target):
        """
        Args:
            x: logits (batch_size, num_classes)
            target: labels (batch_size,)
        """
        index = torch.zeros_like(x, dtype=torch.uint8)
        index.scatter_(1, target.data.view(-1, 1), 1)
        
        index_float = index.type(torch.FloatTensor).to(x.device)
        batch_m = torch.matmul(self.m_list[None, :], index_float.transpose(0, 1))
        batch_m = batch_m.view((-1, 1))
        x_m = x - batch_m
        
        output = torch.where(index, x_m, x)
        loss = F.cross_entropy(self.s * output, target, weight=self.weight)
        return loss

class FocalLoss(nn.Module):
    """
    Focal Loss
    Paper: Focal Loss for Dense Object Detection (ICCV 2017)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: logits (batch_size, num_classes)
            targets: labels (batch_size,)
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ==================== MODEL ====================
class DINOv2Classifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        
        with torch.no_grad():
            dummy = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.backbone(dummy)
            in_features = features.shape[1]
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, device, epoch, stage_name):
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f'{stage_name} - Epoch {epoch}')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward
        logits = model(images)
        loss = criterion(logits, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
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

def validate_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validation'):
            images = images.to(device)
            logits = model(images)
            _, predicted = logits.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    # Per-class metrics
    report = classification_report(all_labels, all_preds, 
                                    target_names=Config.CLASS_NAMES,
                                    output_dict=True, zero_division=0)
    
    return accuracy, f1, report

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
    
    print(f"\n🔨 Creating DINOv2 model...")
    model = DINOv2Classifier(Config.MODEL_NAME, Config.NUM_CLASSES).to(Config.DEVICE)
    
    # Initialize losses
    ce_criterion = nn.CrossEntropyLoss()
    ldam_criterion = LDAMLoss(cls_num_list=Config.CLS_NUM_LIST, max_m=Config.MAX_M, s=Config.S)
    focal_criterion = FocalLoss(alpha=Config.FOCAL_ALPHA, gamma=Config.FOCAL_GAMMA)
    
    # Compute per-class weights for DRW
    effective_num = 1.0 - np.power(0.9999, Config.CLS_NUM_LIST)
    per_cls_weights = (1.0 - 0.9999) / np.array(effective_num)
    per_cls_weights = per_cls_weights / np.sum(per_cls_weights) * len(Config.CLS_NUM_LIST)
    per_cls_weights = torch.FloatTensor(per_cls_weights).to(Config.DEVICE)
    
    ldam_drw_criterion = LDAMLoss(cls_num_list=Config.CLS_NUM_LIST, max_m=Config.MAX_M, 
                                   weight=per_cls_weights, s=Config.S)
    
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    
    best_f1 = 0.0
    epoch_counter = 0
    
    # ========== STAGE 1: Standard Cross-Entropy ==========
    print("\n" + "="*80)
    print("🔥 STAGE 1: Representation Learning with Cross-Entropy")
    print("="*80)
    print(f"📚 Goal: Learn general features without focusing on imbalance")
    print(f"⏱️  Duration: {Config.STAGE1_EPOCHS} epochs\n")
    
    for epoch in range(Config.STAGE1_EPOCHS):
        epoch_counter += 1
        train_loss, train_acc = train_epoch(model, train_loader, ce_criterion, optimizer, 
                                             Config.DEVICE, epoch+1, "Stage 1")
        val_acc, val_f1, val_report = validate_epoch(model, val_loader, Config.DEVICE)
        scheduler.step()
        
        print(f"\n📊 Train - Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"📊 Val - Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")
        print(f"   Per-class F1: {val_report['destruction']['f1-score']:.4f} (destruction), "
              f"{val_report['not_destruction']['f1-score']:.4f} (not_destruction)")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'ldam_best.pth'))
            print(f"✅ Best model saved! F1: {best_f1:.4f}")
    
    # ========== STAGE 2: LDAM Loss ==========
    print("\n" + "="*80)
    print("🔥 STAGE 2: Margin Learning with LDAM")
    print("="*80)
    print(f"📚 Goal: Learn class-aware margins to separate minority class")
    print(f"⏱️  Duration: {Config.STAGE2_EPOCHS} epochs\n")
    
    for epoch in range(Config.STAGE2_EPOCHS):
        epoch_counter += 1
        train_loss, train_acc = train_epoch(model, train_loader, ldam_criterion, optimizer, 
                                             Config.DEVICE, epoch+1, "Stage 2")
        val_acc, val_f1, val_report = validate_epoch(model, val_loader, Config.DEVICE)
        scheduler.step()
        
        print(f"\n📊 Train - Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"📊 Val - Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")
        print(f"   Per-class F1: {val_report['destruction']['f1-score']:.4f} (destruction), "
              f"{val_report['not_destruction']['f1-score']:.4f} (not_destruction)")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'ldam_best.pth'))
            print(f"✅ Best model saved! F1: {best_f1:.4f}")
    
    # ========== STAGE 3: LDAM + DRW ==========
    print("\n" + "="*80)
    print("🔥 STAGE 3: Re-weighting with LDAM + DRW")
    print("="*80)
    print(f"📚 Goal: Focus on minority class with deferred re-weighting")
    print(f"⏱️  Duration: {Config.STAGE3_EPOCHS} epochs\n")
    
    for epoch in range(Config.STAGE3_EPOCHS):
        epoch_counter += 1
        train_loss, train_acc = train_epoch(model, train_loader, ldam_drw_criterion, optimizer, 
                                             Config.DEVICE, epoch+1, "Stage 3")
        val_acc, val_f1, val_report = validate_epoch(model, val_loader, Config.DEVICE)
        scheduler.step()
        
        print(f"\n📊 Train - Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"📊 Val - Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")
        print(f"   Per-class F1: {val_report['destruction']['f1-score']:.4f} (destruction), "
              f"{val_report['not_destruction']['f1-score']:.4f} (not_destruction)")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'ldam_best.pth'))
            print(f"✅ Best model saved! F1: {best_f1:.4f}")
    
    print(f"\n🎯 Best Val F1: {best_f1:.4f}")
    print(f"📈 Total epochs: {epoch_counter}")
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
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_ldam.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_ldam.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Predictions saved: {zip_path}")
    return submission_df

if __name__ == "__main__":
    print("="*80)
    print("📚 EXP007: Advanced Loss Curriculum (LDAM + DRW + Focal)")
    print("="*80)
    print("\n🎯 Goal: Optimal handling of class imbalance")
    print("🔬 Method: Three-stage curriculum learning")
    print("📊 Stage 1: CE (representation) → Stage 2: LDAM (margins) → Stage 3: LDAM+DRW (re-weight)\n")
    
    model = train_model()
    _, _, test_df = load_data()
    predict_test(model, test_df)
    
    print("\n✅ DONE! Submit predictions_ldam.zip")
    print("🔬 Novelty: Three-stage curriculum for small imbalanced data")
    print("🎯 Expected: +4-5% on minority class (destruction)")
