"""
EXP004: Supervised Contrastive Learning (SupCon)
Paper: Supervised Contrastive Learning (Khosla et al., NeurIPS 2020)
Novelty: 2-stage training - SupCon pretraining → Linear probing
Expected: +5-6% through better feature representations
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
    MODEL_NAME = 'tf_efficientnet_b4'  # Fast and effective
    IMG_SIZE = 384
    BATCH_SIZE = 32  # Larger for contrastive learning
    NUM_WORKERS = 0
    
    # SupCon Config
    TEMPERATURE = 0.07  # Contrastive temperature
    PROJECTION_DIM = 128  # Projection head dimension
    
    # Two-stage training
    STAGE1_EPOCHS = 15  # SupCon pretraining
    STAGE2_EPOCHS = 10  # Linear probing
    
    # Stage 1: SupCon
    SUPCON_LR = 1e-3
    SUPCON_WD = 1e-4
    
    # Stage 2: Linear
    LINEAR_LR = 5e-3
    LINEAR_WD = 0.0
    
    # Other
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working'
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"🎯 Method: Supervised Contrastive Learning (2-stage)")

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
def get_train_transforms(img_size=384):
    """Strong augmentation for contrastive learning"""
    return A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.6, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.2, scale_limit=0.2, rotate_limit=30, p=0.7),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2, p=0.8),
        A.GaussianBlur(blur_limit=7, p=0.5),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.5),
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
                image = self.transforms(image=image)['image']
            
            if self.is_test:
                return image, row['image_name']
            else:
                label = row.get('label_int', 0)
                return image, label
        except:
            dummy_tensor = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            return (dummy_tensor, "error.png") if self.is_test else (dummy_tensor, 0)

# ==================== SUPCON LOSS ====================
class SupConLoss(nn.Module):
    """Supervised Contrastive Learning Loss (Khosla et al., NeurIPS 2020)"""
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, features, labels):
        """
        Args:
            features: [batch_size, projection_dim] - L2 normalized
            labels: [batch_size]
        """
        device = features.device
        batch_size = features.shape[0]
        
        # Normalize features
        features = F.normalize(features, p=2, dim=1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(features, features.T) / self.temperature  # [batch, batch]
        
        # Create mask for positive pairs (same class)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)  # [batch, batch]
        
        # Mask out self-contrast (diagonal)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # Compute log_prob
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True))
        
        # Compute mean of log-likelihood over positive pairs
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1).clamp(min=1e-8)
        
        # Loss
        loss = -mean_log_prob_pos.mean()
        return loss

# ==================== MODEL ====================
class SupConModel(nn.Module):
    """Encoder + Projection Head for SupCon"""
    def __init__(self, model_name='tf_efficientnet_b4', projection_dim=128):
        super().__init__()
        
        # Encoder (backbone)
        self.encoder = timm.create_model(model_name, pretrained=True, num_classes=0)
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.encoder(dummy_input)
            in_features = features.shape[1]
        
        # Projection head (2-layer MLP)
        self.projection_head = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.ReLU(),
            nn.Linear(in_features, projection_dim)
        )
        
        self.in_features = in_features
        
    def forward(self, x):
        # Encoder features
        features = self.encoder(x)
        
        # Project to contrastive space
        projections = self.projection_head(features)
        
        return features, projections

class LinearClassifier(nn.Module):
    """Linear classifier on top of frozen encoder"""
    def __init__(self, in_features, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
        
    def forward(self, features):
        return self.fc(features)

# ==================== STAGE 1: SUPCON TRAINING ====================
def train_supcon_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(loader, desc='SupCon Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Get projections
        _, projections = model(images)
        
        # SupCon loss
        loss = criterion(projections, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        pbar.set_postfix({'supcon_loss': loss.item()})
    
    return running_loss / len(loader.dataset)

# ==================== STAGE 2: LINEAR PROBING ====================
def train_linear_epoch(encoder, classifier, loader, criterion, optimizer, device):
    encoder.eval()  # Freeze encoder
    classifier.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Linear Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Get features (no grad for encoder)
        with torch.no_grad():
            features, _ = encoder(images)
        
        # Classify
        logits = classifier(features)
        loss = criterion(logits, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})
    
    return running_loss / total, 100. * correct / total

def validate_linear(encoder, classifier, loader, criterion, device):
    encoder.eval()
    classifier.eval()
    
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            
            features, _ = encoder(images)
            logits = classifier(features)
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
    
    train_dataset = NakbaDataset(train_df, transforms=get_train_transforms(Config.IMG_SIZE))
    val_dataset = NakbaDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, 
                              num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, 
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    # ==================== STAGE 1: SupCon Pretraining ====================
    print(f"\n{'='*80}")
    print("STAGE 1: Supervised Contrastive Pretraining")
    print(f"{'='*80}\n")
    
    supcon_model = SupConModel(Config.MODEL_NAME, Config.PROJECTION_DIM).to(Config.DEVICE)
    supcon_criterion = SupConLoss(temperature=Config.TEMPERATURE)
    supcon_optimizer = AdamW(supcon_model.parameters(), lr=Config.SUPCON_LR, weight_decay=Config.SUPCON_WD)
    supcon_scheduler = CosineAnnealingLR(supcon_optimizer, T_max=Config.STAGE1_EPOCHS)
    
    for epoch in range(Config.STAGE1_EPOCHS):
        print(f"\nSupCon Epoch {epoch+1}/{Config.STAGE1_EPOCHS}")
        loss = train_supcon_epoch(supcon_model, train_loader, supcon_criterion, supcon_optimizer, Config.DEVICE)
        supcon_scheduler.step()
        print(f"SupCon Loss: {loss:.4f}")
    
    # Save encoder
    torch.save(supcon_model.encoder.state_dict(), os.path.join(Config.OUTPUT_DIR, 'supcon_encoder.pth'))
    print("\n✅ Stage 1 complete! Encoder saved.")
    
    # ==================== STAGE 2: Linear Probing ====================
    print(f"\n{'='*80}")
    print("STAGE 2: Linear Classification")
    print(f"{'='*80}\n")
    
    # Freeze encoder, train only classifier
    for param in supcon_model.encoder.parameters():
        param.requires_grad = False
    
    linear_classifier = LinearClassifier(supcon_model.in_features, Config.NUM_CLASSES).to(Config.DEVICE)
    linear_criterion = nn.CrossEntropyLoss()
    linear_optimizer = AdamW(linear_classifier.parameters(), lr=Config.LINEAR_LR, weight_decay=Config.LINEAR_WD)
    linear_scheduler = CosineAnnealingLR(linear_optimizer, T_max=Config.STAGE2_EPOCHS)
    
    best_f1 = 0.0
    
    for epoch in range(Config.STAGE2_EPOCHS):
        print(f"\nLinear Epoch {epoch+1}/{Config.STAGE2_EPOCHS}")
        
        train_loss, train_acc = train_linear_epoch(supcon_model, linear_classifier, train_loader, 
                                                    linear_criterion, linear_optimizer, Config.DEVICE)
        val_loss, val_acc, val_f1 = validate_linear(supcon_model, linear_classifier, val_loader, 
                                                     linear_criterion, Config.DEVICE)
        linear_scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'encoder': supcon_model.encoder.state_dict(),
                'classifier': linear_classifier.state_dict()
            }, os.path.join(Config.OUTPUT_DIR, 'supcon_best.pth'))
            print(f"✅ Best model saved! F1: {best_f1:.4f}")
    
    print(f"\n🎯 Best Val F1: {best_f1:.4f}")
    return supcon_model, linear_classifier

def predict_test(encoder, classifier, test_df):
    print("\n🔮 Generating predictions...")
    test_dataset = NakbaDataset(test_df, transforms=get_valid_transforms(Config.IMG_SIZE), is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    encoder.eval()
    classifier.eval()
    all_preds, all_images = [], []
    
    with torch.no_grad():
        for images, image_names in tqdm(test_loader):
            images = images.to(Config.DEVICE)
            features, _ = encoder(images)
            logits = classifier(features)
            _, predicted = logits.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_images.extend(image_names)
    
    label_map_reverse = {0: 'destruction', 1: 'not_destruction'}
    submission_df = pd.DataFrame({
        'name': all_images,
        'label': [label_map_reverse[pred] for pred in all_preds]
    })
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_supcon.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_supcon.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Predictions saved: {zip_path}")
    return submission_df

if __name__ == "__main__":
    print("="*80)
    print("🎯 EXP004: Supervised Contrastive Learning (SupCon)")
    print("="*80)
    
    encoder, classifier = train_model()
    _, _, test_df = load_data()
    predict_test(encoder, classifier, test_df)
    
    print("\n✅ DONE! Submit predictions_supcon.zip")
    print("🔬 Novelty: 2-stage training with contrastive pretraining")
    print("🎯 Expected: Better feature representations for small data")
