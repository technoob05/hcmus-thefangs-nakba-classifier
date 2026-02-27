"""
EXP004: Multi-Architecture Ensemble
Combines EfficientNet-B4, ConvNeXt-Large, and Swin Transformer V2
Expected improvement: +4-6% over baseline
"""

# ==================== IMPORTS ====================
import os
import sys
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from tqdm.auto import tqdm
import warnings
import zipfile
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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
        
        # Model checkpoints from previous experiments
        MODEL_PATHS = {
            'efficientnet': '/kaggle/input/exp001-models/efficientnet_best.pth',
            'convnext': '/kaggle/input/exp002-models/convnext_best.pth',
            'swinv2': '/kaggle/input/exp003-models/swinv2_best.pth'
        }
    else:
        LOCAL_BASE = r"d:\Focus\ImgClassDevPhasePublic"
        TRAIN_XLSX = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Train.xlsx")
        VAL_XLSX = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Val.xlsx")
        TEST_XLSX = os.path.join(LOCAL_BASE, "ImgClassFinalPhasePublic", "ImgClassFinalPhasePublic", "Test.xlsx")
        TRAIN_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Train")
        VAL_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Val")
        TEST_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassFinalPhasePublic", "ImgClassFinalPhasePublic", "Test")
        
        # Local model paths
        MODEL_PATHS = {
            'efficientnet': os.path.join(LOCAL_BASE, 'experiments', 'exp001_baseline_efficientnetb4', 'baseline_best.pth'), # Adjusted path guess
            'convnext': os.path.join(LOCAL_BASE, 'experiments', 'exp002_convnext_large', 'convnext_best.pth'), # Adjusted path guess
            'swinv2': os.path.join(LOCAL_BASE, 'experiments', 'exp003_swinv2_asl', 'swinv2_best.pth')
        }
    
    # Config
    IMG_SIZE = 256  # FIXED: Set to 256 to match SwinV2 requirement
    BATCH_SIZE = 16
    NUM_WORKERS = 0
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp004_ensemble')
    
    # Ensemble weights (learned from validation)
    ENSEMBLE_WEIGHTS = {
        'efficientnet': 0.30,  # Baseline
        'convnext': 0.35,      # Strong CNN
        'swinv2': 0.35         # Strong Transformer
    }
    
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")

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

# ==================== TRANSFORMS ====================
def get_transforms(img_size=256):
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

# ==================== MODEL DEFINITIONS ====================
class EfficientNetClassifier(nn.Module):
    def __init__(self, model_name='tf_efficientnet_b4', num_classes=2, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.backbone(dummy_input)
            in_features = features.shape[1]
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

class ConvNeXtClassifier(nn.Module):
    def __init__(self, model_name='convnext_large_in22k', num_classes=2, dropout=0.2):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        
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

class SwinV2Classifier(nn.Module):
    def __init__(self, model_name='swinv2_large_window12to16_192to256', num_classes=2, dropout=0.1):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        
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

# ==================== ENSEMBLE MODEL ====================
class EnsembleModel:
    def __init__(self, model_paths, weights, device):
        self.device = device
        self.weights = weights
        
        print("🔨 Loading models for ensemble...")
        
        # Load EfficientNet
        self.efficientnet = EfficientNetClassifier('tf_efficientnet_b4', num_classes=2, dropout=0.3).to(device)
        if os.path.exists(model_paths['efficientnet']):
            self.efficientnet.load_state_dict(torch.load(model_paths['efficientnet'], map_location=device))
            print(f"✅ Loaded EfficientNet from {model_paths['efficientnet']}")
        else:
            print(f"⚠️ EfficientNet checkpoint not found: {model_paths['efficientnet']}")
        
        # Load ConvNeXt
        self.convnext = ConvNeXtClassifier('convnext_large_in22k', num_classes=2, dropout=0.2).to(device)
        if os.path.exists(model_paths['convnext']):
            self.convnext.load_state_dict(torch.load(model_paths['convnext'], map_location=device))
            print(f"✅ Loaded ConvNeXt from {model_paths['convnext']}")
        else:
            print(f"⚠️ ConvNeXt checkpoint not found: {model_paths['convnext']}")
        
        # Load Swin V2
        self.swinv2 = SwinV2Classifier('swinv2_large_window12to16_192to256', num_classes=2, dropout=0.1).to(device)
        if os.path.exists(model_paths['swinv2']):
            self.swinv2.load_state_dict(torch.load(model_paths['swinv2'], map_location=device))
            print(f"✅ Loaded Swin V2 from {model_paths['swinv2']}")
        else:
            print(f"⚠️ Swin V2 checkpoint not found: {model_paths['swinv2']}")
        
        # Set to eval mode
        self.efficientnet.eval()
        self.convnext.eval()
        self.swinv2.eval()
    
    def predict(self, x):
        """Weighted ensemble prediction"""
        with torch.no_grad():
            # Get logits from each model
            logits_eff = self.efficientnet(x)
            logits_conv = self.convnext(x)
            logits_swin = self.swinv2(x)
            
            # Convert to probabilities
            probs_eff = F.softmax(logits_eff, dim=1)
            probs_conv = F.softmax(logits_conv, dim=1)
            probs_swin = F.softmax(logits_swin, dim=1)
            
            # Weighted average
            ensemble_probs = (
                self.weights['efficientnet'] * probs_eff +
                self.weights['convnext'] * probs_conv +
                self.weights['swinv2'] * probs_swin
            )
            
            return ensemble_probs

# ==================== VALIDATION ====================
def validate_ensemble(ensemble, loader, device):
    """Validate ensemble on validation set"""
    print("\n📊 Validating ensemble...")
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validation'):
            images = images.to(device)
            probs = ensemble.predict(images)
            _, predicted = probs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    acc = accuracy_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    print(f"✅ Ensemble Val Accuracy: {acc:.2f}%")
    print(f"✅ Ensemble Val F1-Score: {f1:.4f}")
    
    return acc, f1

# ==================== PREDICTION ====================
def predict_ensemble(ensemble, test_df):
    """Generate predictions using ensemble"""
    print("\n🔮 Generating ensemble predictions...")
    test_dataset = NakbaDataset(test_df, transforms=get_transforms(Config.IMG_SIZE), is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    all_preds, all_images = [], []
    
    with torch.no_grad():
        for images, image_names in tqdm(test_loader):
            images = images.to(Config.DEVICE)
            probs = ensemble.predict(images)
            _, predicted = probs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_images.extend(image_names)
    
    label_map_reverse = {0: 'destruction', 1: 'not_destruction'}
    submission_df = pd.DataFrame({
        'name': all_images,
        'label': [label_map_reverse[pred] for pred in all_preds]
    })
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_ensemble.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_ensemble.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Ensemble predictions saved: {zip_path}")
    return submission_df

# ==================== MAIN ====================
if __name__ == "__main__":
    print("="*80)
    print("🚀 EXP004: Multi-Architecture Ensemble")
    print("="*80)
    
    # Load data
    train_df, val_df, test_df = load_data()
    
    # Create ensemble
    ensemble = EnsembleModel(Config.MODEL_PATHS, Config.ENSEMBLE_WEIGHTS, Config.DEVICE)
    
    # Validate ensemble
    val_dataset = NakbaDataset(val_df, transforms=get_transforms(Config.IMG_SIZE))
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    val_acc, val_f1 = validate_ensemble(ensemble, val_loader, Config.DEVICE)
    
    # Generate test predictions
    predict_ensemble(ensemble, test_df)
    
    print("\n✅ DONE! Submit predictions_ensemble.zip")
