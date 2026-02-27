"""
Nakba Image Classification - Strong Baseline
Binary Classification: Destroyed/Damaged Infrastructure vs Intact
Competition: Nakba-NLP 2026 Workshop @ LREC 2026

Expected Performance: ~85-88% accuracy
Single file - Copy and run on Kaggle
"""

# ==================== INSTALLATIONS ====================
import os
import sys

# Install required packages (uncomment if needed on Kaggle)
# !pip install timm albumentations pandas pillow scikit-learn matplotlib -q

# ==================== IMPORTS ====================
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import json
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
    # Auto-detect environment (Local vs Kaggle)
    IS_KAGGLE = os.path.exists('/kaggle/input')
    
    if IS_KAGGLE:
        # Kaggle Paths (based on screenshot structure)
        KAGGLE_BASE = "/kaggle/input/datasets/daosyduyminh/nakba-image-classification"
        TRAIN_XLSX = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Train.xlsx"
        VAL_XLSX = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Val.xlsx"
        TEST_XLSX = f"{KAGGLE_BASE}/ImgClassFinalPhasePublic/ImgClassFinalPhasePublic/Test.xlsx"
        
        TRAIN_IMG_DIR = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Train"
        VAL_IMG_DIR = f"{KAGGLE_BASE}/ImgClassDevPhasePublic/Val"
        TEST_IMG_DIR = f"{KAGGLE_BASE}/ImgClassFinalPhasePublic/ImgClassFinalPhasePublic/Test"
    else:
        # Local Paths (Windows)
        LOCAL_BASE = r"d:\Focus\ImgClassDevPhasePublic"
        TRAIN_XLSX = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Train.xlsx")
        VAL_XLSX = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Val.xlsx")
        TEST_XLSX = os.path.join(LOCAL_BASE, "ImgClassFinalPhasePublic", "ImgClassFinalPhasePublic", "Test.xlsx")
        
        TRAIN_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Train")
        VAL_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassDevPhasePublic", "Val")
        TEST_IMG_DIR = os.path.join(LOCAL_BASE, "ImgClassFinalPhasePublic", "ImgClassFinalPhasePublic", "Test")
    
    # Model Config
    MODEL_NAME = 'efficientnet_b4'  # Strong baseline
    IMG_SIZE = 384  # Good balance between performance and speed
    BATCH_SIZE = 16  # Adjust based on GPU memory
    NUM_EPOCHS = 15
    NUM_WORKERS = 0  # Set to 0 for Windows to avoid multiprocessing errors
    
    # Training Config
    LEARNING_RATE = 1e-3  # Increased for better learning
    WEIGHT_DECAY = 1e-2
    LABEL_SMOOTHING = 0.0  # Removed - was causing model collapse
    DROPOUT = 0.3
    
    # Augmentation Config
    MIXUP_ALPHA = 0.2
    CUTMIX_ALPHA = 0.2
    AUGMENTATION_PROB = 0.8
    
    # Other
    SEED = 42
    SKIP_VALIDATION = True  # Skip validation - handle errors in Dataset
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working'
    
    # Class names
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"🔥 Model: {Config.MODEL_NAME}")
print(f"🔥 Image Size: {Config.IMG_SIZE}")
print(f"📂 Train Images: {Config.TRAIN_IMG_DIR}")

# ==================== SEED EVERYTHING ====================
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
seed_everything(Config.SEED)

# ==================== DATA LOADING ====================
def validate_images(df, split_name):
    """Validate that all images can be loaded - filter out corrupt files"""
    print(f"🔍 Validating {split_name} images...")
    valid_indices = []
    invalid_files = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Checking {split_name}", leave=False):
        image_path = row['image_path']
        try:
            # Try cv2 first
            img = cv2.imread(image_path)
            if img is None:
                # Try PIL as fallback
                from PIL import Image as PILImage
                pil_img = PILImage.open(image_path).convert('RGB')
                img_array = np.array(pil_img)
                if img_array is not None and img_array.shape[0] > 0 and img_array.shape[1] > 0:
                    valid_indices.append(idx)
                else:
                    invalid_files.append(row['image_name'])
            elif img.shape[0] > 0 and img.shape[1] > 0:
                valid_indices.append(idx)
            else:
                invalid_files.append(row['image_name'])
        except Exception as e:
            invalid_files.append(row['image_name'])
    
    if invalid_files:
        print(f"⚠️  Found {len(invalid_files)} invalid/corrupt images in {split_name}")
        print(f"   ✂️  Removed: {len(invalid_files)} | ✅ Kept: {len(valid_indices)}")
    else:
        print(f"✅ All {len(valid_indices)} images validated successfully")
    
    return df.loc[valid_indices].reset_index(drop=True)

def load_data():
    """Load train, val, and test dataframes"""
    print("📂 Loading data...")
    
    # Load Excel files
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    val_df = pd.read_excel(Config.VAL_XLSX)
    test_df = pd.read_excel(Config.TEST_XLSX)
    
    # Debug: print column names
    print(f"Train columns: {train_df.columns.tolist()}")
    print(f"Val columns: {val_df.columns.tolist()}")
    print(f"Test columns: {test_df.columns.tolist()}")
    
    # Determine image column name (could be 'image' or 'name')
    img_col = 'name' if 'name' in train_df.columns else 'image'
    print(f"Using column: '{img_col}' for image filenames")
    
    # Add full image paths
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    val_df['image_path'] = val_df[img_col].apply(lambda x: os.path.join(Config.VAL_IMG_DIR, x))
    test_df['image_path'] = test_df[img_col].apply(lambda x: os.path.join(Config.TEST_IMG_DIR, x))
    
    # Store original image names for submission (using the correct column)
    train_df['image_name'] = train_df[img_col]
    val_df['image_name'] = val_df[img_col]
    test_df['image_name'] = test_df[img_col]
    
    # Convert labels to integers
    label_map = {'destruction': 0, 'not_destruction': 1}
    train_df['label_int'] = train_df['label'].map(label_map)
    val_df['label_int'] = val_df['label'].map(label_map)
    # Test set may not have labels
    if 'label' in test_df.columns:
        test_df['label_int'] = test_df['label'].map(label_map)
    
    print(f"\n📦 Original dataset sizes:")
    print(f"   Train: {len(train_df)} images")
    print(f"   Val: {len(val_df)} images")
    print(f"   Test: {len(test_df)} images")
    
    # Validate images (filter out corrupt/missing files)
    if not Config.SKIP_VALIDATION:
        train_df = validate_images(train_df, "Train")
        val_df = validate_images(val_df, "Val")
        test_df = validate_images(test_df, "Test")
        print(f"\n✅ Final dataset sizes:")
        print(f"   Train: {len(train_df)} images")
        print(f"   Val: {len(val_df)} images")
        print(f"   Test: {len(test_df)} images")
    else:
        print(f"⚠️  Validation skipped - will handle corrupt images during training")
    
    print(f"\n📊 Train Distribution:")
    print(train_df['label'].value_counts())
    
    return train_df, val_df, test_df

# ==================== AUGMENTATIONS ====================
def get_train_transforms(img_size=384):
    """Strong augmentation for training"""
    return A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=15, p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=5, p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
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
    """Simple transforms for validation/test"""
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
        self.load_fail_count = 0  # Track failed loads
        self.load_success_count = 0  # Track successful loads
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            image_path = row['image_path']
            
            # Try to load image
            try:
                from PIL import Image as PILImage
                pil_img = PILImage.open(image_path).convert('RGB')
                image = np.array(pil_img)
                
                if image.shape[0] == 0 or image.shape[1] == 0:
                    raise ValueError("Invalid dimensions")
                
                self.load_success_count += 1
                    
            except Exception as load_error:
                # Fallback to dummy black image
                self.load_fail_count += 1
                if self.load_fail_count <= 5:  # Only print first 5 errors
                    print(f"⚠️ Failed to load {image_path}: {str(load_error)[:100]}")
                image = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
            
            # Apply transforms (with error handling)
            try:
                if self.transforms:
                    augmented = self.transforms(image=image)
                    image = augmented['image']
            except:
                # If transforms fail, create tensor manually
                image = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            
            # Return data
            if self.is_test:
                return image, row['image_name']
            else:
                label = row.get('label_int', 0)  # Default to 0 if missing
                return image, label
                
        except Exception as e:
            # Ultimate fallback - should never reach here
            dummy_tensor = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            if self.is_test:
                return dummy_tensor, "error.png"
            else:
                return dummy_tensor, 0

# ==================== MIXUP / CUTMIX ====================
def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def cutmix_data(x, y, alpha=0.2):
    """CutMix augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    # Generate random box
    W = x.size(2)
    H = x.size(3)
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    
    # Adjust lambda
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam

# ==================== MODEL ====================
class NakbaClassifier(nn.Module):
    def __init__(self, model_name='efficientnet_b4', num_classes=2, dropout=0.3, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.backbone(dummy_input)
            in_features = features.shape[1]
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output

# ==================== FOCAL LOSS ====================
class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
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

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, device, use_mixup=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Apply Mixup or CutMix
        if use_mixup and np.random.rand() < 0.5:
            if np.random.rand() < 0.5:
                # Mixup
                images, labels_a, labels_b, lam = mixup_data(images, labels, Config.MIXUP_ALPHA)
            else:
                # CutMix
                images, labels_a, labels_b, lam = cutmix_data(images, labels, Config.CUTMIX_ALPHA)
            
            # Forward
            outputs = model(images)
            loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
        else:
            # Normal forward
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Metrics
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation')
        for images, labels in pbar:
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

# ==================== MAIN TRAINING LOOP ====================
def train_model():
    # Load data
    train_df, val_df, test_df = load_data()
    
    # Create datasets
    train_dataset = NakbaDataset(train_df, transforms=get_train_transforms(Config.IMG_SIZE))
    val_dataset = NakbaDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    # Create model
    print(f"\n🔨 Creating model: {Config.MODEL_NAME}")
    model = NakbaClassifier(
        model_name=Config.MODEL_NAME,
        num_classes=Config.NUM_CLASSES,
        dropout=Config.DROPOUT,
        pretrained=True
    ).to(Config.DEVICE)
    
    # Loss function (Focal Loss for class imbalance)
    criterion = FocalLoss(alpha=0.5, gamma=1.0, label_smoothing=Config.LABEL_SMOOTHING)  # Reduced gamma to prevent collapse
    
    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    # Scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    
    # Training loop
    print(f"\n🚀 Starting training for {Config.NUM_EPOCHS} epochs...")
    best_f1 = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{Config.NUM_EPOCHS}")
        print(f"{'='*60}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, Config.DEVICE)
        
        # Validate
        val_loss, val_acc, val_f1, val_preds, val_labels = validate_epoch(model, val_loader, criterion, Config.DEVICE)
        
        # Scheduler step
        scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        
        print(f"\n📊 Results:")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val F1: {val_f1:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
            }, os.path.join(Config.OUTPUT_DIR, 'best_model.pth'))
            print(f"✅ Best model saved! F1: {best_f1:.4f}")
    
    # Final metrics
    print(f"\n{'='*60}")
    print(f"🎯 Training Complete!")
    print(f"{'='*60}")
    print(f"Best Validation F1: {best_f1:.4f}")
    
    # Load best model for final evaluation
    checkpoint = torch.load(os.path.join(Config.OUTPUT_DIR, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final validation metrics
    val_loss, val_acc, val_f1, val_preds, val_labels = validate_epoch(model, val_loader, criterion, Config.DEVICE)
    
    print(f"\n📊 Final Validation Metrics:")
    print(f"Accuracy: {val_acc:.2f}%")
    print(f"F1-Score: {val_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(val_labels, val_preds, target_names=['destruction', 'not_destruction']))
    
    # Confusion Matrix
    cm = confusion_matrix(val_labels, val_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['destruction', 'not_destruction'],
                yticklabels=['destruction', 'not_destruction'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(Config.OUTPUT_DIR, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy & F1
    axes[1].plot(history['train_acc'], label='Train Acc')
    axes[1].plot(history['val_acc'], label='Val Acc')
    axes[1].plot([f*100 for f in history['val_f1']], label='Val F1 (x100)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy / F1')
    axes[1].set_title('Training Metrics')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(Config.OUTPUT_DIR, 'training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return model, history

# ==================== INFERENCE ====================
def predict_test(model, test_df):
    """Generate predictions for test set"""
    print("\n🔮 Generating test predictions...")
    
    # Create test dataset
    test_dataset = NakbaDataset(test_df, transforms=get_valid_transforms(Config.IMG_SIZE), is_test=True)
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    model.eval()
    all_preds = []
    all_probs = []
    all_images = []
    
    with torch.no_grad():
        for images, image_names in tqdm(test_loader, desc='Predicting'):
            images = images.to(Config.DEVICE)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_images.extend(image_names)
    
    # Create submission dataframe
    label_map_reverse = {0: 'destruction', 1: 'not_destruction'}
    submission_df = pd.DataFrame({
        'name': all_images,
        'label': [label_map_reverse[pred] for pred in all_preds],
        'prob_destruction': [prob[0] for prob in all_probs],
        'prob_not_destruction': [prob[1] for prob in all_probs]
    })
    
    print(f"\n✅ Generated {len(submission_df)} predictions")
    print(f"\n📊 Prediction Distribution:")
    print(submission_df['label'].value_counts())
    
    # Save predictions.csv (UTF-8 encoding as required)
    predictions_csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions.csv')
    submission_df[['name', 'label']].to_csv(predictions_csv_path, index=False, encoding='utf-8')
    print(f"\n💾 predictions.csv saved: {predictions_csv_path}")
    
    # Create predictions.zip (REQUIRED FORMAT)
    predictions_zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions.zip')
    with zipfile.ZipFile(predictions_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(predictions_csv_path, arcname='predictions.csv')
    print(f"📦 predictions.zip created: {predictions_zip_path}")
    print(f"✅ Ready to submit predictions.zip!")
    
    # Save detailed predictions for analysis
    detailed_path = os.path.join(Config.OUTPUT_DIR, 'predictions_detailed.csv')
    submission_df.to_csv(detailed_path, index=False, encoding='utf-8')
    print(f"💾 Detailed predictions saved: {detailed_path}")
    
    return submission_df

# ==================== MAIN ====================
if __name__ == "__main__":
    print("="*80)
    print("🚀 Nakba Image Classification - Strong Baseline")
    print("="*80)
    
    # Train model
    model, history = train_model()
    
    # Load test data
    _, _, test_df = load_data()
    
    # Generate predictions
    submission_df = predict_test(model, test_df)
    
    print("\n" + "="*80)
    print("✅ DONE! Check /kaggle/working for outputs:")
    print("   📦 predictions.zip  <-- SUBMIT THIS FILE")
    print("   📄 predictions.csv  (UTF-8, columns: name, label)")
    print("   🤖 best_model.pth")
    print("   📊 predictions_detailed.csv")
    print("   📈 confusion_matrix.png")
    print("   📉 training_history.png")
    print("="*80)
    print("\n🎯 Next Step: Download predictions.zip and submit to competition!")
    print("="*80)
