"""
EXP005: Domain Adversarial Training (DAT) - Author Bias Mitigation
Paper: Domain-Adversarial Training of Neural Networks (Ganin et al.)
Novelty: Gradient Reversal Layer to remove photographer-specific features
Expected: +3-4% through better generalization (solves data leakage)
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
    MODEL_NAME = 'vit_base_patch14_dinov2.lvd142m'  # DINOv2-Base for speed
    IMG_SIZE = 518
    BATCH_SIZE = 16
    NUM_EPOCHS = 20
    NUM_WORKERS = 0
    
    # DAT Config - CRITICAL PARAMETERS
    LAMBDA_DOMAIN = 0.1  # Start small, grow gradually
    LAMBDA_SCHEDULE = 'progressive'  # 'fixed' or 'progressive'
    DOMAIN_HIDDEN_DIM = 256
    
    # Training
    LEARNING_RATE = 5e-5  # Lower for fine-tuning
    WEIGHT_DECAY = 1e-4
    FREEZE_EPOCHS = 5  # Freeze backbone first
    
    # Other
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working'
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2
    
    # Author encoding (will be determined from data)
    NUM_AUTHORS = None  # Set dynamically

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"🎭 Method: Domain Adversarial Training (DAT)")
print(f"⚠️  Target: Remove Author/Photographer Bias")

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
    print("📂 Loading data with Author information...")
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
    
    # Encode Author IDs (CRITICAL for DAT)
    if 'author' in train_df.columns:
        # Combine train + val authors for consistent encoding
        all_authors = pd.concat([train_df['author'], val_df['author']]).unique()
        author_encoder = LabelEncoder()
        author_encoder.fit(all_authors)
        
        train_df['author_id'] = author_encoder.transform(train_df['author'])
        val_df['author_id'] = author_encoder.transform(val_df['author'])
        Config.NUM_AUTHORS = len(all_authors)
        
        print(f"\n📸 Found {Config.NUM_AUTHORS} unique authors/photographers")
        print(f"⚠️  Author overlap between train/val: This is the DATA LEAKAGE we'll fix!")
    else:
        print("\n⚠️  WARNING: No 'author' column found! Using dummy author IDs")
        train_df['author_id'] = 0
        val_df['author_id'] = 0
        Config.NUM_AUTHORS = 1
    
    print(f"\n📦 Dataset sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"📊 Label distribution: {train_df['label'].value_counts().to_dict()}")
    
    return train_df, val_df, test_df

# ==================== AUGMENTATIONS ====================
def get_train_transforms(img_size=518):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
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
    def __init__(self, df, transforms=None, is_test=False, return_author=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test
        self.return_author = return_author
        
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
                if self.return_author:
                    author_id = row.get('author_id', 0)
                    return image, label, author_id
                return image, label
        except:
            dummy_tensor = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            if self.is_test:
                return dummy_tensor, "error.png"
            elif self.return_author:
                return dummy_tensor, 0, 0
            else:
                return dummy_tensor, 0

# ==================== GRADIENT REVERSAL LAYER ====================
class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer (GRL)
    Forward: identity
    Backward: multiply gradient by -lambda
    """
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
    
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)
    
    def set_lambda(self, lambda_):
        self.lambda_ = lambda_

# ==================== DAT MODEL ====================
class DomainAdversarialModel(nn.Module):
    """
    Architecture:
    Image → Feature Extractor (F) → Label Classifier (C) → Label Prediction
                                  ↓
                                  GRL → Domain Discriminator (D) → Author Prediction
    """
    def __init__(self, model_name, num_classes, num_authors, hidden_dim=256):
        super().__init__()
        
        print(f"🔨 Building DAT model with {num_authors} author domains...")
        
        # Feature Extractor (F) - DINOv2 backbone
        self.feature_extractor = timm.create_model(model_name, pretrained=True, num_classes=0)
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.feature_extractor(dummy_input)
            in_features = features.shape[1]
        
        print(f"✅ Feature dim: {in_features}")
        
        # Label Classifier (C)
        self.label_classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes)
        )
        
        # Gradient Reversal Layer
        self.grl = GradientReversalLayer(lambda_=Config.LAMBDA_DOMAIN)
        
        # Domain Discriminator (D) - Predicts Author ID
        self.domain_discriminator = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_authors)
        )
        
        print(f"🎭 Domain Discriminator: {in_features} → {hidden_dim} → {num_authors} authors")
        
    def forward(self, x, alpha=1.0):
        """
        Args:
            x: input images
            alpha: lambda for GRL (controls domain adversarial strength)
        Returns:
            label_logits, domain_logits
        """
        # Extract features
        features = self.feature_extractor(x)
        
        # Label classification (normal path)
        label_logits = self.label_classifier(features)
        
        # Domain classification (adversarial path with GRL)
        self.grl.set_lambda(alpha)
        reversed_features = self.grl(features)
        domain_logits = self.domain_discriminator(reversed_features)
        
        return label_logits, domain_logits
    
    def predict(self, x):
        """Inference mode - only return label prediction"""
        features = self.feature_extractor(x)
        label_logits = self.label_classifier(features)
        return label_logits

# ==================== TRAINING ====================
def compute_lambda_schedule(epoch, total_epochs, schedule='progressive'):
    """Compute lambda for GRL based on schedule"""
    if schedule == 'fixed':
        return Config.LAMBDA_DOMAIN
    elif schedule == 'progressive':
        # Gradually increase from 0 to Config.LAMBDA_DOMAIN
        p = epoch / total_epochs
        return 2.0 / (1.0 + np.exp(-10 * p)) - 1.0
    return Config.LAMBDA_DOMAIN

def train_epoch(model, loader, label_criterion, domain_criterion, optimizer, device, epoch, total_epochs):
    model.train()
    
    running_label_loss = 0.0
    running_domain_loss = 0.0
    correct_label = 0
    correct_domain = 0
    total = 0
    
    # Compute lambda for this epoch
    lambda_value = compute_lambda_schedule(epoch, total_epochs, Config.LAMBDA_SCHEDULE)
    
    pbar = tqdm(loader, desc=f'Training (λ={lambda_value:.4f})')
    for images, labels, author_ids in pbar:
        images = images.to(device)
        labels = labels.to(device)
        author_ids = author_ids.to(device)
        
        # Forward pass with DAT
        label_logits, domain_logits = model(images, alpha=lambda_value)
        
        # Compute losses
        label_loss = label_criterion(label_logits, labels)
        domain_loss = domain_criterion(domain_logits, author_ids)
        
        # Total loss = Label Loss + Domain Loss
        # Note: GRL already handles the adversarial nature
        total_loss = label_loss + domain_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Metrics
        running_label_loss += label_loss.item() * images.size(0)
        running_domain_loss += domain_loss.item() * images.size(0)
        
        _, pred_labels = label_logits.max(1)
        _, pred_domains = domain_logits.max(1)
        
        total += labels.size(0)
        correct_label += pred_labels.eq(labels).sum().item()
        correct_domain += pred_domains.eq(author_ids).sum().item()
        
        pbar.set_postfix({
            'L_label': label_loss.item(),
            'L_domain': domain_loss.item(),
            'acc_label': 100. * correct_label / total,
            'acc_domain': 100. * correct_domain / total
        })
    
    return (running_label_loss / total, running_domain_loss / total,
            100. * correct_label / total, 100. * correct_domain / total)

def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            
            # Only use label prediction
            label_logits = model.predict(images)
            loss = criterion(label_logits, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = label_logits.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(all_labels)
    epoch_acc = accuracy_score(all_labels, all_preds) * 100
    epoch_f1 = f1_score(all_labels, all_preds, average='macro')
    return epoch_loss, epoch_acc, epoch_f1

# ==================== MAIN ====================
def train_model():
    train_df, val_df, test_df = load_data()
    
    # Training dataset with author IDs
    train_dataset = NakbaDataset(train_df, transforms=get_train_transforms(Config.IMG_SIZE), 
                                  return_author=True)
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, 
                              num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    # Validation dataset (no author needed for validation)
    val_dataset = NakbaDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, 
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    print(f"\n🔨 Creating Domain Adversarial Model...")
    model = DomainAdversarialModel(
        Config.MODEL_NAME, 
        Config.NUM_CLASSES, 
        Config.NUM_AUTHORS,
        Config.DOMAIN_HIDDEN_DIM
    ).to(Config.DEVICE)
    
    # Criteria
    label_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    
    # Stage 1: Freeze feature extractor
    print(f"\n🔒 Stage 1: Freeze feature extractor for {Config.FREEZE_EPOCHS} epochs...")
    for param in model.feature_extractor.parameters():
        param.requires_grad = False
    
    best_f1 = 0.0
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f"\n{'='*70}\nEpoch {epoch+1}/{Config.NUM_EPOCHS}\n{'='*70}")
        
        # Unfreeze after FREEZE_EPOCHS
        if epoch == Config.FREEZE_EPOCHS:
            print("🔓 Unfreezing feature extractor...")
            for param in model.feature_extractor.parameters():
                param.requires_grad = True
        
        # Train
        label_loss, domain_loss, label_acc, domain_acc = train_epoch(
            model, train_loader, label_criterion, domain_criterion, 
            optimizer, Config.DEVICE, epoch, Config.NUM_EPOCHS
        )
        
        # Validate
        val_loss, val_acc, val_f1 = validate_epoch(model, val_loader, label_criterion, Config.DEVICE)
        scheduler.step()
        
        print(f"\n📊 Train - Label Loss: {label_loss:.4f} | Label Acc: {label_acc:.2f}%")
        print(f"📊 Train - Domain Loss: {domain_loss:.4f} | Domain Acc: {domain_acc:.2f}%")
        print(f"   ⚠️  Low domain acc = Good! (Model forgetting author style)")
        print(f"📊 Val - Loss: {val_loss:.4f} | Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'dat_best.pth'))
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
            logits = model.predict(images)
            _, predicted = logits.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_images.extend(image_names)
    
    label_map_reverse = {0: 'destruction', 1: 'not_destruction'}
    submission_df = pd.DataFrame({
        'name': all_images,
        'label': [label_map_reverse[pred] for pred in all_preds]
    })
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_dat.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_dat.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Predictions saved: {zip_path}")
    return submission_df

if __name__ == "__main__":
    print("="*80)
    print("🎭 EXP005: Domain Adversarial Training (DAT)")
    print("="*80)
    print("\n🎯 Goal: Remove photographer/author bias through adversarial learning")
    print("🔬 Method: Gradient Reversal Layer + Domain Discriminator")
    print("📊 Expected: Better generalization on private test (no author leak)\n")
    
    model = train_model()
    _, _, test_df = load_data()
    predict_test(model, test_df)
    
    print("\n✅ DONE! Submit predictions_dat.zip")
    print("🔬 Novelty: Author-invariant features via adversarial training")
    print("🎯 Expected: +3-4% through data leakage mitigation")
