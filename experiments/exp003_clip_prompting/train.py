"""
EXP003: CLIP Visual-Text Prompting
Paper: SigLIP/CLIP - Language-Image Pre-training
Novelty: Initialize classifier with text embeddings of disaster descriptions
Expected: +3-4% through semantic understanding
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
from transformers import CLIPModel, CLIPProcessor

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
    
    # CLIP Config
    CLIP_MODEL = 'openai/clip-vit-large-patch14'
    IMG_SIZE = 336  # CLIP optimal
    BATCH_SIZE = 16
    NUM_EPOCHS = 15
    NUM_WORKERS = 0
    
    # Text Prompts for Semantic Initialization
    TEXT_PROMPTS = {
        'destruction': [
            "a photo of destroyed building",
            "rubble and debris from war damage",
            "collapsed infrastructure and ruins",
            "bombed out structures",
            "damaged architecture from conflict"
        ],
        'not_destruction': [
            "an intact building",
            "normal street view with buildings",
            "undamaged infrastructure",
            "regular urban architecture",
            "preserved structures"
        ]
    }
    
    # Training
    FREEZE_BACKBONE = False  # Fine-tune CLIP
    LEARNING_RATE = 5e-6  # Very low LR for CLIP fine-tuning
    WEIGHT_DECAY = 1e-4
    DROPOUT = 0.2
    LABEL_SMOOTHING = 0.1
    
    # Other
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working'
    CLASS_NAMES = ['destruction', 'not_destruction']
    NUM_CLASSES = 2

print(f"🌍 Environment: {'Kaggle' if Config.IS_KAGGLE else 'Local'}")
print(f"🔥 Device: {Config.DEVICE}")
print(f"📝 CLIP Model: {Config.CLIP_MODEL}")
print(f"🎯 Using Text Prompts for semantic initialization")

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
def get_train_transforms(img_size=336):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
        A.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], 
                   std=[0.26862954, 0.26130258, 0.27577711]),  # CLIP normalization
        ToTensorV2(),
    ])

def get_valid_transforms(img_size=336):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], 
                   std=[0.26862954, 0.26130258, 0.27577711]),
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

# ==================== MODEL: CLIP with Text-Initialized Head ====================
class CLIPClassifier(nn.Module):
    def __init__(self, model_name='openai/clip-vit-large-patch14', num_classes=2, dropout=0.2):
        super().__init__()
        
        print(f"🔨 Loading CLIP model: {model_name}")
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Get CLIP image encoder dimension
        hidden_size = self.clip_model.vision_model.config.hidden_size
        print(f"✅ CLIP vision feature dim: {hidden_size}")
        
        # Text-aware classifier initialization
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )
        
        # Initialize classifier with text embeddings
        self._init_with_text_prompts()
        
    def _init_with_text_prompts(self):
        """Initialize classifier weights using CLIP text embeddings"""
        print("🎯 Initializing classifier with text prompts...")
        
        text_features_list = []
        
        for class_name in ['destruction', 'not_destruction']:
            prompts = Config.TEXT_PROMPTS[class_name]
            
            # Get text embeddings for all prompts
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
            with torch.no_grad():
                text_embeds = self.clip_model.get_text_features(**inputs)
                # Average all prompt embeddings for this class
                class_embed = text_embeds.mean(dim=0)
                text_features_list.append(class_embed)
        
        # Stack and normalize
        text_features = torch.stack(text_features_list, dim=0)  # [num_classes, hidden_size]
        text_features = F.normalize(text_features, p=2, dim=1)
        
        # Initialize last linear layer with text features
        with torch.no_grad():
            self.classifier[-1].weight.copy_(text_features)
            self.classifier[-1].bias.zero_()
        
        print("✅ Classifier initialized with semantic text embeddings!")
    
    def forward(self, pixel_values):
        # Get CLIP vision features
        vision_outputs = self.clip_model.vision_model(pixel_values=pixel_values)
        image_embeds = vision_outputs.pooler_output  # [batch, hidden_size]
        
        # Classification
        logits = self.classifier(image_embeds)
        return logits

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping for CLIP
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
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, 
                              num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, 
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    print(f"\n🔨 Creating CLIP model with text-initialized head...")
    model = CLIPClassifier(Config.CLIP_MODEL, Config.NUM_CLASSES, Config.DROPOUT).to(Config.DEVICE)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-7)
    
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
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'clip_best.pth'))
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
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_clip.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_clip.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Predictions saved: {zip_path}")
    return submission_df

if __name__ == "__main__":
    print("="*80)
    print("📝 EXP003: CLIP with Visual-Text Prompting")
    print("="*80)
    
    model = train_model()
    _, _, test_df = load_data()
    predict_test(model, test_df)
    
    print("\n✅ DONE! Submit predictions_clip.zip")
    print("🔬 Novelty: Semantic initialization with disaster descriptions")
    print("🎯 Expected: Better understanding of 'destruction' concept")
