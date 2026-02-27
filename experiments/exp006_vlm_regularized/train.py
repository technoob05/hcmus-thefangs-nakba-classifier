"""
EXP006: VLM-Regularized Vision (dino.txt style)
Paper: Combining Self-Supervised and Vision-Language Models
Novelty: Synthetic caption generation + CLIP contrastive regularization
Expected: +2-3% through semantic grounding (prevents pixel memorization)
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
import json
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

# CLIP for text-image alignment
try:
    from transformers import CLIPModel, CLIPProcessor, CLIPTextModel
    CLIP_AVAILABLE = True
except ImportError:
    print("⚠️  transformers not found. Install: pip install transformers")
    CLIP_AVAILABLE = False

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
    VISION_MODEL = 'vit_large_patch14_dinov2.lvd142m'
    CLIP_MODEL = 'openai/clip-vit-base-patch32'  # Lighter CLIP for regularization
    IMG_SIZE = 518
    BATCH_SIZE = 12  # Smaller due to dual model
    NUM_EPOCHS = 25
    NUM_WORKERS = 0
    
    # VLM Regularization Config
    LAMBDA_CONTRASTIVE = 0.3  # Weight for CLIP contrastive loss
    TEMPERATURE = 0.07  # Temperature for contrastive loss
    USE_SYNTHETIC_CAPTIONS = True  # Generate captions on-the-fly
    
    # Training
    LEARNING_RATE = 3e-5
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
print(f"📝 Method: VLM-Regularized Vision (dino.txt)")
print(f"🎯 Target: Semantic grounding via text-image alignment")

# ==================== SEED ====================
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
seed_everything(Config.SEED)

# ==================== SYNTHETIC CAPTION TEMPLATES ====================
CAPTION_TEMPLATES = {
    'destruction': [
        "a destroyed building with collapsed walls and rubble",
        "infrastructure damage with debris scattered on the ground",
        "ruins of a building showing severe structural failure",
        "demolished construction with exposed rebar and broken concrete",
        "war-torn building with holes in walls and shattered windows"
    ],
    'not_destruction': [
        "an intact building with solid structure and clean walls",
        "undamaged infrastructure showing no signs of deterioration",
        "a well-maintained building in good condition",
        "pristine construction with complete walls and windows",
        "sturdy building standing without any visible damage"
    ]
}

def generate_caption(label_name):
    """Generate synthetic caption for an image based on its label"""
    templates = CAPTION_TEMPLATES.get(label_name, ["a building"])
    return np.random.choice(templates)

# ==================== DATA LOADING ====================
def load_data():
    print("📂 Loading data with caption generation...")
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
    
    # Generate synthetic captions
    if Config.USE_SYNTHETIC_CAPTIONS:
        train_df['caption'] = train_df['label'].apply(generate_caption)
        val_df['caption'] = val_df['label'].apply(generate_caption)
        print(f"✅ Generated {len(train_df)} synthetic captions")
        print(f"📝 Example: '{train_df['caption'].iloc[0]}'")
    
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
class VLMDataset(Dataset):
    def __init__(self, df, transforms=None, is_test=False, return_caption=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test
        self.return_caption = return_caption
        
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
                if self.return_caption:
                    caption = row.get('caption', "")
                    return image, label, caption
                return image, label
        except:
            dummy_tensor = torch.zeros((3, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            if self.is_test:
                return dummy_tensor, "error.png"
            elif self.return_caption:
                return dummy_tensor, 0, ""
            else:
                return dummy_tensor, 0

# ==================== VLM-REGULARIZED MODEL ====================
class VLMRegularizedModel(nn.Module):
    \"\"\"
    Architecture:
    Image → Vision Encoder (DINOv2) → Vision Embedding
                                           ↓
                                      Classifier → Label
                                           ↓
                                   Contrastive Loss ← Text Embedding ← CLIP Text Encoder
    \"\"\"
    def __init__(self, vision_model_name, num_classes, clip_model_name=None):
        super().__init__()
        
        print(f"🔨 Building VLM-Regularized Model...")
        
        # Vision Encoder - DINOv2
        self.vision_encoder = timm.create_model(vision_model_name, pretrained=True, num_classes=0)
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.vision_encoder(dummy_input)
            self.vision_dim = features.shape[1]
        
        print(f"✅ Vision encoder dim: {self.vision_dim}")
        
        # Classifier Head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.vision_dim),
            nn.Dropout(0.3),
            nn.Linear(self.vision_dim, num_classes)
        )
        
        # Text Encoder - CLIP (for regularization)
        self.text_encoder = None
        self.clip_processor = None
        if CLIP_AVAILABLE and clip_model_name:
            try:
                print(f"📝 Loading CLIP text encoder: {clip_model_name}")
                full_clip = CLIPModel.from_pretrained(clip_model_name)
                self.text_encoder = full_clip.text_model
                self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
                
                # Freeze text encoder
                for param in self.text_encoder.parameters():
                    param.requires_grad = False
                
                self.text_dim = self.text_encoder.config.hidden_size
                
                # Projection to align vision and text embeddings
                self.vision_proj = nn.Linear(self.vision_dim, self.text_dim)
                
                print(f"✅ Text encoder dim: {self.text_dim}")
                print("✅ CLIP regularization enabled")
            except Exception as e:
                print(f"⚠️  Could not load CLIP: {e}")
                self.text_encoder = None
    
    def encode_text(self, captions):
        \"\"\"Encode text captions using CLIP\"\"\"
        if self.text_encoder is None or self.clip_processor is None:
            return None
        
        inputs = self.clip_processor(
            text=captions, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        ).to(next(self.parameters()).device)
        
        with torch.no_grad():
            text_outputs = self.text_encoder(**inputs)
            # Use pooled output
            text_embeddings = text_outputs.pooler_output
        
        return text_embeddings
    
    def forward(self, images, captions=None):
        \"\"\"
        Args:
            images: input images
            captions: text captions (optional, for regularization)
        Returns:
            logits, contrastive_loss (or None)
        \"\"\"
        # Vision encoding
        vision_features = self.vision_encoder(images)
        
        # Classification
        logits = self.classifier(vision_features)
        
        # Contrastive regularization (if captions provided)
        contrastive_loss = None
        if captions is not None and self.text_encoder is not None:
            # Project vision features to text space
            vision_proj = self.vision_proj(vision_features)
            vision_proj = F.normalize(vision_proj, dim=1)
            
            # Encode text
            text_embeddings = self.encode_text(captions)
            if text_embeddings is not None:
                text_embeddings = F.normalize(text_embeddings, dim=1)
                
                # Contrastive loss (InfoNCE)
                logits_per_image = vision_proj @ text_embeddings.t() / Config.TEMPERATURE
                logits_per_text = logits_per_image.t()
                
                batch_size = images.size(0)
                labels = torch.arange(batch_size, device=images.device)
                
                loss_i = F.cross_entropy(logits_per_image, labels)
                loss_t = F.cross_entropy(logits_per_text, labels)
                contrastive_loss = (loss_i + loss_t) / 2.0
        
        return logits, contrastive_loss

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    
    running_cls_loss = 0.0
    running_con_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f'Training Epoch {epoch}')
    for batch_data in pbar:
        if len(batch_data) == 3:
            images, labels, captions = batch_data
            captions = list(captions)  # Convert tuple to list
        else:
            images, labels = batch_data
            captions = None
        
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        logits, contrastive_loss = model(images, captions)
        
        # Classification loss
        cls_loss = criterion(logits, labels)
        
        # Total loss
        total_loss = cls_loss
        if contrastive_loss is not None:
            total_loss = total_loss + Config.LAMBDA_CONTRASTIVE * contrastive_loss
            running_con_loss += contrastive_loss.item() * images.size(0)
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Metrics
        running_cls_loss += cls_loss.item() * images.size(0)
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        postfix = {
            'L_cls': cls_loss.item(),
            'acc': 100. * correct / total
        }
        if contrastive_loss is not None:
            postfix['L_con'] = contrastive_loss.item()
        
        pbar.set_postfix(postfix)
    
    avg_cls_loss = running_cls_loss / total
    avg_con_loss = running_con_loss / total if running_con_loss > 0 else 0.0
    accuracy = 100. * correct / total
    
    return avg_cls_loss, avg_con_loss, accuracy

def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch_data in tqdm(loader, desc='Validation'):
            if len(batch_data) == 3:
                images, labels, _ = batch_data
            else:
                images, labels = batch_data
            
            images, labels = images.to(device), labels.to(device)
            
            logits, _ = model(images, captions=None)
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
    
    # Training dataset with captions
    train_dataset = VLMDataset(
        train_df, 
        transforms=get_train_transforms(Config.IMG_SIZE),
        return_caption=Config.USE_SYNTHETIC_CAPTIONS
    )
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True,
        num_workers=Config.NUM_WORKERS, 
        pin_memory=True
    )
    
    # Validation dataset
    val_dataset = VLMDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    val_loader = DataLoader(
        val_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=False,
        num_workers=Config.NUM_WORKERS, 
        pin_memory=True
    )
    
    print(f"\n🔨 Creating VLM-Regularized Model...")
    model = VLMRegularizedModel(
        Config.VISION_MODEL,
        Config.NUM_CLASSES,
        Config.CLIP_MODEL if CLIP_AVAILABLE else None
    ).to(Config.DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    
    # Freeze vision encoder initially
    print(f"\n🔒 Freezing vision encoder for {Config.FREEZE_EPOCHS} epochs...")
    for param in model.vision_encoder.parameters():
        param.requires_grad = False
    
    best_f1 = 0.0
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f"\n{'='*70}\nEpoch {epoch+1}/{Config.NUM_EPOCHS}\n{'='*70}")
        
        # Unfreeze after FREEZE_EPOCHS
        if epoch == Config.FREEZE_EPOCHS:
            print("🔓 Unfreezing vision encoder...")
            for param in model.vision_encoder.parameters():
                param.requires_grad = True
        
        # Train
        cls_loss, con_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE, epoch
        )
        
        # Validate
        val_loss, val_acc, val_f1 = validate_epoch(model, val_loader, criterion, Config.DEVICE)
        scheduler.step()
        
        print(f"\n📊 Train - Cls Loss: {cls_loss:.4f} | Con Loss: {con_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"📊 Val - Loss: {val_loss:.4f} | Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'vlm_best.pth'))
            print(f"✅ Best model saved! F1: {best_f1:.4f}")
    
    print(f"\n🎯 Best Val F1: {best_f1:.4f}")
    return model

def predict_test(model, test_df):
    print("\n🔮 Generating predictions...")
    test_dataset = VLMDataset(test_df, transforms=get_valid_transforms(Config.IMG_SIZE), is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    model.eval()
    all_preds, all_images = [], []
    
    with torch.no_grad():
        for images, image_names in tqdm(test_loader):
            images = images.to(Config.DEVICE)
            logits, _ = model(images, captions=None)
            _, predicted = logits.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_images.extend(image_names)
    
    label_map_reverse = {0: 'destruction', 1: 'not_destruction'}
    submission_df = pd.DataFrame({
        'name': all_images,
        'label': [label_map_reverse[pred] for pred in all_preds]
    })
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions_vlm.csv')
    submission_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions_vlm.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='predictions.csv')
    
    print(f"✅ Predictions saved: {zip_path}")
    return submission_df

if __name__ == "__main__":
    print("="*80)
    print("📝 EXP006: VLM-Regularized Vision (dino.txt style)")
    print("="*80)
    print("\n🎯 Goal: Semantic grounding via synthetic captions")
    print("🔬 Method: CLIP contrastive loss as regularizer")
    print("📊 Expected: Better generalization through text-image alignment\n")
    
    model = train_model()
    _, _, test_df = load_data()
    predict_test(model, test_df)
    
    print("\n✅ DONE! Submit predictions_vlm.zip")
    print("🔬 Novelty: VLM regularization for small dataset")
    print("🎯 Expected: +2-3% through semantic constraints")
