"""
EXP015: UniRepLKNet
Novelty: "UniRepLKNet: A Universal Perception Large-Kernel ConvNet for Audio, Video, Point Cloud, Time-Series and Image Recognition" (CVPR 2024)
Architecture: Pure CNN with massive kernels (e.g. 31x31).
Claim: CNNs can match Transformers in global context if kernels are large enough.
"""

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
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score, accuracy_score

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
    # 'unireplknet_a.in1k' - S architecture (efficient but powerful)
    # If not available, fallback to ConvNeXt Large
    MODEL_NAME = 'unireplknet_a.in1k'
    FALLBACK_MODEL = 'convnext_large.fb_in22k_ft_in1k'
    
    IMG_SIZE = 384     # Large kernel models benefit from higher resolution
    BATCH_SIZE = 8     # Adjust based on GPU memory
    NUM_EPOCHS = 15
    NUM_WORKERS = 0    # 0 for Windows/Kaggle stability often better
    
    # Training Config
    LEARNING_RATE = 5e-5
    WEIGHT_DECAY = 1e-4
    LABEL_SMOOTHING = 0.1
    
    # Other
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp015_unireplknet')
    
    NUM_CLASSES = 2

# Create Output Dir
if not os.path.exists(Config.OUTPUT_DIR):
    os.makedirs(Config.OUTPUT_DIR)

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
    test_df['image_name'] = test_df[img_col]
    
    label_map = {'destruction': 0, 'not_destruction': 1}
    train_df['label_int'] = train_df['label'].map(label_map)
    val_df['label_int'] = val_df['label'].map(label_map)
    
    print(f"\n📦 Data Sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df, val_df, test_df

# ==================== TRANSFORMS ====================
def get_train_transforms(img_size=384):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=15, p=0.5),
        A.OneOf([
            A.GaussNoise(p=1.0), # Structure/Noise augmentation
            A.GaussianBlur(p=1.0),
        ], p=0.1),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def get_valid_transforms(img_size=384):
    return A.Compose([
        A.Resize(img_size, img_size),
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
        row = self.df.iloc[idx]
        try:
            image_path = row['image_path']
            pil_img = Image.open(image_path).convert('RGB')
            image = np.array(pil_img)
        except Exception as e:
            # print(f"Error loading {row['image_path']}: {e}")
            image = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
            
        if self.transforms:
            image = self.transforms(image=image)['image']
            
        if self.is_test:
            return image, row['image_name']
        else:
            return image, row.get('label_int', 0)

# ==================== MODEL ====================
class UniRepClassifier(nn.Module):
    def __init__(self, model_name, num_classes=2, pretrained=True):
        super().__init__()
        print(f"🔨 Initializing Model: {model_name}")
        try:
            self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            print("✅ Loaded UniRepLKNet successfully.")
        except Exception as e:
            print(f"⚠️ Failed to load {model_name}: {e}")
            print(f"🔄 Falling back to {Config.FALLBACK_MODEL}")
            self.backbone = timm.create_model(Config.FALLBACK_MODEL, pretrained=pretrained, num_classes=0)
            
        # Get feature dimension
        with torch.no_grad():
            dummy = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            features = self.backbone(dummy)
            in_features = features.shape[1]
            print(f"🔍 Feature Dimension: {in_features}")
            
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

# ==================== TRAINING ====================
def train_model():
    train_df, val_df, test_df = load_data()
    
    train_ds = NakbaDataset(train_df, transforms=get_train_transforms(Config.IMG_SIZE))
    val_ds = NakbaDataset(val_df, transforms=get_valid_transforms(Config.IMG_SIZE))
    
    train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True, 
                              num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, 
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    model = UniRepClassifier(Config.MODEL_NAME).to(Config.DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    
    print(f"\n🚀 Starting Training for {Config.NUM_EPOCHS} epochs...")
    best_f1 = 0.0
    
    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{Config.NUM_EPOCHS}")
        for images, labels in pbar:
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            _, pred = outputs.max(1)
            correct += pred.eq(labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({'loss': loss.item(), 'acc': 100.*correct/total})
            
        train_loss /= total
        
        # Validation
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                _, pred = outputs.max(1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_loss /= len(all_labels)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds, average='macro')
        
        scheduler.step()
        
        print(f"📊 Epoch {epoch+1}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | Val F1={val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'unirep_best.pth'))
            print(f"✅ New Best Model Saved! ({best_f1:.4f})")
            
    return model

def predict_test(model, test_df):
    print("\n🔮 Generating Test Predictions...")
    test_ds = NakbaDataset(test_df, transforms=get_valid_transforms(Config.IMG_SIZE), is_test=True)
    test_loader = DataLoader(test_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    model.eval()
    all_preds = []
    all_names = []
    
    with torch.no_grad():
        for images, names in tqdm(test_loader):
            images = images.to(Config.DEVICE)
            outputs = model(images)
            _, pred = outputs.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_names.extend(names)
            
    label_map = {0: 'destruction', 1: 'not_destruction'}
    sub_df = pd.DataFrame({
        'name': all_names,
        'label': [label_map[p] for p in all_preds]
    })
    
    csv_path = os.path.join(Config.OUTPUT_DIR, 'predictions.csv')
    sub_df.to_csv(csv_path, index=False)
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, arcname='predictions.csv')
        
    print(f"✅ Prediction saved to {zip_path}")

if __name__ == '__main__':
    model = train_model()
    
    # Load Test Data for prediction
    _, _, test_df = load_data()
    predict_test(model, test_df)
