"""
EXP017: Model Soups
Novelty: "Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy without Increasing Inference Time" (ICML 2022)
Instead of ensembling predictions (expensive), we average the weights of multiple models fine-tuned with different hyperparams.
Result: Better accuracy, same inference cost as one model.

Method:
1. Train 3 models (Model A, B, C) with different Learning Rates / Augmentations / Seeds.
2. Create "Uniform Soup": weights = (A + B + C) / 3
3. Evaluate Soup.
"""

import os
import copy
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import Dataset, DataLoader
import warnings
import zipfile
warnings.filterwarnings('ignore')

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
    
    # Model
    MODEL_NAME = 'efficientnet_b0' # Small model for speed in this demo
    IMG_SIZE = 224
    BATCH_SIZE = 16
    NUM_EPOCHS = 5 # Short training for demo (normally 15+)
    
    # Soup Config
    NUM_MODELS = 3
    LRS = [1e-3, 5e-4, 2e-3] # Different LRs for diversity
    SEEDS = [42, 2024, 999]
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp017_model_soups')

if not os.path.exists(Config.OUTPUT_DIR):
    os.makedirs(Config.OUTPUT_DIR)

# ==================== DATASET ====================
class NakbaDataset(Dataset):
    def __init__(self, df, transforms=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = np.array(Image.open(row['image_path']).convert('RGB'))
        except:
            image = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
        if self.transforms: image = self.transforms(image=image)['image']
        if self.is_test: return image, row['image_name']
        return image, row.get('label_int', 0)

def get_transforms(img_size):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(),
        ToTensorV2()
    ])

# ==================== TRAINING & SOUP ====================
def train_single_model(idx, lr, seed):
    print(f"\n🥘 Cooking Model {idx+1}/{Config.NUM_MODELS} (LR={lr}, Seed={seed})...")
    
    # Seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Data
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    img_col = 'name' if 'name' in train_df.columns else 'image'
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    train_df['label_int'] = train_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    ds = NakbaDataset(train_df, transforms=get_transforms(Config.IMG_SIZE))
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    
    model = timm.create_model(Config.MODEL_NAME, pretrained=True, num_classes=2).to(Config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        for images, labels in tqdm(loader, desc=f"Ep {epoch+1}", leave=False):
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
    
    save_path = os.path.join(Config.OUTPUT_DIR, f'model_{idx}.pth')
    torch.save(model.state_dict(), save_path)
    return save_path

def create_soup(model_paths):
    print("\n🥣 Creating Uniform Soup...")
    soup_dict = None
    
    for path in model_paths:
        state_dict = torch.load(path)
        if soup_dict is None:
            soup_dict = state_dict
        else:
            for k, v in state_dict.items():
                soup_dict[k] += v
                
    # Average
    for k in soup_dict.keys():
        soup_dict[k] = soup_dict[k] / len(model_paths)
        
    return soup_dict

def evaluate(model_state_dict, df, name="Model"):
    model = timm.create_model(Config.MODEL_NAME, num_classes=2).to(Config.DEVICE)
    model.load_state_dict(model_state_dict)
    model.eval()
    
    img_col = 'name' if 'name' in df.columns else 'image'
    df['image_path'] = df[img_col].apply(lambda x: os.path.join(Config.VAL_IMG_DIR, x))
    df['label_int'] = df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    ds = NakbaDataset(df, transforms=get_transforms(Config.IMG_SIZE))
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    preds, targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(Config.DEVICE)
            _, p = model(images).max(1)
            preds.extend(p.cpu().numpy())
            targets.extend(labels.numpy())
            
    f1 = f1_score(targets, preds, average='macro')
    print(f"📊 {name} Val F1: {f1:.4f}")
    return f1

def predict_test(soup_state_dict):
    print("\n🔮 Predicting Test Set with Soup...")
    model = timm.create_model(Config.MODEL_NAME, num_classes=2).to(Config.DEVICE)
    model.load_state_dict(soup_state_dict)
    model.eval()
    
    test_df = pd.read_excel(Config.TEST_XLSX)
    img_col = 'name' if 'name' in test_df.columns else 'image'
    test_df['image_path'] = test_df[img_col].apply(lambda x: os.path.join(Config.TEST_IMG_DIR, x))
    
    ds = NakbaDataset(test_df, transforms=get_transforms(Config.IMG_SIZE), is_test=True)
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    preds, names = [], []
    with torch.no_grad():
        for images, img_names in tqdm(loader):
            images = images.to(Config.DEVICE)
            _, p = model(images).max(1)
            preds.extend(p.cpu().numpy())
            names.extend(img_names)
            
    label_map = {0: 'destruction', 1: 'not_destruction'}
    sub_df = pd.DataFrame({'name': names, 'label': [label_map[p] for p in preds]})
    sub_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), index=False)
    
    with zipfile.ZipFile(os.path.join(Config.OUTPUT_DIR, 'predictions.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), arcname='predictions.csv')
    print("✅ Done")

if __name__ == '__main__':
    print("="*80)
    print("🚀 EXP017: Model Soups")
    print("="*80)
    
    model_paths = []
    for i in range(Config.NUM_MODELS):
        path = train_single_model(i, Config.LRS[i], Config.SEEDS[i])
        model_paths.append(path)
        
    soup_dict = create_soup(model_paths)
    
    # Compare
    val_df = pd.read_excel(Config.VAL_XLSX)
    print("\n🧐 Comparison:")
    for i, path in enumerate(model_paths):
        evaluate(torch.load(path), val_df.copy(), f"Individual Model {i+1}")
        
    evaluate(soup_dict, val_df.copy(), "⭐⭐⭐ MODEL SOUP ⭐⭐⭐")
    
    predict_test(soup_dict)
