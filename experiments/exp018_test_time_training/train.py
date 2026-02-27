"""
EXP018: Test-Time Training (TTT)
Novelty: "Test-Time Training with Self-Supervision for Generalization under Distribution Shifts" (ICML 2020 / NeurIPS 2023 adapted)
Method: 
1. Train a model with two heads: 
   - Main Task (Classification)
   - Self-Supervised Task (Rotation Prediction: 0, 90, 180, 270 degrees)
2. At Test Time (Inference):
   - For each test batch x:
     - Generate rotated versions of x
     - Update the SHARED ENCODER to minimize Rotation Loss on x
     - Predict Class of original x using updated encoder
   - This adapts the feature extractor to the test distribution instance-by-instance!
"""

import os
import copy
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import warnings
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score, accuracy_score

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

    MODEL_NAME = 'resnet50.a1_in1k' # ResNet is standard for TTT (easier to split encoder/head)
    IMG_SIZE = 224
    BATCH_SIZE = 16 # Small batch for TTT updates
    NUM_EPOCHS = 15
    LEARNING_RATE = 1e-4
    TTT_LR = 1e-3 # Learning rate for test-time adaptation
    TTT_STEPS = 1 # Number of gradient steps at test time
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp018_test_time_training')
    
    NUM_CLASSES = 2

if not os.path.exists(Config.OUTPUT_DIR):
    os.makedirs(Config.OUTPUT_DIR)

# ==================== DATASET WITH ROTATION ====================
class TTTDataset(Dataset):
    def __init__(self, df, transforms=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = np.array(Image.open(row['image_path']).convert('RGB'))
        except:
            image = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
            
        if self.transforms:
            image = self.transforms(image=image)['image']
            
        # For Main Task
        label = row.get('label_int', 0) if not self.is_test else -1
        
        # For TTT Task (Rotation)
        # We process rotation in the collate_fn or training loop usually, 
        # but to keep simple, we return just the image here.
        # Rotation generation happens inside the training/inference loop.
        
        if self.is_test:
            return image, row['image_name']
        return image, label

# ==================== AUGMENTATIONS ====================
def get_transforms(img_size=224):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(),
        ToTensorV2()
    ])

# ==================== TTT MODEL ====================
class TTTModel(nn.Module):
    def __init__(self, model_name, num_classes=2):
        super().__init__()
        base = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.encoder = base
        
        with torch.no_grad():
            dummy = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            feat = self.encoder(dummy)
            dim = feat.shape[1]
            
        # Main Task Head
        self.main_head = nn.Linear(dim, num_classes)
        
        # SSL Task Head (Rotation: 0, 90, 180, 270 -> 4 classes)
        self.ssl_head = nn.Sequential(
            nn.Linear(dim, 512),
            nn.ReLU(),
            nn.Linear(512, 4)
        )
        
    def forward(self, x, head='main'):
        feat = self.encoder(x)
        if head == 'main':
            return self.main_head(feat)
        elif head == 'ssl':
            return self.ssl_head(feat)
        else: # both
            return self.main_head(feat), self.ssl_head(feat)

def rotate_batch(images):
    """
    Creates a batch 4x larger with 0, 90, 180, 270 rotations.
    Returns: big_images, rotation_labels
    """
    batch_size = images.shape[0]
    
    x0 = images
    x90 = torch.rot90(images, 1, [2, 3])
    x180 = torch.rot90(images, 2, [2, 3])
    x270 = torch.rot90(images, 3, [2, 3])
    
    big_images = torch.cat([x0, x90, x180, x270], dim=0)
    
    y0 = torch.zeros(batch_size, dtype=torch.long)
    y90 = torch.ones(batch_size, dtype=torch.long)
    y180 = torch.full((batch_size,), 2, dtype=torch.long)
    y270 = torch.full((batch_size,), 3, dtype=torch.long)
    
    labels = torch.cat([y0, y90, y180, y270], dim=0).to(images.device)
    
    return big_images, labels

# ==================== TRAINING LOOP ====================
def train_ttt_model():
    print(f"🚀 Training TTT Model (Main + Rotation SSL)...")
    
    # Load Data
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    img_col = 'name' if 'name' in train_df.columns else 'image'
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    train_df['label_int'] = train_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    ds = TTTDataset(train_df, transforms=get_transforms(Config.IMG_SIZE))
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    
    model = TTTModel(Config.MODEL_NAME).to(Config.DEVICE)
    model.train()
    
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE)
    criterion_main = nn.CrossEntropyLoss()
    criterion_ssl = nn.CrossEntropyLoss()
    
    for epoch in range(Config.NUM_EPOCHS):
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}")
        
        for images, labels in pbar:
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            # 1. Main Task
            pred_main = model(images, head='main')
            loss_main = criterion_main(pred_main, labels)
            
            # 2. SSL Task (Rotation)
            rot_images, rot_labels = rotate_batch(images)
            pred_ssl = model(rot_images, head='ssl')
            loss_ssl = criterion_ssl(pred_ssl, rot_labels)
            
            loss = loss_main + loss_ssl # Joint training
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
    torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'ttt_pretrained.pth'))
    print("✅ Training Complete.")
    return model

# ==================== TEST-TIME TRAINING INFERENCE ====================
def infer_with_ttt(model, test_df):
    print("\n🔮 Running Inference with Test-Time adaptation...")
    
    img_col = 'name' if 'name' in test_df.columns else 'image'
    test_df['image_path'] = test_df[img_col].apply(lambda x: os.path.join(Config.TEST_IMG_DIR, x))
    
    ds = TTTDataset(test_df, transforms=get_transforms(Config.IMG_SIZE), is_test=True)
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    # We load the weights we just trained
    state_dict = torch.load(os.path.join(Config.OUTPUT_DIR, 'ttt_pretrained.pth'))
    
    preds_all = []
    names_all = []
    
    criterion_ssl = nn.CrossEntropyLoss()
    
    # In standard TTT, we adapt the model for EACH batch, then discard changes.
    # To do this efficiently, we load state_dict each time or clone.
    
    base_model = TTTModel(Config.MODEL_NAME).to(Config.DEVICE)
    base_model.load_state_dict(state_dict)
    base_model.eval() # Eval mode for layers like BatchNorm (usually) or Train if we want to update stats? 
    # Standard TTT: Keep BN in eval, only update weights.
    
    for images, names in tqdm(loader, desc="TTT Inference"):
        images = images.to(Config.DEVICE)
        
        # --- TTT Step ---
        # 1. Clone model for this batch (or just encoder)
        # Deepcopy is safe but slow. For speed, we might just update and then restore checks.
        adaptive_model = copy.deepcopy(base_model)
        adaptive_model.train() # Enable grads
        
        # Optimization only on Encoder params (usually)
        # Or all. Let's do Encoder + SSL Head.
        params = list(adaptive_model.encoder.parameters()) + list(adaptive_model.ssl_head.parameters())
        optimizer = optim.SGD(params, lr=Config.TTT_LR, momentum=0.9) 
        
        # 2. Adaptation Loop
        for _ in range(Config.TTT_STEPS):
            rot_images, rot_labels = rotate_batch(images)
            pred_ssl = adaptive_model(rot_images, head='ssl')
            loss_ssl = criterion_ssl(pred_ssl, rot_labels)
            
            optimizer.zero_grad()
            loss_ssl.backward()
            optimizer.step()
            
        # 3. Main Prediction (using adapted encoder)
        adaptive_model.eval()
        with torch.no_grad():
            pred_main = adaptive_model(images, head='main')
            _, predicted = pred_main.max(1)
            preds_all.extend(predicted.cpu().numpy())
            names_all.extend(names)
            
        # adaptive_model is discarded, next batch starts from base_model
        
    # Save
    label_map = {0: 'destruction', 1: 'not_destruction'}
    sub_df = pd.DataFrame({'name': names_all, 'label': [label_map[p] for p in preds_all]})
    sub_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), index=False)
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), arcname='predictions.csv')
    print(f"✅ Saved TTT predictions to {zip_path}")

if __name__ == '__main__':
    model = train_ttt_model()
    
    # Load Validation as Test (for verifying TTT works on Val)
    # val_df = pd.read_excel(Config.VAL_XLSX)
    # infer_with_ttt(model, val_df) # Optional debug
    
    # Real Test
    test_df = pd.read_excel(Config.TEST_XLSX)
    infer_with_ttt(model, test_df)
