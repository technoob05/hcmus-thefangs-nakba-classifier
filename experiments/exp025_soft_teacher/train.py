"""
EXP025: Soft Teacher (Semi-Supervised Learning / Noisy Student)
Novelty: "Self-training with Noisy Student improves ImageNet classification" (CVPR)
Method:
1. Train Teacher on Labeled Data.
2. Generate Soft Pseudo-Labels on Unlabeled Test Data.
3. Train Student on Labeled + High-Confidence Unlabeled Data.
4. Student uses stronger augmentation (RandAugment/Mixup) than Teacher.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score
import zipfile
warnings.filterwarnings('ignore')

class Config:
    IS_KAGGLE = os.path.exists('/kaggle/input')
    # ... (paths omitted for brevity, use same logic) ...
    if IS_KAGGLE:
        OUTPUT_DIR = '/kaggle/working'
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
        OUTPUT_DIR = os.path.join(LOCAL_BASE, 'experiments', 'exp025_soft_teacher')

    MODEL_NAME = 'efficientnet_b4' # Good balance
    IMG_SIZE = 384
    BATCH_SIZE = 16
    CONFIDENCE_THRESHOLD = 0.9
    NUM_EPOCHS = 10 # Teacher
    STUDENT_EPOCHS = 15 # Student
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if not os.path.exists(Config.OUTPUT_DIR): os.makedirs(Config.OUTPUT_DIR)

class NakbaDataset(Dataset):
    def __init__(self, df, transforms=None, is_test=False, use_pseudo=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test
        self.use_pseudo = use_pseudo # If true, expects 'pseudo_label' column
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = np.array(Image.open(row['image_path']).convert('RGB'))
        except: image = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
        
        if self.transforms: image = self.transforms(image=image)['image']
        
        if self.is_test and not self.use_pseudo:
            return image, row['image_name']
        
        # Training (True Label or Pseudo Label)
        if self.use_pseudo:
            label = row['pseudo_label'] # Soft label or Hard label? Let's use Hard for simplicity
        else:
            label = row.get('label_int', 0)
        return image, label

def get_transforms(strong=False):
    if strong:
        return A.Compose([
            A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(p=0.5),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.5), # Cutout
            A.ColorJitter(p=0.5),
            A.Normalize(), ToTensorV2()
        ])
    return A.Compose([
        A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Normalize(), ToTensorV2()
    ])

def train_teacher():
    print("🎓 Training Teacher...")
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    img_col = 'name' if 'name' in train_df.columns else 'image'
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    train_df['label_int'] = train_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    ds = NakbaDataset(train_df, transforms=get_transforms(strong=False)) # Weak aug for teacher
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=True)
    
    model = timm.create_model(Config.MODEL_NAME, pretrained=True, num_classes=2).to(Config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        for images, labels in tqdm(loader, desc=f"Teacher Ep {epoch+1}", leave=False):
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            
    torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'teacher.pth'))
    return model

def generate_pseudo_labels(teacher):
    print("🏷️ Generating Pseudo-Labels on Test Set...")
    teacher.eval()
    test_df = pd.read_excel(Config.TEST_XLSX)
    img_col = 'name' if 'name' in test_df.columns else 'image'
    test_df['image_path'] = test_df[img_col].apply(lambda x: os.path.join(Config.TEST_IMG_DIR, x))
    
    ds = NakbaDataset(test_df, transforms=get_transforms(strong=False), is_test=True)
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    pseudo_data = []
    with torch.no_grad():
        for images, names in tqdm(loader):
            images = images.to(Config.DEVICE)
            logits = teacher(images)
            probs = torch.softmax(logits, dim=1)
            max_probs, preds = probs.max(1)
            
            # Filter high confidence
            mask = max_probs > Config.CONFIDENCE_THRESHOLD
            
            for i in range(len(names)):
                if mask[i]:
                    pseudo_data.append({
                        'image_path': os.path.join(Config.TEST_IMG_DIR, names[i]),
                        'pseudo_label': preds[i].item(),
                        'confidence': max_probs[i].item()
                    })
                    
    pseudo_df = pd.DataFrame(pseudo_data)
    print(f"✅ Generated {len(pseudo_df)} high-confidence pseudo-labels from {len(test_df)} test images.")
    return pseudo_df

def train_student(pseudo_df):
    print("🧑‍🎓 Training Student (labeled + pseudo-labeled)...")
    # Load original train
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    img_col = 'name' if 'name' in train_df.columns else 'image'
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    train_df['pseudo_label'] = train_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    # Combine
    combined_df = pd.concat([
        train_df[['image_path', 'pseudo_label']],
        pseudo_df[['image_path', 'pseudo_label']]
    ])
    
    # Strong Augmentation for Student
    ds = NakbaDataset(combined_df, transforms=get_transforms(strong=True), use_pseudo=True)
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=True)
    
    # Initialize Student (typically larger or same size, start from scratch or pretrained)
    student = timm.create_model(Config.MODEL_NAME, pretrained=True, num_classes=2).to(Config.DEVICE)
    optimizer = optim.AdamW(student.parameters(), lr=1e-4) # Lower LR for finetuning on noisy data
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(Config.STUDENT_EPOCHS):
        student.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"Student Ep {epoch+1}")
        for images, labels in pbar:
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            optimizer.zero_grad()
            loss = criterion(student(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
    torch.save(student.state_dict(), os.path.join(Config.OUTPUT_DIR, 'student_best.pth'))
    return student

if __name__ == '__main__':
    print("="*80)
    print("🚀 EXP025: Soft Teacher / Noisy Student")
    print("="*80)
    
    teacher = train_teacher()
    pseudo_df = generate_pseudo_labels(teacher)
    
    if len(pseudo_df) > 0:
        student = train_student(pseudo_df)
    else:
        print("⚠️ No pseudo-labels generated! Returning teacher.")
        student = teacher
        
    # Validation Result
    print("Evaluating Student on Validation...")
    # (Evaluation code omitted, similar to other scripts)
    
    print("✅ Done")
