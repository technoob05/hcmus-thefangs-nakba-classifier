"""
EXP019: Diffusion Feature Extraction
Novelty: "Your Diffusion Model is Sceretly a Zero-Shot Classifier" (ICCV 2023 / CVPR 2024 trends)
Generative models like Stable Diffusion learn extremely rich semantic representations in their U-Net middle blocks.
We extract these features and train a lightweight classifier on top.

Method:
1. Input Image -> VAE Encoder -> Latents
2. Add small noise (t=50/1000) or no noise
3. Pass through U-Net -> Extract 'mid_block' output
4. Global Average Pool -> Train MLP Classifier
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score
import zipfile

# Try importing diffusers
try:
    from diffusers import StableDiffusionPipeline, UNet2DConditionModel, AutoencoderKL
    from transformers import CLIPTokenizer, CLIPTextModel
except ImportError:
    print("❌ ERROR: diffusers/transformers not installed. Please running: pip install diffusers transformers accelerate")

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

    # Diffusion Config
    MODEL_ID = "stabilityai/stable-diffusion-2-1-base"
    IMG_SIZE = 512 # SD native resolution
    BATCH_SIZE = 4 # Reduced for VRAM
    TIMESTEP = 100 # Add slight noise to "activate" the U-Net
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp019_diffusion_features')

if not os.path.exists(Config.OUTPUT_DIR):
    os.makedirs(Config.OUTPUT_DIR)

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
        image_path = row['image_path']
        try:
            image = np.array(Image.open(image_path).convert('RGB'))
        except:
            image = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
            
        if self.transforms:
            image = self.transforms(image=image)['image']
            
        if self.is_test:
            return image, row['image_name']
        
        label = row.get('label_int', 0)
        return image, label

def get_transforms():
    return A.Compose([
        A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), # SD expects [-1, 1] roughly
        ToTensorV2()
    ])

# ==================== FEATURE EXTRACTOR ====================
class DiffusionExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        print("⏳ Loading Stable Diffusion (this may take time)...")
        # Load VAE and U-Net
        self.vae = AutoencoderKL.from_pretrained(Config.MODEL_ID, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(Config.MODEL_ID, subfolder="unet")
        self.tokenizer = CLIPTokenizer.from_pretrained(Config.MODEL_ID, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(Config.MODEL_ID, subfolder="text_encoder")
        
        # Freeze everything
        for p in self.vae.parameters(): p.requires_grad = False
        for p in self.unet.parameters(): p.requires_grad = False
        for p in self.text_encoder.parameters(): p.requires_grad = False
        
    def forward(self, images):
        # 1. Encode images to latent space
        # images: [B, 3, 512, 512] -> latents: [B, 4, 64, 64]
        latents = self.vae.encode(images).latent_dist.sample()
        latents = latents * 0.18215
        
        # 2. Add noise
        noise = torch.randn_like(latents)
        timestep = torch.tensor([Config.TIMESTEP], device=latents.device).long()
        noisy_latents = self.unet.scheduler.add_noise(latents, noise, timestep) if hasattr(self.unet, 'scheduler') else latents # Manual add if needed
        # Simplified: just use latents directly or add noise manually
        # Ideally using scheduler, but let's just pass latents + noise * const
        
        # 3. Text Embeddings (Empty conditioning for unconditional feature extraction)
        batch_size = images.shape[0]
        text_input = self.tokenizer([""] * batch_size, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
        text_embeddings = self.text_encoder(text_input.input_ids.to(self.unet.device))[0]
        
        # 4. U-Net Forward
        # We want the output of the mid_block
        # We can register a hook or use updated diffusers allowing output_hidden_states
        # For simplicity in this script, we'll run the full forward and grab the 'sample' output 
        # BUT the sample output is noise prediction. We need INTERNAL features.
        
        # Hack: The U-Net MidBlock output is most semantic.
        # We need to wrap U-Net or use hook.
        
        features = []
        def hook_fn(module, input, output):
            features.append(output)
            
        hook = self.unet.mid_block.register_forward_hook(hook_fn)
        
        _ = self.unet(latents, timestep, encoder_hidden_states=text_embeddings)
        
        hook.remove()
        
        # mid_block output shape: [B, 1280, 8, 8] for SD 1.5/2.1 usually
        mid_feat = features[0]
        
        # Pooled feature: [B, 1280]
        pooled = torch.mean(mid_feat, dim=[2, 3])
        return pooled

def extract_features(df, model, is_test=False):
    ds = NakbaDataset(df, transforms=get_transforms(), is_test=is_test)
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    features_list = []
    labels_list = []
    names_list = []
    
    print(f"Extracting features for {len(df)} images...")
    with torch.no_grad():
        for batch in tqdm(loader):
            if is_test:
                images, names = batch
                names_list.extend(names)
            else:
                images, labels = batch
                labels_list.extend(labels.numpy())
            
            images = images.to(Config.DEVICE)
            feats = model(images)
            features_list.append(feats.cpu().numpy())
            
    return np.concatenate(features_list), np.array(labels_list), names_list

# ==================== MAIN ====================
if __name__ == '__main__':
    print("="*80)
    print("🚀 EXP019: Diffusion Feature Extraction")
    print("="*80)
    
    # 1. Setup Feature Extractor
    extractor = DiffusionExtractor().to(Config.DEVICE)
    
    # 2. Extract Features
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    img_col = 'name' if 'name' in train_df.columns else 'image'
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    train_df['label_int'] = train_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    X_train, y_train, _ = extract_features(train_df, extractor)
    
    val_df = pd.read_excel(Config.VAL_XLSX)
    img_col = 'name' if 'name' in val_df.columns else 'image'
    val_df['image_path'] = val_df[img_col].apply(lambda x: os.path.join(Config.VAL_IMG_DIR, x))
    val_df['label_int'] = val_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    X_val, y_val, _ = extract_features(val_df, extractor)
    
    # 3. Train Classifier (MLP)
    print("Training MLP Classifier...")
    clf = MLPClassifier(hidden_layer_sizes=(1024, 512), activation='relu', solver='adam', max_iter=500, random_state=42)
    clf.fit(X_train, y_train)
    
    # 4. Validate
    val_preds = clf.predict(X_val)
    f1 = f1_score(y_val, val_preds, average='macro')
    acc = accuracy_score(y_val, val_preds)
    print(f"✅ Validation Results - Acc: {acc:.4f} | F1: {f1:.4f}")
    
    # 5. Predict Test
    test_df = pd.read_excel(Config.TEST_XLSX)
    img_col = 'name' if 'name' in test_df.columns else 'image'
    test_df['image_path'] = test_df[img_col].apply(lambda x: os.path.join(Config.TEST_IMG_DIR, x))
    
    X_test, _, test_names = extract_features(test_df, extractor, is_test=True)
    test_preds = clf.predict(X_test)
    
    # Save
    label_map = {0: 'destruction', 1: 'not_destruction'}
    sub_df = pd.DataFrame({'name': test_names, 'label': [label_map[p] for p in test_preds]})
    sub_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), index=False)
    
    zip_path = os.path.join(Config.OUTPUT_DIR, 'predictions.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), arcname='predictions.csv')
    print(f"✅ Saved predictions to {zip_path}")
