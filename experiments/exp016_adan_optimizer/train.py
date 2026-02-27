"""
EXP016: Adan Optimizer
Novelty: "Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models" (IEEE TPAMI 2024 / GitHub 2k+ stars)
Adan combines Nesterov momentum with decoupled weight decay and adaptive step sizes.
It often converges 2x faster than AdamW and generalizes better.
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# ==================== ADAN OPTIMIZER IMPLEMENTATION ====================
class Adan(Optimizer):
    """
    Implements a pytorch variant of Adan.
    Adan was proposed in 'Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models', 2022.
    https://github.com/sail-sg/Adan
    """
    def __init__(self, params, lr=1e-3, betas=(0.98, 0.92, 0.99), eps=1e-8,
                 weight_decay=0.0, max_grad_norm=0.0, no_prox=False):
        if not 0.0 <= max_grad_norm:
            raise ValueError("Invalid Max grad norm: {}".format(max_grad_norm))
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 <= betas[2] < 1.0:
            raise ValueError("Invalid beta parameter at index 2: {}".format(betas[2]))
        
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay,
                        max_grad_norm=max_grad_norm, no_prox=no_prox)
        super(Adan, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(Adan, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('no_prox', False)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            exp_avg_diffs = []
            neg_pre_grads = []

            beta1, beta2, beta3 = group['betas']
            
            # assume same step across group now to simplify python version (this isn't strictly true in pytorch optims but fine here)
            # we check state['step'] of first param
            
            for p in group['params']:
                if p.grad is None:
                    continue
                params_with_grad.append(p)
                grads.append(p.grad)
                
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_diff'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['neg_pre_grad'] = torch.zeros_like(p, memory_format=torch.preserve_format) # -g_{t-1}

                exp_avgs.append(state['exp_avg'])
                exp_avg_sqs.append(state['exp_avg_sq'])
                exp_avg_diffs.append(state['exp_avg_diff'])
                neg_pre_grads.append(state['neg_pre_grad'])
                
                state['step'] += 1
            
            if not params_with_grad:
                continue

            lr = group['lr']
            weight_decay = group['weight_decay']
            eps = group['eps']
            no_prox = group['no_prox']
            clip_global_grad_norm = group['max_grad_norm']

            # Global gradient clipping
            if clip_global_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params_with_grad, clip_global_grad_norm)

            for i, param in enumerate(params_with_grad):
                grad = grads[i]
                exp_avg = exp_avgs[i]
                exp_avg_sq = exp_avg_sqs[i]
                exp_avg_diff = exp_avg_diffs[i]
                neg_pre_grad = neg_pre_grads[i]
                step = self.state[param]['step']

                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                bias_correction3 = 1 - beta3 ** step

                # update neg_pre_grad
                # neg_pre_grad is -(g_{t-1})
                # diff = g_t - g_{t-1} = g_t + (-g_{t-1})
                diff = grad + neg_pre_grad
                
                # update m_t (momentum)
                # m_t = beta1 * m_{t-1} + (1-beta1) * g_t
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # update v_t (diff momentum)
                # v_t = beta2 * v_{t-1} + (1-beta2) * (g_t - g_{t-1})
                exp_avg_diff.mul_(beta2).add_(diff, alpha=1 - beta2)
                
                # update n_t (second moment)
                # n_t = beta3 * n_{t-1} + (1-beta3) * (g_t + (1-beta2)*diff)^2
                update = grad + beta2 * diff
                exp_avg_sq.mul_(beta3).addcmul_(update, update, value=1 - beta3)

                denom = ((exp_avg_sq.sqrt() / math.sqrt(bias_correction3)) + eps)
                
                # update parameter
                # p_t = p_{t-1} - lr * (m_t + (1-beta2)*v_t) / denom
                step_size = lr / bias_correction1
                
                # Classic Adan update
                # param.data.addcdiv_(-(exp_avg + beta2 * exp_avg_diff), denom, value=step_size)
                
                # Concise version
                update_term = (exp_avg + beta2 * exp_avg_diff)
                param.data.addcdiv_(update_term, denom, value=-step_size)
                
                # Weight decay (Decoupled)
                if weight_decay > 0 and not no_prox:
                    param.data.mul_(1 - lr * weight_decay)
                
                # store -g_t for next step
                neg_pre_grad.copy_(grad).mul_(-1)

        return loss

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
    MODEL_NAME = 'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k'
    IMG_SIZE = 384
    BATCH_SIZE = 8
    
    # Adan Config
    LEARNING_RATE = 5e-4 # Adan usually allows higher LR
    WEIGHT_DECAY = 0.02
    NUM_EPOCHS = 15
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else os.path.join(LOCAL_BASE, 'experiments', 'exp016_adan_optimizer')

if not os.path.exists(Config.OUTPUT_DIR):
    os.makedirs(Config.OUTPUT_DIR)

# ==================== DATA & TRAINING ====================
# (Simplified for brevity - re-using standard dataset class logic)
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

def train():
    train_df = pd.read_excel(Config.TRAIN_XLSX)
    img_col = 'name' if 'name' in train_df.columns else 'image'
    train_df['image_path'] = train_df[img_col].apply(lambda x: os.path.join(Config.TRAIN_IMG_DIR, x))
    train_df['label_int'] = train_df['label'].map({'destruction': 0, 'not_destruction': 1})
    
    ds = NakbaDataset(train_df, transforms=get_transforms(Config.IMG_SIZE))
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    
    print(f"🚀 Training with Adan Optimizer...")
    model = timm.create_model(Config.MODEL_NAME, pretrained=True, num_classes=2).to(Config.DEVICE)
    
    # Use Adan
    optimizer = Adan(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}")
        for images, labels in pbar:
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
    torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'adan_model.pth'))
    return model

def predict(model):
    test_df = pd.read_excel(Config.TEST_XLSX)
    img_col = 'name' if 'name' in test_df.columns else 'image'
    test_df['image_path'] = test_df[img_col].apply(lambda x: os.path.join(Config.TEST_IMG_DIR, x))
    
    ds = NakbaDataset(test_df, transforms=get_transforms(Config.IMG_SIZE), is_test=True)
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    model.eval()
    preds, names = [], []
    with torch.no_grad():
        for images, img_names in tqdm(loader):
            images = images.to(Config.DEVICE)
            _, predicted = model(images).max(1)
            preds.extend(predicted.cpu().numpy())
            names.extend(img_names)
    
    label_map = {0: 'destruction', 1: 'not_destruction'}
    sub_df = pd.DataFrame({'name': names, 'label': [label_map[p] for p in preds]})
    sub_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), index=False)
    
    with zipfile.ZipFile(os.path.join(Config.OUTPUT_DIR, 'predictions.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(Config.OUTPUT_DIR, 'predictions.csv'), arcname='predictions.csv')
    print("✅ Done")

if __name__ == '__main__':
    model = train()
    predict(model)
