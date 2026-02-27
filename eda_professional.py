"""
Professional EDA for Nakba Image Classification Challenge
=========================================================
Dataset: 2001 images from Gaza (Instagram) 
Task: Binary classification - Destroyed/Damaged Infrastructure vs Intact
Author: AI Researcher
Date: 2026-02-06
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from collections import Counter
import json
from datetime import datetime

# Configuration
BASE_DIR = Path(r"d:\ImgClassDevPhasePublic\ImgClassDevPhasePublic")
TRAIN_LABELS = BASE_DIR / "Train.xlsx"
VAL_LABELS = BASE_DIR / "Val.xlsx"
TRAIN_IMG_DIR = BASE_DIR / "Train"
VAL_IMG_DIR = BASE_DIR / "Val"
OUTPUT_DIR = Path(r"d:\ImgClassDevPhasePublic\EDA_Results")

# Create output directory
OUTPUT_DIR.mkdir(exist_ok=True)

def load_labels():
    """Load train and validation labels from Excel files."""
    print("=" * 80)
    print("LOADING DATASETS")
    print("=" * 80)
    
    train_df = pd.read_excel(TRAIN_LABELS)
    val_df = pd.read_excel(VAL_LABELS)
    
    print(f"\n📁 Train dataset: {len(train_df)} samples")
    print(f"📁 Val dataset: {len(val_df)} samples")
    print(f"📁 Total: {len(train_df) + len(val_df)} samples")
    
    return train_df, val_df

def analyze_label_distribution(train_df, val_df):
    """Analyze class distribution for both train and validation sets."""
    print("\n" + "=" * 80)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("=" * 80)
    
    results = {}
    
    # Find label column
    label_col = None
    for col in train_df.columns:
        if 'label' in col.lower() or 'class' in col.lower() or 'target' in col.lower():
            label_col = col
            break
    
    if label_col is None:
        # Try to identify from column types/values
        for col in train_df.columns:
            unique_vals = train_df[col].nunique()
            if unique_vals <= 5:  # Likely categorical
                label_col = col
                break
    
    print(f"\n🏷️  Detected label column: '{label_col}'")
    print(f"\nTrain columns: {list(train_df.columns)}")
    print(f"Val columns: {list(val_df.columns)}")
    
    if label_col:
        # Train distribution
        train_dist = train_df[label_col].value_counts()
        print(f"\n📊 TRAIN Distribution:")
        print("-" * 40)
        for label, count in train_dist.items():
            pct = count / len(train_df) * 100
            print(f"   {label}: {count} ({pct:.1f}%)")
        
        # Val distribution  
        val_dist = val_df[label_col].value_counts()
        print(f"\n📊 VAL Distribution:")
        print("-" * 40)
        for label, count in val_dist.items():
            pct = count / len(val_df) * 100
            print(f"   {label}: {count} ({pct:.1f}%)")
        
        # Class imbalance ratio
        train_ratio = train_dist.max() / train_dist.min()
        val_ratio = val_dist.max() / val_dist.min() if len(val_dist) > 1 else 1
        
        print(f"\n⚖️  Class Imbalance Ratio:")
        print(f"   Train: {train_ratio:.2f}:1")
        print(f"   Val: {val_ratio:.2f}:1")
        
        results['train_distribution'] = train_dist.to_dict()
        results['val_distribution'] = val_dist.to_dict()
        results['train_imbalance_ratio'] = train_ratio
        results['val_imbalance_ratio'] = val_ratio
        results['label_column'] = label_col
        
        # Distribution consistency check
        train_pcts = (train_dist / len(train_df) * 100).to_dict()
        val_pcts = (val_dist / len(val_df) * 100).to_dict()
        
        print(f"\n🔍 Distribution Consistency Check:")
        for label in train_pcts:
            if label in val_pcts:
                diff = abs(train_pcts[label] - val_pcts[label])
                status = "✅ OK" if diff < 5 else "⚠️ MISMATCH"
                print(f"   {label}: Train {train_pcts[label]:.1f}% vs Val {val_pcts.get(label, 0):.1f}% ({status})")
    
    return results, label_col

def analyze_image_properties(train_df, val_df, sample_size=100):
    """Analyze image properties: dimensions, file sizes, color stats."""
    print("\n" + "=" * 80)
    print("IMAGE PROPERTIES ANALYSIS")
    print("=" * 80)
    
    results = {
        'train': {'widths': [], 'heights': [], 'aspects': [], 'sizes': [], 'modes': []},
        'val': {'widths': [], 'heights': [], 'aspects': [], 'sizes': [], 'modes': []}
    }
    
    # Find image column
    img_col = None
    for col in train_df.columns:
        if 'image' in col.lower() or 'file' in col.lower() or 'name' in col.lower():
            img_col = col
            break
    
    if img_col is None:
        img_col = train_df.columns[0]  # Assume first column is image name
    
    print(f"\n🖼️  Image column: '{img_col}'")
    
    # Analyze train images
    print("\n📊 Analyzing Train Images...")
    train_images = os.listdir(TRAIN_IMG_DIR)
    sample_train = train_images[:min(sample_size, len(train_images))]
    
    for img_name in sample_train:
        img_path = TRAIN_IMG_DIR / img_name
        try:
            img = Image.open(img_path)
            w, h = img.size
            results['train']['widths'].append(w)
            results['train']['heights'].append(h)
            results['train']['aspects'].append(w/h)
            results['train']['sizes'].append(os.path.getsize(img_path) / 1024)  # KB
            results['train']['modes'].append(img.mode)
        except Exception as e:
            print(f"   ⚠️ Error reading {img_name}: {e}")
    
    # Analyze val images
    print("📊 Analyzing Val Images...")
    val_images = os.listdir(VAL_IMG_DIR)
    sample_val = val_images[:min(sample_size, len(val_images))]
    
    for img_name in sample_val:
        img_path = VAL_IMG_DIR / img_name
        try:
            img = Image.open(img_path)
            w, h = img.size
            results['val']['widths'].append(w)
            results['val']['heights'].append(h)
            results['val']['aspects'].append(w/h)
            results['val']['sizes'].append(os.path.getsize(img_path) / 1024)  # KB
            results['val']['modes'].append(img.mode)
        except Exception as e:
            print(f"   ⚠️ Error reading {img_name}: {e}")
    
    # Print statistics
    for split in ['train', 'val']:
        if results[split]['widths']:
            print(f"\n📐 {split.upper()} Image Statistics (sampled {len(results[split]['widths'])} images):")
            print("-" * 50)
            print(f"   Width:  min={min(results[split]['widths'])}, max={max(results[split]['widths'])}, avg={np.mean(results[split]['widths']):.0f}")
            print(f"   Height: min={min(results[split]['heights'])}, max={max(results[split]['heights'])}, avg={np.mean(results[split]['heights']):.0f}")
            print(f"   Aspect Ratio: min={min(results[split]['aspects']):.2f}, max={max(results[split]['aspects']):.2f}, avg={np.mean(results[split]['aspects']):.2f}")
            print(f"   File Size (KB): min={min(results[split]['sizes']):.1f}, max={max(results[split]['sizes']):.1f}, avg={np.mean(results[split]['sizes']):.1f}")
            print(f"   Color Modes: {Counter(results[split]['modes'])}")
    
    return results, img_col

def analyze_filename_patterns(train_df, val_df, img_col):
    """Extract insights from filename patterns."""
    print("\n" + "=" * 80)
    print("FILENAME PATTERN ANALYSIS (Potential Data Leakage Check)")
    print("=" * 80)
    
    train_images = os.listdir(TRAIN_IMG_DIR)
    val_images = os.listdir(VAL_IMG_DIR)
    
    # Extract unique IDs from filenames
    def extract_ids(filenames):
        ids = []
        for f in filenames:
            parts = f.replace('.png', '').split('_')
            if parts:
                ids.extend(parts[:3])  # First few parts likely contain IDs
        return ids
    
    train_ids = extract_ids(train_images)
    val_ids = extract_ids(val_images)
    
    # Check for overlapping patterns
    train_id_set = set(train_ids)
    val_id_set = set(val_ids)
    overlap = train_id_set.intersection(val_id_set)
    
    print(f"\n📝 Filename Analysis:")
    print(f"   Train images: {len(train_images)}")
    print(f"   Val images: {len(val_images)}")
    print(f"   Unique ID tokens in train: {len(train_id_set)}")
    print(f"   Unique ID tokens in val: {len(val_id_set)}")
    print(f"   Overlapping tokens: {len(overlap)}")
    
    # Check for same author/source patterns
    def extract_author_ids(filenames):
        """Instagram post IDs often have author ID as second component"""
        authors = []
        for f in filenames:
            parts = f.replace('.png', '').split('_')
            if len(parts) >= 2:
                authors.append(parts[1])
        return Counter(authors)
    
    train_authors = extract_author_ids(train_images)
    val_authors = extract_author_ids(val_images)
    
    print(f"\n👤 Author/Source Analysis:")
    print(f"   Unique authors in train: {len(train_authors)}")
    print(f"   Unique authors in val: {len(val_authors)}")
    print(f"   Most frequent train authors: {train_authors.most_common(5)}")
    print(f"   Most frequent val authors: {val_authors.most_common(5)}")
    
    # Check author overlap
    train_author_set = set(train_authors.keys())
    val_author_set = set(val_authors.keys())
    author_overlap = train_author_set.intersection(val_author_set)
    
    print(f"   Authors in both train & val: {len(author_overlap)}")
    
    return {
        'train_images': len(train_images),
        'val_images': len(val_images),
        'id_overlap': len(overlap),
        'unique_train_authors': len(train_authors),
        'unique_val_authors': len(val_authors),
        'author_overlap': len(author_overlap)
    }

def generate_modeling_insights(label_results, image_results, filename_results):
    """Generate actionable insights for modeling."""
    print("\n" + "=" * 80)
    print("🎯 MODELING INSIGHTS & RECOMMENDATIONS")
    print("=" * 80)
    
    insights = []
    
    # 1. Class imbalance insights
    if 'train_imbalance_ratio' in label_results:
        ratio = label_results['train_imbalance_ratio']
        if ratio > 1.5:
            insights.append({
                'category': 'Class Imbalance',
                'severity': 'HIGH' if ratio > 2 else 'MEDIUM',
                'finding': f'Train set has {ratio:.2f}:1 class imbalance',
                'recommendations': [
                    'Use stratified sampling for train/val splits',
                    'Consider class weights in loss function',
                    'Try oversampling minority class (SMOTE, augmentation)',
                    'Evaluate with F1, Precision, Recall instead of just Accuracy'
                ]
            })
    
    # 2. Image dimension insights
    if image_results['train']['widths']:
        widths = image_results['train']['widths']
        heights = image_results['train']['heights']
        if max(widths) - min(widths) > 500 or max(heights) - min(heights) > 500:
            insights.append({
                'category': 'Variable Image Sizes',
                'severity': 'MEDIUM',
                'finding': f'Large variance in image dimensions (W: {min(widths)}-{max(widths)}, H: {min(heights)}-{max(heights)})',
                'recommendations': [
                    'Resize all images to consistent size (e.g., 224x224, 384x384)',
                    'Consider center crop vs resize vs padding strategies',
                    'Test with multiple input sizes for best performance'
                ]
            })
    
    # 3. Data leakage check
    if filename_results.get('author_overlap', 0) > 0:
        insights.append({
            'category': 'Potential Data Leakage',
            'severity': 'WARNING',
            'finding': f'{filename_results["author_overlap"]} authors appear in both train and val sets',
            'recommendations': [
                'Consider author-based stratification to prevent leakage',
                'Test model performance by author to check for bias',
                'May need to resplit data by author for rigorous evaluation'
            ]
        })
    
    # 4. Small dataset insights
    total_samples = filename_results.get('train_images', 0) + filename_results.get('val_images', 0)
    if total_samples < 5000:
        insights.append({
            'category': 'Small Dataset',
            'severity': 'HIGH',
            'finding': f'Only {total_samples} total samples - risk of overfitting',
            'recommendations': [
                'Use pretrained models (transfer learning) - EfficientNet, ViT, ConvNeXt',
                'Heavy data augmentation (RandomCrop, Flip, ColorJitter, Rotate)',
                'Consider mixup/cutmix augmentation',
                'Use dropout and weight decay for regularization',
                'Try 5-fold cross-validation for robust evaluation',
                'Test Time Augmentation (TTA) for inference'
            ]
        })
    
    # 5. Domain-specific insights
    insights.append({
        'category': 'Domain Knowledge',
        'severity': 'INFO',
        'finding': 'Gaza destruction imagery from Instagram',
        'recommendations': [
            'Consider using models pretrained on satellite/aerial imagery',
            'Include GPS metadata if available for auxiliary features',
            'Test with models pretrained on similar domains (building damage, disaster)',
            'Consider ensemble of general ImageNet models + domain-specific models'
        ]
    })
    
    # 6. Instagram content insights
    insights.append({
        'category': 'Social Media Content',
        'severity': 'INFO', 
        'finding': 'Images from Instagram may have text overlays, filters',
        'recommendations': [
            'Consider OCR to extract text for multimodal approach',
            'Be aware of Instagram filters/compression artifacts',
            'Test with and without text regions masked',
            'Consider aspect ratio preservation (Instagram uses 1:1 or 4:5)'
        ]
    })
    
    # Print insights
    for i, insight in enumerate(insights, 1):
        severity_icon = {'HIGH': '🔴', 'MEDIUM': '🟡', 'WARNING': '⚠️', 'INFO': 'ℹ️'}.get(insight['severity'], '📝')
        print(f"\n{i}. {severity_icon} [{insight['severity']}] {insight['category']}")
        print(f"   Finding: {insight['finding']}")
        print(f"   Recommendations:")
        for rec in insight['recommendations']:
            print(f"      • {rec}")
    
    return insights

def generate_baseline_recommendations():
    """Generate baseline model recommendations."""
    print("\n" + "=" * 80)
    print("🚀 BASELINE MODEL RECOMMENDATIONS")
    print("=" * 80)
    
    recommendations = """
    ┌─────────────────────────────────────────────────────────────────────────────┐
    │                        RECOMMENDED APPROACH STACK                           │
    ├─────────────────────────────────────────────────────────────────────────────┤
    │                                                                             │
    │  1️⃣ QUICK BASELINE (0.5 day)                                               │
    │     • ResNet50/EfficientNet-B0 with ImageNet pretrained weights             │
    │     • Simple augmentations: RandomHorizontalFlip, Normalize                 │
    │     • Adam optimizer, lr=1e-4, cosine scheduler                             │
    │     • Expected: ~80% accuracy baseline                                      │
    │                                                                             │
    │  2️⃣ STRONG BASELINE (1-2 days)                                             │
    │     • EfficientNet-B4 or ConvNeXt-Base                                      │
    │     • Heavy augmentation: RandAugment, Mixup, Cutmix                        │
    │     • Focal Loss or Class-weighted CE for imbalance                         │
    │     • Expected: ~85-88% accuracy                                            │
    │                                                                             │
    │  3️⃣ COMPETITION SOLUTION (3-5 days)                                        │
    │     • Ensemble: EfficientNetV2-L + ConvNeXt-L + ViT-L + Swin-L             │
    │     • 5-Fold Stratified Cross-Validation                                    │
    │     • Progressive resizing (224 → 384 → 512)                                │
    │     • Test Time Augmentation (TTA)                                          │
    │     • Stacking/Blending ensemble                                            │
    │     • Expected: ~90%+ accuracy                                              │
    │                                                                             │
    └─────────────────────────────────────────────────────────────────────────────┘
    
    📌 KEY HYPERPARAMETERS TO TUNE:
    ├── Image size: 224, 384, 512
    ├── Batch size: 8, 16, 32 (limited by GPU memory)
    ├── Learning rate: 1e-4 to 5e-5
    ├── Weight decay: 1e-4 to 1e-2
    ├── Dropout: 0.2 to 0.5
    └── Mixup alpha: 0.2 to 0.4
    
    📌 EVALUATION METRICS (for leaderboard):
    ├── Primary: F1-Score (macro) - handles class imbalance
    ├── Secondary: Accuracy
    ├── Also track: Precision, Recall per class
    └── Confusion Matrix analysis
    
    📌 LIBRARIES TO USE:
    ├── timm: Pretrained models
    ├── albumentations: Augmentations
    ├── pytorch-lightning: Training loop
    └── wandb/mlflow: Experiment tracking
    """
    print(recommendations)

def save_results(label_results, image_results, filename_results, insights):
    """Save all EDA results to files."""
    print("\n" + "=" * 80)
    print("💾 SAVING RESULTS")
    print("=" * 80)
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'label_analysis': label_results,
        'filename_analysis': filename_results,
        'insights': insights
    }
    
    # Save as JSON
    json_path = OUTPUT_DIR / "eda_results.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"   ✅ Saved JSON results: {json_path}")
    
    return results

def main():
    """Run complete EDA pipeline."""
    print("\n" + "🔬" * 40)
    print("\n   PROFESSIONAL EDA: NAKBA IMAGE CLASSIFICATION")
    print("   Competition: Nakba-NLP 2026 Workshop @ LREC 2026")
    print("\n" + "🔬" * 40)
    
    # Load data
    train_df, val_df = load_labels()
    
    # Analyze labels
    label_results, label_col = analyze_label_distribution(train_df, val_df)
    
    # Analyze images
    image_results, img_col = analyze_image_properties(train_df, val_df, sample_size=200)
    
    # Analyze filenames
    filename_results = analyze_filename_patterns(train_df, val_df, img_col)
    
    # Generate insights
    insights = generate_modeling_insights(label_results, image_results, filename_results)
    
    # Generate baseline recommendations
    generate_baseline_recommendations()
    
    # Save results
    save_results(label_results, image_results, filename_results, insights)
    
    print("\n" + "=" * 80)
    print("✅ EDA COMPLETE!")
    print("=" * 80)

if __name__ == "__main__":
    main()
