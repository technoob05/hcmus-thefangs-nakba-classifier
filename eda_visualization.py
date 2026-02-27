"""
Advanced Visualization for Nakba Image Classification EDA
==========================================================
Generates publication-quality visualizations for competition insights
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

# Configuration
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

BASE_DIR = Path(r"d:\ImgClassDevPhasePublic\ImgClassDevPhasePublic")
TRAIN_LABELS = BASE_DIR / "Train.xlsx"
VAL_LABELS = BASE_DIR / "Val.xlsx"
TRAIN_IMG_DIR = BASE_DIR / "Train"
VAL_IMG_DIR = BASE_DIR / "Val"
OUTPUT_DIR = Path(r"d:\ImgClassDevPhasePublic\EDA_Results")
OUTPUT_DIR.mkdir(exist_ok=True)

def load_data():
    """Load train and validation data."""
    train_df = pd.read_excel(TRAIN_LABELS)
    val_df = pd.read_excel(VAL_LABELS)
    return train_df, val_df

def get_label_column(df):
    """Find the label column in dataframe."""
    for col in df.columns:
        if 'label' in col.lower() or 'class' in col.lower() or 'target' in col.lower():
            return col
    # Try to find categorical column
    for col in df.columns:
        if df[col].nunique() <= 5:
            return col
    return df.columns[-1]

def plot_class_distribution(train_df, val_df, label_col):
    """Create class distribution visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Train distribution
    train_counts = train_df[label_col].value_counts()
    colors = ['#e74c3c' if 'destroy' in str(x).lower() or 'damage' in str(x).lower() else '#2ecc71' 
              for x in train_counts.index]
    axes[0].bar(range(len(train_counts)), train_counts.values, color=colors)
    axes[0].set_xticks(range(len(train_counts)))
    axes[0].set_xticklabels([str(x)[:20] for x in train_counts.index], rotation=45, ha='right')
    axes[0].set_title(f'Train Distribution (n={len(train_df)})', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Count')
    for i, v in enumerate(train_counts.values):
        axes[0].text(i, v + 10, f'{v}\n({v/len(train_df)*100:.1f}%)', ha='center', fontsize=10)
    
    # Val distribution
    val_counts = val_df[label_col].value_counts()
    colors = ['#e74c3c' if 'destroy' in str(x).lower() or 'damage' in str(x).lower() else '#2ecc71' 
              for x in val_counts.index]
    axes[1].bar(range(len(val_counts)), val_counts.values, color=colors)
    axes[1].set_xticks(range(len(val_counts)))
    axes[1].set_xticklabels([str(x)[:20] for x in val_counts.index], rotation=45, ha='right')
    axes[1].set_title(f'Val Distribution (n={len(val_df)})', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Count')
    for i, v in enumerate(val_counts.values):
        axes[1].text(i, v + 3, f'{v}\n({v/len(val_df)*100:.1f}%)', ha='center', fontsize=10)
    
    # Combined pie chart
    total_counts = train_counts.add(val_counts, fill_value=0)
    colors = ['#e74c3c' if 'destroy' in str(x).lower() or 'damage' in str(x).lower() else '#2ecc71' 
              for x in total_counts.index]
    wedges, texts, autotexts = axes[2].pie(total_counts.values, labels=[str(x)[:15] for x in total_counts.index],
                                            autopct='%1.1f%%', colors=colors, explode=[0.02]*len(total_counts))
    axes[2].set_title(f'Total Distribution (n={len(train_df)+len(val_df)})', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'class_distribution.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("✅ Saved: class_distribution.png")

def plot_image_dimensions(sample_size=300):
    """Analyze and plot image dimension distributions."""
    train_images = os.listdir(TRAIN_IMG_DIR)[:sample_size]
    val_images = os.listdir(VAL_IMG_DIR)[:sample_size]
    
    train_dims = {'width': [], 'height': [], 'aspect': [], 'size_kb': []}
    val_dims = {'width': [], 'height': [], 'aspect': [], 'size_kb': []}
    
    for img_name in train_images:
        try:
            img_path = TRAIN_IMG_DIR / img_name
            img = Image.open(img_path)
            w, h = img.size
            train_dims['width'].append(w)
            train_dims['height'].append(h)
            train_dims['aspect'].append(w/h)
            train_dims['size_kb'].append(os.path.getsize(img_path) / 1024)
        except:
            pass
    
    for img_name in val_images:
        try:
            img_path = VAL_IMG_DIR / img_name
            img = Image.open(img_path)
            w, h = img.size
            val_dims['width'].append(w)
            val_dims['height'].append(h)
            val_dims['aspect'].append(w/h)
            val_dims['size_kb'].append(os.path.getsize(img_path) / 1024)
        except:
            pass
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Width distribution
    axes[0, 0].hist(train_dims['width'], bins=30, alpha=0.7, label='Train', color='#3498db')
    axes[0, 0].hist(val_dims['width'], bins=30, alpha=0.7, label='Val', color='#e74c3c')
    axes[0, 0].set_xlabel('Width (px)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Image Width Distribution', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].axvline(np.mean(train_dims['width']), color='#3498db', linestyle='--', alpha=0.8)
    
    # Height distribution
    axes[0, 1].hist(train_dims['height'], bins=30, alpha=0.7, label='Train', color='#3498db')
    axes[0, 1].hist(val_dims['height'], bins=30, alpha=0.7, label='Val', color='#e74c3c')
    axes[0, 1].set_xlabel('Height (px)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Image Height Distribution', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].axvline(np.mean(train_dims['height']), color='#3498db', linestyle='--', alpha=0.8)
    
    # Aspect ratio
    axes[1, 0].hist(train_dims['aspect'], bins=30, alpha=0.7, label='Train', color='#3498db')
    axes[1, 0].hist(val_dims['aspect'], bins=30, alpha=0.7, label='Val', color='#e74c3c')
    axes[1, 0].set_xlabel('Aspect Ratio (W/H)')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Aspect Ratio Distribution', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].axvline(1.0, color='green', linestyle='--', label='1:1 (square)')
    
    # File size
    axes[1, 1].hist(train_dims['size_kb'], bins=30, alpha=0.7, label='Train', color='#3498db')
    axes[1, 1].hist(val_dims['size_kb'], bins=30, alpha=0.7, label='Val', color='#e74c3c')
    axes[1, 1].set_xlabel('File Size (KB)')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('File Size Distribution', fontweight='bold')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'image_dimensions.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("✅ Saved: image_dimensions.png")
    
    return train_dims, val_dims

def plot_sample_images(train_df, label_col, num_per_class=6):
    """Plot sample images from each class."""
    classes = train_df[label_col].unique()
    img_col = train_df.columns[0]  # First column is usually image name
    
    fig, axes = plt.subplots(len(classes), num_per_class, figsize=(num_per_class*2.5, len(classes)*2.5))
    
    if len(classes) == 1:
        axes = axes.reshape(1, -1)
    
    for i, cls in enumerate(classes):
        cls_samples = train_df[train_df[label_col] == cls][img_col].values[:num_per_class]
        
        for j, img_name in enumerate(cls_samples):
            img_path = TRAIN_IMG_DIR / img_name
            if img_path.exists():
                try:
                    img = Image.open(img_path)
                    axes[i, j].imshow(img)
                    axes[i, j].axis('off')
                    if j == 0:
                        axes[i, j].set_title(f'{str(cls)[:25]}', fontsize=10, fontweight='bold')
                except:
                    axes[i, j].axis('off')
            else:
                axes[i, j].axis('off')
    
    plt.suptitle('Sample Images per Class', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'sample_images.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("✅ Saved: sample_images.png")

def plot_author_analysis():
    """Analyze author distribution for data leakage check."""
    train_images = os.listdir(TRAIN_IMG_DIR)
    val_images = os.listdir(VAL_IMG_DIR)
    
    def extract_authors(filenames):
        authors = []
        for f in filenames:
            parts = f.replace('.png', '').split('_')
            if len(parts) >= 2:
                authors.append(parts[1])
        return Counter(authors)
    
    train_authors = extract_authors(train_images)
    val_authors = extract_authors(val_images)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Top authors in train
    top_train = train_authors.most_common(15)
    axes[0].barh(range(len(top_train)), [x[1] for x in top_train], color='#3498db')
    axes[0].set_yticks(range(len(top_train)))
    axes[0].set_yticklabels([x[0][:12] for x in top_train])
    axes[0].set_xlabel('Number of Images')
    axes[0].set_title('Top 15 Authors in Train', fontweight='bold')
    axes[0].invert_yaxis()
    
    # Author overlap analysis
    train_set = set(train_authors.keys())
    val_set = set(val_authors.keys())
    overlap = train_set.intersection(val_set)
    train_only = train_set - val_set
    val_only = val_set - train_set
    
    labels = ['Train Only', 'Both Train & Val', 'Val Only']
    sizes = [len(train_only), len(overlap), len(val_only)]
    colors = ['#3498db', '#9b59b6', '#e74c3c']
    explode = (0, 0.1, 0)
    
    axes[1].pie(sizes, explode=explode, labels=labels, autopct='%1.1f%%',
                colors=colors, startangle=90)
    axes[1].set_title(f'Author Overlap Analysis\n({len(overlap)} shared authors)', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'author_analysis.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("✅ Saved: author_analysis.png")

def create_summary_stats(train_df, val_df, label_col, train_dims, val_dims):
    """Create summary statistics table."""
    summary = {
        'Dataset Statistics': {
            'Train Samples': len(train_df),
            'Val Samples': len(val_df),
            'Total Samples': len(train_df) + len(val_df),
            'Train/Val Ratio': f"{len(train_df)/(len(train_df)+len(val_df))*100:.1f}% / {len(val_df)/(len(train_df)+len(val_df))*100:.1f}%"
        },
        'Class Distribution': {
            cls: f"{(train_df[label_col]==cls).sum()} train / {(val_df[label_col]==cls).sum()} val"
            for cls in train_df[label_col].unique()
        },
        'Image Properties (Train)': {
            'Avg Width': f"{np.mean(train_dims['width']):.0f} px",
            'Avg Height': f"{np.mean(train_dims['height']):.0f} px",
            'Avg Aspect Ratio': f"{np.mean(train_dims['aspect']):.2f}",
            'Avg File Size': f"{np.mean(train_dims['size_kb']):.1f} KB"
        }
    }
    
    with open(OUTPUT_DIR / 'summary_stats.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print("✅ Saved: summary_stats.json")
    
    return summary

def main():
    """Run visualization pipeline."""
    print("\n" + "📊" * 40)
    print("\n   GENERATING EDA VISUALIZATIONS")
    print("\n" + "📊" * 40 + "\n")
    
    # Load data
    train_df, val_df = load_data()
    label_col = get_label_column(train_df)
    print(f"📊 Label column: '{label_col}'")
    print(f"📊 Classes: {train_df[label_col].unique().tolist()}")
    
    # Generate visualizations
    print("\n🎨 Creating visualizations...")
    
    plot_class_distribution(train_df, val_df, label_col)
    train_dims, val_dims = plot_image_dimensions()
    plot_sample_images(train_df, label_col)
    plot_author_analysis()
    summary = create_summary_stats(train_df, val_df, label_col, train_dims, val_dims)
    
    print("\n" + "=" * 60)
    print("✅ ALL VISUALIZATIONS SAVED TO:", OUTPUT_DIR)
    print("=" * 60)
    
    # Print summary
    print("\n📋 QUICK SUMMARY:")
    print(f"   • Train: {len(train_df)} | Val: {len(val_df)}")
    print(f"   • Classes: {list(train_df[label_col].unique())}")
    print(f"   • Class ratio: {train_df[label_col].value_counts().to_dict()}")
    print(f"   • Avg image size: {np.mean(train_dims['width']):.0f}x{np.mean(train_dims['height']):.0f}")

if __name__ == "__main__":
    main()
