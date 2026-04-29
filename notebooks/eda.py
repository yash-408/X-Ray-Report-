"""
================================================
  Phase 2 — Exploratory Data Analysis (EDA)
  X-Ray Analyzer Project
================================================
  Generates 7 analysis plots saved to:
  outputs/eda/
================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend (no popup windows)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
from collections import Counter

# ── Config ────────────────────────────────────────────────────
BASE_DIR  = r"e:\Projects\DL\X-RAY"
BAL_DIR   = os.path.join(BASE_DIR, "balanced_dataset")
IMG_DIR   = os.path.join(BASE_DIR, "images", "images_normalized")
OUT_DIR   = os.path.join(BASE_DIR, "outputs", "eda")
os.makedirs(OUT_DIR, exist_ok=True)

# Style
plt.rcParams.update({
    'figure.facecolor' : '#0f1117',
    'axes.facecolor'   : '#1a1d27',
    'axes.edgecolor'   : '#3a3d4d',
    'axes.labelcolor'  : '#e0e0e0',
    'xtick.color'      : '#b0b0b0',
    'ytick.color'      : '#b0b0b0',
    'text.color'       : '#e0e0e0',
    'grid.color'       : '#2a2d3a',
    'grid.alpha'       : 0.5,
    'font.family'      : 'DejaVu Sans',
})

COLORS = ['#60a5fa','#34d399','#f97316','#a78bfa',
          '#fb7185','#facc15','#22d3ee','#4ade80','#f472b6']

print("=" * 55)
print("  PHASE 2 — EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# ── Load Data ─────────────────────────────────────────────────
print("\n  Loading datasets...")
train_df = pd.read_csv(os.path.join(BAL_DIR, "train.csv"))
val_df   = pd.read_csv(os.path.join(BAL_DIR, "val.csv"))
test_df  = pd.read_csv(os.path.join(BAL_DIR, "test.csv"))
full_df  = pd.concat([train_df, val_df, test_df], ignore_index=True)
proj_df  = pd.read_csv(os.path.join(BASE_DIR, "indiana_projections.csv"))

print(f"  Train : {len(train_df)} | Val : {len(val_df)} | Test : {len(test_df)}")
print(f"  Full  : {len(full_df)} patients")
print(f"  Cols  : {full_df.columns.tolist()}\n")


# ══════════════════════════════════════════════════════════════
# PLOT 1 — Class Distribution (Train / Val / Test)
# ══════════════════════════════════════════════════════════════
print("  [1/7] Class Distribution...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Disease Class Distribution Across Splits', fontsize=16,
             color='white', fontweight='bold', y=1.02)

for ax, (df, title) in zip(axes, [
    (train_df, f'Training Set  ({len(train_df)})'),
    (val_df,   f'Validation Set ({len(val_df)})'),
    (test_df,  f'Test Set       ({len(test_df)})')
]):
    counts = df['primary_label'].value_counts()
    bars   = ax.barh(counts.index, counts.values,
                     color=COLORS[:len(counts)], edgecolor='#0f1117', linewidth=0.8)
    for bar, val in zip(bars, counts.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                str(val), va='center', fontsize=9, color='#e0e0e0')
    ax.set_title(title, fontsize=12, color='white', pad=10)
    ax.set_xlabel('Count', fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    ax.set_facecolor('#1a1d27')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
path = os.path.join(OUT_DIR, "01_class_distribution.png")
plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(f"     Saved: {path}")


# ══════════════════════════════════════════════════════════════
# PLOT 2 — Sample X-Rays Per Disease Class
# ══════════════════════════════════════════════════════════════
print("  [2/7] Sample X-Rays per Class...")

classes = sorted(full_df['primary_label'].dropna().unique())
# Drop Pulmonary Congestion (too few samples for good display)
classes = [c for c in classes if c != 'Pulmonary Congestion']
n_cls   = len(classes)

fig, axes = plt.subplots(2, (n_cls + 1) // 2, figsize=(22, 10))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Sample Frontal X-Ray — One Per Disease Class',
             fontsize=16, color='white', fontweight='bold', y=1.01)
axes = axes.flatten()

for i, cls in enumerate(classes):
    rows = full_df[(full_df['primary_label'] == cls) &
                   (full_df['frontal_img'].notna())]
    if rows.empty:
        axes[i].axis('off')
        continue
    fname = rows.iloc[0]['frontal_img']
    img_path = os.path.join(IMG_DIR, fname)
    if not os.path.exists(img_path):
        axes[i].axis('off')
        continue
    img = Image.open(img_path).convert('L')
    axes[i].imshow(img, cmap='bone')
    axes[i].set_title(cls, fontsize=10, color=COLORS[i % len(COLORS)],
                      fontweight='bold', pad=5)
    axes[i].axis('off')
    count = len(full_df[full_df['primary_label'] == cls])
    axes[i].text(0.5, -0.05, f'n={count}', transform=axes[i].transAxes,
                 ha='center', fontsize=9, color='#888')

for j in range(i+1, len(axes)):
    axes[j].axis('off')

plt.tight_layout()
path = os.path.join(OUT_DIR, "02_sample_xrays.png")
plt.savefig(path, dpi=130, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(f"     Saved: {path}")


# ══════════════════════════════════════════════════════════════
# PLOT 3 — Report Text Length Statistics
# ══════════════════════════════════════════════════════════════
print("  [3/7] Report Text Length Stats...")

full_df['impression_words'] = full_df['impression'].dropna().apply(
    lambda x: len(str(x).split()))
full_df['findings_words']   = full_df['findings'].dropna().apply(
    lambda x: len(str(x).split()))

stats = full_df[['impression_words', 'findings_words']].describe().round(1)
print(f"\n     Text Length Stats:\n{stats}\n")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Radiology Report — Word Count Distribution',
             fontsize=14, color='white', fontweight='bold')

for ax, col, label, color in zip(
    axes,
    ['impression_words', 'findings_words'],
    ['Impression', 'Findings'],
    ['#60a5fa', '#34d399']
):
    data = full_df[col].dropna()
    ax.hist(data, bins=30, color=color, alpha=0.85, edgecolor='#0f1117', linewidth=0.5)
    ax.axvline(data.mean(),   color='#facc15', linestyle='--', linewidth=1.5,
               label=f'Mean: {data.mean():.0f}')
    ax.axvline(data.median(), color='#fb7185', linestyle='--', linewidth=1.5,
               label=f'Median: {data.median():.0f}')
    ax.set_title(f'{label} Word Count', fontsize=12, color='white')
    ax.set_xlabel('Word Count', fontsize=10)
    ax.set_ylabel('Number of Reports', fontsize=10)
    ax.legend(fontsize=9)
    ax.set_facecolor('#1a1d27')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3)

# Add GPT-2 max_length indicator
for ax in axes:
    ax.axvline(128, color='#f97316', linestyle=':', linewidth=1.5,
               label='GPT-2 max_length=128')
    ax.legend(fontsize=9)

plt.tight_layout()
path = os.path.join(OUT_DIR, "03_text_length_distribution.png")
plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(f"     Saved: {path}")


# ══════════════════════════════════════════════════════════════
# PLOT 4 — Null / Missing Values Audit
# ══════════════════════════════════════════════════════════════
print("  [4/7] Null Values Audit...")

null_counts = full_df.isnull().sum()
null_pct    = (null_counts / len(full_df) * 100).round(1)
null_df     = pd.DataFrame({'Missing': null_counts, 'Pct': null_pct})
null_df     = null_df[null_df['Missing'] > 0].sort_values('Missing', ascending=True)

print(f"\n     Missing Values:\n{null_df}\n")

fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#1a1d27')
bars = ax.barh(null_df.index, null_df['Pct'],
               color=['#f97316' if p > 30 else '#60a5fa' for p in null_df['Pct']],
               edgecolor='#0f1117', linewidth=0.8)
for bar, (_, row) in zip(bars, null_df.iterrows()):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f"{row['Missing']} rows ({row['Pct']}%)",
            va='center', fontsize=10, color='#e0e0e0')
ax.set_xlabel('Missing (%)', fontsize=11)
ax.set_title('Missing Values per Column', fontsize=14, color='white', pad=10)
ax.axvline(30, color='#fb7185', linestyle='--', linewidth=1, alpha=0.7, label='30% threshold')
ax.legend(fontsize=9)
ax.grid(axis='x', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
path = os.path.join(OUT_DIR, "04_missing_values.png")
plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(f"     Saved: {path}")


# ══════════════════════════════════════════════════════════════
# PLOT 5 — Image Resolution Distribution
# ══════════════════════════════════════════════════════════════
print("  [5/7] Image Resolution Check (sampling 200 images)...")

img_files = os.listdir(IMG_DIR)[:200]
widths, heights = [], []
for fname in img_files:
    try:
        img = Image.open(os.path.join(IMG_DIR, fname))
        w, h = img.size
        widths.append(w)
        heights.append(h)
    except Exception:
        pass

print(f"     Width  -> min:{min(widths)} max:{max(widths)} mean:{np.mean(widths):.0f}")
print(f"     Height -> min:{min(heights)} max:{max(heights)} mean:{np.mean(heights):.0f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('X-Ray Image Resolution Distribution (200 samples)',
             fontsize=13, color='white', fontweight='bold')

for ax, data, label, color in zip(
    axes,
    [widths, heights],
    ['Width (pixels)', 'Height (pixels)'],
    ['#a78bfa', '#34d399']
):
    ax.hist(data, bins=25, color=color, alpha=0.85, edgecolor='#0f1117')
    ax.axvline(224, color='#facc15', linestyle='--', linewidth=1.5,
               label='Target resize: 224px')
    ax.set_xlabel(label, fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.set_title(label, fontsize=11, color='white')
    ax.legend(fontsize=9)
    ax.set_facecolor('#1a1d27')
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
path = os.path.join(OUT_DIR, "05_image_resolutions.png")
plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(f"     Saved: {path}")


# ══════════════════════════════════════════════════════════════
# PLOT 6 — Frontal vs Lateral per Class
# ══════════════════════════════════════════════════════════════
print("  [6/7] Frontal vs Lateral per Class...")

merged = full_df.merge(proj_df, left_on='uid', right_on='uid')
proj_class = merged.groupby(['primary_label', 'projection']).size().unstack(fill_value=0)

fig, ax = plt.subplots(figsize=(13, 6))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#1a1d27')

x       = np.arange(len(proj_class))
width   = 0.38
cols    = proj_class.columns.tolist()

for i, (col, color) in enumerate(zip(cols, ['#60a5fa', '#34d399'])):
    offset = (i - 0.5) * width
    bars   = ax.bar(x + offset, proj_class[col], width,
                    label=col, color=color, alpha=0.88, edgecolor='#0f1117')

ax.set_xticks(x)
ax.set_xticklabels(proj_class.index, rotation=30, ha='right', fontsize=9)
ax.set_ylabel('Number of Images', fontsize=11)
ax.set_title('Frontal vs Lateral X-Ray Count per Disease Class',
             fontsize=13, color='white', pad=10)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
path = os.path.join(OUT_DIR, "06_frontal_vs_lateral.png")
plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(f"     Saved: {path}")


# ══════════════════════════════════════════════════════════════
# PLOT 7 — Top Words in Impressions per Class
# ══════════════════════════════════════════════════════════════
print("  [7/7] Top Words in Impressions per Class...")

# Common stopwords to filter out
STOP = {'the','a','an','is','are','no','of','and','in','was','with',
        'there','has','been','to','at','or','on','for','not','any',
        'mild','moderate','which','this','that','it','from','as','normal'}

selected_classes = ['Cardiomegaly','Pleural Effusion','Opacity',
                    'Pulmonary Atelectasis','normal']
fig, axes = plt.subplots(1, len(selected_classes), figsize=(22, 5))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Top Words in Impression Text — Per Class',
             fontsize=14, color='white', fontweight='bold', y=1.02)

for ax, cls, color in zip(axes, selected_classes, COLORS):
    rows   = full_df[full_df['primary_label'] == cls]['impression'].dropna()
    words  = []
    for txt in rows:
        words.extend([w.lower().strip('.,;:()') for w in str(txt).split()
                      if w.lower().strip('.,;:()') not in STOP and len(w) > 3])
    top10 = Counter(words).most_common(10)
    if not top10:
        ax.axis('off')
        continue
    labels_w, counts = zip(*top10)
    bars = ax.barh(list(reversed(labels_w)), list(reversed(counts)),
                   color=color, alpha=0.85, edgecolor='#0f1117')
    ax.set_title(cls, fontsize=10, color=color, fontweight='bold')
    ax.set_facecolor('#1a1d27')
    ax.tick_params(labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
path = os.path.join(OUT_DIR, "07_top_words_per_class.png")
plt.savefig(path, dpi=130, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(f"     Saved: {path}")


# ══════════════════════════════════════════════════════════════
# PRINT EDA SUMMARY — Key Insights for Training
# ══════════════════════════════════════════════════════════════
print()
print("=" * 55)
print("  EDA COMPLETE — KEY INSIGHTS FOR TRAINING")
print("=" * 55)

imp_mean = full_df['impression_words'].mean()
imp_max  = full_df['impression_words'].max()
print(f"""
  Dataset
  -------
  Total patients     : {len(full_df)}
  Train / Val / Test : {len(train_df)} / {len(val_df)} / {len(test_df)}
  Disease classes    : {full_df['primary_label'].nunique()}
  Images on disk     : {len(os.listdir(IMG_DIR))}

  Critical Training Decisions
  ---------------------------
  [1] Drop class   : "Pulmonary Congestion" (only 7 samples)
                     Use 9 classes in your model

  [2] Image resize : 224 x 224 px (images vary in size)
                     Convert grayscale -> 3-channel stack

  [3] GPT-2 setting: max_length = 128 tokens
                     Impression avg={imp_mean:.0f} words, max={imp_max:.0f}

  [4] Missing data  : 'findings' has ~{full_df['findings'].isna().sum()} NaN rows
                     Use 'impression' as PRIMARY training target for GPT-2
                     (impression has only {full_df['impression'].isna().sum()} NaN rows)

  [5] Both views   : Every patient has Frontal + Lateral image
                     Use frontal_img for Phase 3 (classification)
                     Use both for Phase 4+ (advanced report gen)

  [6] Augmentations: Apply HorizontalFlip, BrightnessContrast,
                     ShiftScaleRotate to fight small dataset size

  Output Plots Saved
  ------------------
  outputs/eda/01_class_distribution.png
  outputs/eda/02_sample_xrays.png
  outputs/eda/03_text_length_distribution.png
  outputs/eda/04_missing_values.png
  outputs/eda/05_image_resolutions.png
  outputs/eda/06_frontal_vs_lateral.png
  outputs/eda/07_top_words_per_class.png
""")
print("=" * 55)
print("  Next Step: Phase 3 — Train Disease Classifier")
print("=" * 55)
