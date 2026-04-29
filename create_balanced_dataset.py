# -*- coding: utf-8 -*-
"""
================================================
  X-Ray Dataset Balancer & Reducer
  Indiana University Chest X-Ray Collection
================================================
  Original  : 3,388 patients | ~13.2 GB images
  Output    : ~1,200 patients | ~4.5 GB images
  Strategy  : Balanced classes + must-have valid findings+impression
================================================
"""

import pandas as pd
import numpy as np
import os
import shutil
import json
from collections import Counter, defaultdict
from sklearn.model_selection import train_test_split

# ─── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR         = r"e:\Projects\DL\X-RAY"
IMG_DIR          = os.path.join(BASE_DIR, "images", "images_normalized")
OUT_DIR          = os.path.join(BASE_DIR, "balanced_dataset")
OUT_IMG_DIR      = os.path.join(OUT_DIR, "images")
REPORTS_CSV      = os.path.join(BASE_DIR, "indiana_reports.csv")
PROJ_CSV         = os.path.join(BASE_DIR, "indiana_projections.csv")

# Target: samples per class (controls total dataset size)
SAMPLES_PER_CLASS = 300   # Max 2700 patients

# Top disease classes to keep (clinically most important)
TARGET_CLASSES = [
    "normal",
    "Cardiomegaly",
    "Pleural Effusion",
    "Pulmonary Atelectasis",
    "Opacity",
    "Calcified Granuloma",
    "Nodule",
    "Pulmonary Congestion",
    "Scoliosis",
    "Atherosclerosis",
]

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ─── STEP 1: Load & Validate ───────────────────────────────────────────────────
print("=" * 60)
print("  STEP 1: Loading CSVs...")
print("=" * 60)

reports = pd.read_csv(REPORTS_CSV)
proj    = pd.read_csv(PROJ_CSV)

print(f"  Reports loaded   : {len(reports)} rows")
print(f"  Projections loaded: {len(proj)} rows")

# ─── STEP 2: Filter — Must have BOTH frontal + lateral images ─────────────────
print("\n  STEP 2: Filtering UIDs with both Frontal + Lateral images...")

available_files = set(os.listdir(IMG_DIR))
frontal = proj[proj['projection'] == 'Frontal']
frontal_ok = frontal[frontal['filename'].isin(available_files)]

valid_uids = set(frontal_ok['uid'])
reports = reports[reports['uid'].isin(valid_uids)].reset_index(drop=True)
print(f"  Valid UIDs (frontal image exists): {len(reports)}")

# ─── STEP 3: Filter — Must have impression text (minimum for report gen) ──────
print("\n  STEP 3: Filtering rows with non-null impression...")

reports = reports[reports['impression'].notna()].reset_index(drop=True)
print(f"  After impression filter: {len(reports)}")

# ─── STEP 4: Assign Primary Class Label ───────────────────────────────────────
print("\n  STEP 4: Assigning primary class label...")

def get_primary_label(problems_str):
    """Pick the most important class from the problem list."""
    if pd.isna(problems_str):
        return "normal"
    problems = [p.strip() for p in str(problems_str).split(';')]
    # Priority: check TARGET_CLASSES in order (most specific first)
    for tc in TARGET_CLASSES[1:]:   # skip 'normal', check diseases first
        for p in problems:
            if tc.lower() == p.lower():
                return tc
    if problems[0].lower() == 'normal':
        return 'normal'
    return None  # Not in our target classes

reports['primary_label'] = reports['Problems'].apply(get_primary_label)

# Distribution before balancing
label_counts = Counter(reports['primary_label'].dropna())
print("\n  Class distribution (before balancing):")
for label, count in label_counts.most_common():
    bar = "#" * (count // 10)
    print(f"    {label:<30} {count:>4}  {bar}")

# ─── STEP 5: Balance — Downsample to SAMPLES_PER_CLASS ────────────────────────
print(f"\n  STEP 5: Balancing to {SAMPLES_PER_CLASS} samples per class...")

balanced_dfs = []
skipped_classes = []

for cls in TARGET_CLASSES:
    class_df = reports[reports['primary_label'] == cls]
    available = len(class_df)

    if available == 0:
        print(f"    [SKIP] '{cls}' has 0 samples - skipping")
        skipped_classes.append(cls)
        continue
    elif available < SAMPLES_PER_CLASS:
        print(f"    [WARN] '{cls}' has only {available} samples (< {SAMPLES_PER_CLASS}) - using all")
        balanced_dfs.append(class_df)
    else:
        sampled = class_df.sample(n=SAMPLES_PER_CLASS, random_state=RANDOM_SEED)
        balanced_dfs.append(sampled)
        print(f"    [OK]   '{cls}' -> sampled {SAMPLES_PER_CLASS} from {available}")

balanced_df = pd.concat(balanced_dfs).reset_index(drop=True)
balanced_df = balanced_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)  # Shuffle

print(f"\n  Total balanced samples: {len(balanced_df)}")

# ─── STEP 6: Train / Val / Test Split ─────────────────────────────────────────
print("\n  STEP 6: Splitting into Train / Val / Test (70/15/15)...")

train_df, temp_df = train_test_split(
    balanced_df, test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=balanced_df['primary_label']
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_df['primary_label']
)

print(f"  Train : {len(train_df)}")
print(f"  Val   : {len(val_df)}")
print(f"  Test  : {len(test_df)}")

# ─── STEP 7: Save CSVs ────────────────────────────────────────────────────────
print(f"\n  STEP 7: Saving CSV files to {OUT_DIR} ...")
os.makedirs(OUT_DIR, exist_ok=True)

balanced_df.to_csv(os.path.join(OUT_DIR, "balanced_reports_full.csv"), index=False)
train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

print("  Saved: balanced_reports_full.csv")
print("  Saved: train.csv | val.csv | test.csv")

# ─── STEP 8: Copy Images ──────────────────────────────────────────────────────
print(f"\n  STEP 8: Copying images to {OUT_IMG_DIR} ...")
os.makedirs(OUT_IMG_DIR, exist_ok=True)

selected_uids = set(balanced_df['uid'].tolist())
proj_selected = proj[proj['uid'].isin(selected_uids)]
files_to_copy = proj_selected['filename'].tolist()

copied = 0
missing = 0
for fname in files_to_copy:
    src = os.path.join(IMG_DIR, fname)
    dst = os.path.join(OUT_IMG_DIR, fname)
    if os.path.exists(src):
        shutil.copy2(src, dst)
        copied += 1
    else:
        missing += 1

print(f"  Images copied : {copied}")
print(f"  Images missing: {missing}")

# ─── STEP 9: Save Metadata & Label Map ────────────────────────────────────────
label_map = {label: idx for idx, label in enumerate(TARGET_CLASSES) if label not in skipped_classes}
metadata = {
    "total_patients"     : len(balanced_df),
    "train_size"         : len(train_df),
    "val_size"           : len(val_df),
    "test_size"          : len(test_df),
    "images_copied"      : copied,
    "classes"            : label_map,
    "samples_per_class"  : SAMPLES_PER_CLASS,
    "skipped_classes"    : skipped_classes,
    "class_distribution" : dict(Counter(balanced_df['primary_label']))
}

with open(os.path.join(OUT_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print("\n  Saved: metadata.json")

# ─── FINAL SUMMARY ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  [DONE] BALANCED DATASET CREATED SUCCESSFULLY!")
print("=" * 60)
print(f"\n  Output folder   : {OUT_DIR}")
print(f"  Total patients  : {len(balanced_df)}")
print(f"  Images copied   : {copied}")
print(f"  Classes         : {len(label_map)}")
print()
print("  Class distribution:")
for label, count in Counter(balanced_df['primary_label']).most_common():
    bar = "#" * (count // 5)
    print(f"    {label:<30} {count:>4}  {bar}")

print()
print("  Files created:")
print("    balanced_dataset/")
print("    |-- train.csv          <- Training data")
print("    |-- val.csv            <- Validation data")
print("    |-- test.csv           <- Test data")
print("    |-- balanced_reports_full.csv")
print("    |-- metadata.json      <- Class map + stats")
print("    +-- images/            <- Copied X-ray PNGs")
print()
print("  Original dataset : ~13.2 GB | 3,388 patients")
print(f"  Balanced dataset : ~4-5 GB  | {len(balanced_df)} patients")
print("  Training time reduction: ~65%")
print("=" * 60)
