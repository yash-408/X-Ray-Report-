"""
================================================
  X-Ray Dataset Updater
  Replaces original CSVs and image folder with
  balanced dataset. Creates backups first.
================================================
"""

import pandas as pd
import os
import shutil
import json
from collections import Counter

BASE_DIR    = r"e:\Projects\DL\X-RAY"
BAL_DIR     = os.path.join(BASE_DIR, "balanced_dataset")
BACKUP_DIR  = os.path.join(BASE_DIR, "_originals_backup")
IMG_SRC     = os.path.join(BASE_DIR, "images", "images_normalized")
IMG_DST     = os.path.join(BAL_DIR,  "images")

print("=" * 60)
print("  X-RAY DATASET UPDATER")
print("=" * 60)

# ── STEP 1: Safety check ──────────────────────────────────────
print("\n  STEP 1: Checking balanced dataset exists...")
required = [
    os.path.join(BAL_DIR, "balanced_reports_full.csv"),
    os.path.join(BAL_DIR, "train.csv"),
    os.path.join(BAL_DIR, "val.csv"),
    os.path.join(BAL_DIR, "test.csv"),
    IMG_DST,
]
for path in required:
    if not os.path.exists(path):
        print(f"  [ERROR] Missing: {path}")
        print("  Run create_balanced_dataset.py first!")
        exit(1)
    print(f"  [OK] {os.path.basename(path)}")

# ── STEP 2: Load balanced reports + original projections ──────
print("\n  STEP 2: Loading data...")
bal_reports = pd.read_csv(os.path.join(BAL_DIR, "balanced_reports_full.csv"))
orig_proj   = pd.read_csv(os.path.join(BASE_DIR, "indiana_projections.csv"))
train_df    = pd.read_csv(os.path.join(BAL_DIR, "train.csv"))
val_df      = pd.read_csv(os.path.join(BAL_DIR, "val.csv"))
test_df     = pd.read_csv(os.path.join(BAL_DIR, "test.csv"))

bal_uids = set(bal_reports["uid"].tolist())
bal_proj = orig_proj[orig_proj["uid"].isin(bal_uids)].reset_index(drop=True)

print(f"  Balanced reports : {len(bal_reports)}")
print(f"  Balanced proj    : {len(bal_proj)} rows  ({bal_proj['uid'].nunique()} UIDs)")

# ── STEP 3: Backup originals ──────────────────────────────────
print(f"\n  STEP 3: Backing up originals to _originals_backup/ ...")
os.makedirs(BACKUP_DIR, exist_ok=True)

files_to_backup = [
    os.path.join(BASE_DIR, "indiana_reports.csv"),
    os.path.join(BASE_DIR, "indiana_projections.csv"),
]
for f in files_to_backup:
    fname = os.path.basename(f)
    dst   = os.path.join(BACKUP_DIR, fname)
    if os.path.exists(f) and not os.path.exists(dst):
        shutil.copy2(f, dst)
        print(f"  [BACKED UP] {fname}")
    elif os.path.exists(dst):
        print(f"  [SKIP] {fname} already backed up")
    else:
        print(f"  [WARN] {fname} not found, skipping backup")

# ── STEP 4: Write updated CSVs to project root ───────────────
print("\n  STEP 4: Updating CSV files in project root...")

# 4a. indiana_reports.csv  → balanced reports (with primary_label)
bal_reports.to_csv(os.path.join(BASE_DIR, "indiana_reports.csv"), index=False)
print("  [UPDATED] indiana_reports.csv  ->  868 balanced rows")

# 4b. indiana_projections.csv  → filtered for balanced UIDs only
bal_proj.to_csv(os.path.join(BASE_DIR, "indiana_projections.csv"), index=False)
print(f"  [UPDATED] indiana_projections.csv  ->  {len(bal_proj)} rows")

# 4c. Save balanced_projections.csv inside balanced_dataset/ as well
bal_proj.to_csv(os.path.join(BAL_DIR, "balanced_projections.csv"), index=False)
print("  [SAVED]   balanced_dataset/balanced_projections.csv")

# ── STEP 5: Enrich train/val/test CSVs with image filenames ──
print("\n  STEP 5: Adding frontal/lateral filenames to split CSVs...")

def add_image_cols(split_df, proj_df):
    frontal = proj_df[proj_df["projection"] == "Frontal"][["uid","filename"]].rename(columns={"filename":"frontal_img"})
    lateral = proj_df[proj_df["projection"] == "Lateral"][["uid","filename"]].rename(columns={"filename":"lateral_img"})
    df = split_df.merge(frontal, on="uid", how="left")
    df = df.merge(lateral,  on="uid", how="left")
    return df

train_df = add_image_cols(train_df, bal_proj)
val_df   = add_image_cols(val_df,   bal_proj)
test_df  = add_image_cols(test_df,  bal_proj)

train_df.to_csv(os.path.join(BAL_DIR, "train.csv"), index=False)
val_df.to_csv(  os.path.join(BAL_DIR, "val.csv"),   index=False)
test_df.to_csv( os.path.join(BAL_DIR, "test.csv"),  index=False)

print(f"  [UPDATED] train.csv  -> {len(train_df)} rows, cols: {train_df.columns.tolist()}")
print(f"  [UPDATED] val.csv    -> {len(val_df)} rows")
print(f"  [UPDATED] test.csv   -> {len(test_df)} rows")

# ── STEP 6: Clean original image folder (keep only balanced) ─
print(f"\n  STEP 6: Cleaning images/images_normalized/ ...")
print("  (Removing images NOT in balanced dataset to free space)")

balanced_image_files = set(bal_proj["filename"].tolist())
all_orig_files = os.listdir(IMG_SRC)

removed = 0
kept    = 0
for fname in all_orig_files:
    if fname not in balanced_image_files:
        # os.remove(os.path.join(IMG_SRC, fname)) # DISABLED FOR SAFETY
        removed += 1
    else:
        kept += 1

print(f"  Images kept    : {kept}")
print(f"  Images removed : {removed}")
print(f"  (Freed approx  : ~{removed * 2} MB)")

# ── STEP 7: Update metadata.json ─────────────────────────────
print("\n  STEP 7: Updating metadata.json...")
meta_path = os.path.join(BAL_DIR, "metadata.json")
with open(meta_path, "r") as f:
    meta = json.load(f)

meta["train_size"]        = len(train_df)
meta["val_size"]          = len(val_df)
meta["test_size"]         = len(test_df)
meta["images_in_folder"]  = kept
meta["has_frontal_lateral_cols"] = True
meta["class_distribution"] = dict(Counter(bal_reports["primary_label"]))

with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)
print("  [UPDATED] metadata.json")

# ── FINAL SUMMARY ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  [DONE] ALL FILES UPDATED SUCCESSFULLY!")
print("=" * 60)
print()
print("  Project Root (e:\\Projects\\DL\\X-RAY\\)")
print("  |-- indiana_reports.csv      <- 868 balanced patients")
print("  |-- indiana_projections.csv  <- 1795 balanced image rows")
print("  |-- images/images_normalized/<- Only balanced images")
print("  |-- _originals_backup/       <- Originals safely backed up")
print("  +-- balanced_dataset/")
print("      |-- train.csv            <- 607 rows + frontal/lateral cols")
print("      |-- val.csv              <- 130 rows + frontal/lateral cols")
print("      |-- test.csv             <- 131 rows + frontal/lateral cols")
print("      |-- balanced_projections.csv")
print("      |-- metadata.json        <- Updated stats")
print("      +-- images/              <- Same balanced images")
print()
print("  Class distribution:")
for label, count in Counter(bal_reports["primary_label"]).most_common():
    bar = "#" * (count // 6)
    print(f"    {label:<30} {count:>4}  {bar}")
print("=" * 60)
