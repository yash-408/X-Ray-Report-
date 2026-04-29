import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import XRayDataset
from model import build_classifier
import time
import pandas as pd
import numpy as np
from collections import Counter

# --- Configuration ---
BATCH_SIZE = 8
EPOCHS     = 30        # Increased from 15 → 30 for deeper convergence
LR         = 1e-4      # Reduced from 3e-4 → 1e-4 for stable DenseNet-161 training
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR   = r"e:\Projects\DL\X-RAY"
BAL_DIR    = os.path.join(BASE_DIR, "balanced_dataset")
IMG_DIR    = os.path.join(BAL_DIR, "images")
CKPT_DIR   = os.path.join(BASE_DIR, "outputs", "checkpoints")

os.makedirs(CKPT_DIR, exist_ok=True)

def train_one_epoch(model, dataloader, optimizer, loss_fn, scaler, scheduler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for idx, (imgs, labels) in enumerate(dataloader):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        
        # Mixed Precision
        with torch.autocast(device_type=DEVICE, dtype=torch.float16):
            preds = model(imgs)
            loss = loss_fn(preds, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * imgs.size(0)
        _, predicted = torch.max(preds.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    scheduler.step()
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, loss_fn):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            
            with torch.autocast(device_type=DEVICE, dtype=torch.float16):
                preds = model(imgs)
                loss = loss_fn(preds, labels)

            running_loss += loss.item() * imgs.size(0)
            _, predicted = torch.max(preds.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def main():
    print("=" * 60)
    print("  PHASE 3 (v2) — RETRAINING: DenseNet-161 + Class Weights + Label Smoothing")
    print("=" * 60)

    print(f"[INFO] Using device: {DEVICE}")
    print(f"[INFO] Preparing Datasets...")

    train_ds = XRayDataset(os.path.join(BAL_DIR, "train.csv"), IMG_DIR, split='train')
    val_ds   = XRayDataset(os.path.join(BAL_DIR, "val.csv"),   IMG_DIR, split='val')

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    print(f"[INFO] Train Size: {len(train_ds)}, Val Size: {len(val_ds)}")

    # ── Compute Class Weights from training distribution ─────────────────────
    # Gives higher loss penalty to under-represented classes (Nodule, Scoliosis, etc.)
    all_labels = [train_ds.df.iloc[i]['primary_label'] for i in range(len(train_ds))]
    from dataset import LABEL_MAP
    label_counts  = Counter(all_labels)
    num_classes   = len(LABEL_MAP)
    class_weights = torch.zeros(num_classes)
    for label, idx in LABEL_MAP.items():
        count = label_counts.get(label, 1)
        class_weights[idx] = 1.0 / count          # Inverse frequency
    class_weights = class_weights / class_weights.sum() * num_classes  # Normalize
    class_weights = class_weights.to(DEVICE)
    print("[INFO] Class weights computed:")
    for label, idx in LABEL_MAP.items():
        print(f"   {label:<28}: {class_weights[idx].item():.4f}")

    print(f"[INFO] Building DenseNet-161 model...")
    model = build_classifier(num_classes=num_classes, pretrained=True).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    # Label smoothing=0.1 — prevents overconfidence, improves calibration
    loss_fn   = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    scaler    = torch.amp.GradScaler('cuda')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    best_val_acc = 0.0
    history = []

    print(f"[INFO] Starting training for {EPOCHS} epochs (DenseNet-161 + Weighted Loss + Label Smoothing)...\n")
    for epoch in range(EPOCHS):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, scaler, scheduler)
        val_loss, val_acc     = evaluate(model, val_loader, loss_fn)

        elapsed_time = time.time() - start_time

        print(f"Epoch {epoch+1}/{EPOCHS} | Time: {elapsed_time:.0f}s")
        print(f"   Train Loss: {train_loss:.4f}  |  Train Acc: {train_acc*100:.2f}%")
        print(f"   Val   Loss: {val_loss:.4f}  |  Val   Acc: {val_acc*100:.2f}%")

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss':   val_loss,   'val_acc':   val_acc
        })

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_pth = os.path.join(CKPT_DIR, "densenet161_best.pth")
            torch.save(model.state_dict(), best_pth)
            print(f"   [*] NEW BEST — saved densenet161_best.pth  (Val Acc: {best_val_acc*100:.2f}%)")
        print("-" * 60)

    last_pth = os.path.join(CKPT_DIR, "densenet161_last.pth")
    torch.save(model.state_dict(), last_pth)
    print(f"[INFO] Training Complete! Last checkpoint saved: densenet161_last.pth")

    # Save training logs
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(CKPT_DIR, "training_log_v2.csv"), index=False)
    print("[INFO] Training log saved to outputs/checkpoints/training_log_v2.csv")
    print(f"[INFO] ★ Best Validation Accuracy: {best_val_acc*100:.2f}%")

if __name__ == "__main__":
    main()
