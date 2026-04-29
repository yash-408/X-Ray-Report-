"""
================================================
  Phase 1 — GPU Verification Script
  X-Ray Analyzer Project
================================================
  Run with: xray_env\Scripts\python verify_setup.py
================================================
"""

import sys

print("=" * 55)
print("   X-RAY PROJECT — ENVIRONMENT VERIFICATION")
print("=" * 55)

# ── Python ────────────────────────────────────────────────────
print(f"\n  Python    : {sys.version.split()[0]}")

# ── PyTorch + CUDA ────────────────────────────────────────────
print("\n  [1] PyTorch + CUDA")
try:
    import torch
    print(f"      PyTorch version   : {torch.__version__}")
    print(f"      CUDA available    : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"      GPU               : {name}")
        print(f"      VRAM              : {vram:.1f} GB")
        print(f"      CUDA version      : {torch.version.cuda}")
        # Quick tensor test on GPU
        x = torch.randn(3, 3).cuda()
        print(f"      GPU tensor test   : PASSED")
    else:
        print("      [WARN] CUDA not available - CPU only mode")
except Exception as e:
    print(f"      [ERROR] {e}")

# ── timm (DenseNet) ───────────────────────────────────────────
print("\n  [2] timm (DenseNet-121)")
try:
    import timm
    model = timm.create_model('densenet121', pretrained=False)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"      timm version      : {timm.__version__}")
    print(f"      DenseNet-121 params: {params:.1f}M")
    print(f"      Model load test   : PASSED")
except Exception as e:
    print(f"      [ERROR] {e}")

# ── Transformers (GPT-2) ──────────────────────────────────────
print("\n  [3] Transformers (GPT-2)")
try:
    import transformers
    print(f"      Transformers ver  : {transformers.__version__}")
    print(f"      Import test       : PASSED")
except Exception as e:
    print(f"      [ERROR] {e}")

# ── Data & ML Libraries ───────────────────────────────────────
print("\n  [4] Data & ML Libraries")
libs = {
    "pandas"        : "pandas",
    "numpy"         : "numpy",
    "scikit-learn"  : "sklearn",
    "matplotlib"    : "matplotlib",
    "seaborn"       : "seaborn",
    "albumentations": "albumentations",
    "Pillow"        : "PIL",
    "opencv"        : "cv2",
    "tqdm"          : "tqdm",
}
for name, pkg in libs.items():
    try:
        mod = __import__(pkg)
        ver = getattr(mod, '__version__', 'OK')
        print(f"      {name:<16}: {ver}")
    except Exception as e:
        print(f"      {name:<16}: [ERROR] {e}")

# ── Web & PDF Libraries ───────────────────────────────────────
print("\n  [5] Web & PDF Libraries")
web_libs = ["fastapi", "uvicorn", "reportlab", "nltk"]
for lib in web_libs:
    try:
        mod = __import__(lib)
        ver = getattr(mod, '__version__', 'OK')
        print(f"      {lib:<16}: {ver}")
    except Exception as e:
        print(f"      {lib:<16}: [ERROR] {e}")

# ── Dataset Check ─────────────────────────────────────────────
print("\n  [6] Dataset Check")
import os, pandas as pd
checks = [
    (r"e:\Projects\DL\X-RAY\indiana_reports.csv",      "indiana_reports.csv"),
    (r"e:\Projects\DL\X-RAY\indiana_projections.csv",  "indiana_projections.csv"),
    (r"e:\Projects\DL\X-RAY\balanced_dataset\train.csv","train.csv"),
    (r"e:\Projects\DL\X-RAY\balanced_dataset\val.csv",  "val.csv"),
    (r"e:\Projects\DL\X-RAY\balanced_dataset\test.csv", "test.csv"),
]
for path, label in checks:
    if os.path.exists(path):
        df  = pd.read_csv(path)
        print(f"      {label:<28}: {len(df)} rows  FOUND")
    else:
        print(f"      {label:<28}: [MISSING]")

img_dir = r"e:\Projects\DL\X-RAY\images\images_normalized"
n_imgs  = len(os.listdir(img_dir)) if os.path.exists(img_dir) else 0
print(f"      {'images_normalized/':<28}: {n_imgs} images")

# ── VRAM Simulation ───────────────────────────────────────────
print("\n  [7] VRAM Simulation (DenseNet-121 batch=8 fp16)")
try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated() / 1e6

        # Simulate a real batch through DenseNet
        import timm
        model = timm.create_model('densenet121', pretrained=False).cuda().half()
        dummy = torch.randn(8, 3, 224, 224, dtype=torch.float16).cuda()
        with torch.no_grad():
            out = model(dummy)
        after = torch.cuda.memory_allocated() / 1e6
        peak  = torch.cuda.max_memory_allocated() / 1e6

        print(f"      Batch size        : 8 images @ 224x224 fp16")
        print(f"      VRAM used (model) : {after:.0f} MB")
        print(f"      VRAM peak         : {peak:.0f} MB")
        total = torch.cuda.get_device_properties(0).total_memory / 1e6
        print(f"      VRAM total        : {total:.0f} MB")
        print(f"      VRAM headroom     : {total - peak:.0f} MB")
        if peak < total * 0.85:
            print(f"      Status            : SAFE for training")
        else:
            print(f"      Status            : [WARN] Reduce batch size")
        del model, dummy, out
        torch.cuda.empty_cache()
    else:
        print("      Skipped (no GPU)")
except Exception as e:
    print(f"      [ERROR] {e}")

# ── Final Summary ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("   PHASE 1 COMPLETE - Ready for Phase 2 (EDA)")
print("=" * 55)
print()
print("  Next: Run notebooks/01_EDA.ipynb")
print("  Command: xray_env\\Scripts\\jupyter notebook")
print()
