import os
import shutil
import random

SRC_DIR = 'CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone'
OUT_BASE = 'data'
TRAIN_RATIO = 0.8

os.makedirs(OUT_BASE, exist_ok=True)
for split in ['train', 'val']:
    for cls in ['disease', 'normal']:
        os.makedirs(os.path.join(OUT_BASE, split, cls), exist_ok=True)

# Map source subfolders: treat 'Normal' as normal, others as disease
for entry in os.listdir(SRC_DIR):
    src_path = os.path.join(SRC_DIR, entry)
    if not os.path.isdir(src_path):
        continue
    # Determine target class
    if entry.lower().startswith('normal'):
        target_cls = 'normal'
    else:
        target_cls = 'disease'

    # List image files
    imgs = [f for f in os.listdir(src_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(imgs)

    split_idx = int(len(imgs) * TRAIN_RATIO)
    train_imgs = imgs[:split_idx]
    val_imgs = imgs[split_idx:]

    for fname in train_imgs:
        src = os.path.join(src_path, fname)
        dst = os.path.join(OUT_BASE, 'train', target_cls, f"{entry}-{fname}")
        shutil.copyfile(src, dst)

    for fname in val_imgs:
        src = os.path.join(src_path, fname)
        dst = os.path.join(OUT_BASE, 'val', target_cls, f"{entry}-{fname}")
        shutil.copyfile(src, dst)

print('Prepared dataset at', OUT_BASE)
