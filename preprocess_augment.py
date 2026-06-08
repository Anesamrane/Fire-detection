# preprocess_augment.py
import albumentations as A
import cv2
from pathlib import Path
import random, shutil, math
import os
from tqdm import tqdm

# CONFIG
SRC_IMG_DIR = Path("dataset/train/images")
SRC_LBL_DIR = Path("dataset/train/labels")
OUT_BASE = Path("dataset_preproc/train")
OUT_IMG_DIR = OUT_BASE/"images"
OUT_LBL_DIR = OUT_BASE/"labels"

# how many augmented copies per original image
n_augs = 2   # set to 0 to only copy originals, increase to 3-4 for larger augmentation

# create output dirs (clean)
if OUT_BASE.exists():
    # comment next line if you don't want to wipe previous preproc
    shutil.rmtree(OUT_BASE)
OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_LBL_DIR.mkdir(parents=True, exist_ok=True)

# Compose augmentations
transform = A.Compose([
    A.Rotate(limit=20, p=0.5),            # rotate ±20°
    A.RandomRotate90(p=0.15),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.MotionBlur(blur_limit=7, p=0.2),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.4),
    A.RandomBrightnessContrast(p=0.5),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=0.5),
    A.OneOf([A.GaussianBlur(blur_limit=3), A.MedianBlur(blur_limit=3)], p=0.2),
], bbox_params=A.BboxParams(format='yolo', min_area=0.0005, min_visibility=0.3, label_fields=['class_labels']))

def read_yolo_labels(lbl_path):
    if not lbl_path.exists(): return []
    lines = lbl_path.read_text().strip().splitlines()
    out=[]
    for L in lines:
        if not L.strip(): continue
        parts = L.split()
        c = int(parts[0])
        x,y,w,h = map(float, parts[1:])
        out.append((c, x, y, w, h))
    return out

def save_yolo_label(lbl_path, bboxes, classes):
    with open(lbl_path, "w") as f:
        for c, (x,y,w,h) in zip(classes, bboxes):
            f.write(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

# Copy originals first
print("Copying original train images ->", OUT_IMG_DIR)
for imgf in tqdm(sorted(SRC_IMG_DIR.glob("*.*"))):
    target_img = OUT_IMG_DIR/imgf.name
    shutil.copy(imgf, target_img)
    lblf = SRC_LBL_DIR/(imgf.stem + ".txt")
    target_lbl = OUT_LBL_DIR/(imgf.stem + ".txt")
    if lblf.exists():
        shutil.copy(lblf, target_lbl)
    else:
        target_lbl.write_text("")  # empty label

# Apply augmentations
img_files = sorted(SRC_IMG_DIR.glob("*.*"))
print("Applying augmentations (n_augs per image) ...")
count = 0
for imgf in tqdm(img_files):
    img = cv2.imread(str(imgf))
    if img is None: continue
    H, W = img.shape[:2]
    lblf = SRC_LBL_DIR/(imgf.stem + ".txt")
    labels = read_yolo_labels(lblf)
    bboxes = []
    classes = []
    for (c, x, y, w, h) in labels:
        bboxes.append([x, y, w, h])
        classes.append(int(c))

    # produce n_augs augmented versions
    for k in range(n_augs):
        try:
            res = transform(image=img, bboxes=bboxes, class_labels=classes)
        except Exception:
            # sometimes augmentation fails (no boxes or invalid), skip
            continue
        aug_img = res['image']
        aug_bboxes = res.get('bboxes', [])
        aug_classes = res.get('class_labels', [])

        # If no bbox survived but original had boxes, skip to avoid creating useless augmented samples
        if len(aug_bboxes) == 0 and len(bboxes) > 0:
            continue

        out_name = f"{imgf.stem}_aug{k}.jpg"
        cv2.imwrite(str(OUT_IMG_DIR/out_name), aug_img)

        out_lbl = OUT_LBL_DIR/out_name.replace(".jpg", ".txt")
        if len(aug_bboxes) == 0:
            out_lbl.write_text("")
        else:
            save_yolo_label(out_lbl, aug_bboxes, aug_classes)
        count += 1

print(f"Augmentation complete: created {count} augmented images.")
print("Preprocessed train folder:", OUT_BASE)
