import cv2
import torch
import numpy as np
import pandas as pd
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm

# ================= CONFIG =================
MODEL_PATH = "runs/detect/runs/detect/yolo11_preproc/weights/best.pt"
IMG_PATH   = "dataset_preproc/test/images/WEB10736.jpg"  # Or your ts.png
OUT_DIR    = "xai_results"

# CRITICAL FIX: Target BOTH smoke (0) and fire (1)
TARGET_CLASSES = [0, 1]  # smoke and fire
IMG_SIZE = 640

PATCH_SIZE = 32         # Smaller patches for fine smoke details
STRIDE = 8              # Overlapping patches
MASK_MODE = "blur"      
BLUR_KERNEL = (31, 31)  
# =========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
Path(OUT_DIR).mkdir(exist_ok=True, parents=True)

print(f"🚀 Starting XAI analysis for CLASSES {TARGET_CLASSES} | Device: {device}")

# ---------- Load model ----------
yolo = YOLO(MODEL_PATH).to(device)

# ---------- Load image ----------
img = cv2.imread(IMG_PATH)
if img is None:
    raise FileNotFoundError(f"Image not found at {IMG_PATH}")

H, W = img.shape[:2]
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ---------- Baseline inference ----------
print("🔍 Running baseline inference...")
baseline = yolo.predict(
    source=img_rgb,
    imgsz=IMG_SIZE,
    conf=0.001,
    device=device,
    verbose=False
)[0]

if baseline.boxes is None or len(baseline.boxes) == 0:
    raise RuntimeError("No detections in baseline image")

# FIXED: Get max confidence across TARGET_CLASSES
cls_values = baseline.boxes.cls.cpu().numpy()
conf_values = baseline.boxes.conf.cpu().numpy()

# Create mask for target classes (smoke OR fire)
target_mask = np.isin(cls_values, TARGET_CLASSES)
if not np.any(target_mask):
    raise RuntimeError(f"None of target classes {TARGET_CLASSES} detected in baseline")

# Baseline confidence = highest confidence among smoke/fire
baseline_conf = conf_values[target_mask].max()
print(f"✅ Baseline confidence (classes {TARGET_CLASSES}): {baseline_conf:.4f}")

# ---------- Heatmap generation ----------
heatmap = np.zeros((H, W), dtype=np.float32)
counts = np.zeros((H, W), dtype=np.int32)

num_patches_y = (H - PATCH_SIZE) // STRIDE + 1
num_patches_x = (W - PATCH_SIZE) // STRIDE + 1
total_patches = num_patches_y * num_patches_x

print(f"🧩 Generating heatmap with {total_patches} patches for CLASSES {TARGET_CLASSES}...")
pbar = tqdm(total=total_patches, desc="Processing patches")

for y in range(0, H - PATCH_SIZE + 1, STRIDE):
    for x in range(0, W - PATCH_SIZE + 1, STRIDE):
        occluded = img_rgb.copy()
        patch_region = occluded[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
        
        if MASK_MODE == "blur":
            patch_region = cv2.GaussianBlur(patch_region, BLUR_KERNEL, 0)
        else:
            patch_region[:] = 0
        
        occluded[y:y+PATCH_SIZE, x:x+PATCH_SIZE] = patch_region
        
        # Run inference
        result = yolo.predict(
            source=occluded,
            imgsz=IMG_SIZE,
            conf=0.001,
            device=device,
            verbose=False
        )[0]
        
        # FIXED: Get max confidence for TARGET_CLASSES
        if result.boxes is None or len(result.boxes) == 0:
            new_conf = 0.0
        else:
            cls_vals = result.boxes.cls.cpu().numpy()
            conf_vals = result.boxes.conf.cpu().numpy()
            target_mask = np.isin(cls_vals, TARGET_CLASSES)
            new_conf = conf_vals[target_mask].max() if np.any(target_mask) else 0.0
        
        # Importance = confidence drop (never negative)
        delta = max(0, baseline_conf - new_conf)
        
        heatmap[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += delta
        counts[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1
        pbar.update(1)
pbar.close()

# ---------- Normalize and smooth ----------
counts[counts == 0] = 1
heatmap /= counts
heatmap = np.maximum(heatmap, 0)

# Enhanced smoothing for smoke/fire patterns
heatmap = cv2.GaussianBlur(heatmap, (15, 15), sigmaX=5)
heatmap = cv2.normalize(heatmap, None, 0, 1, cv2.NORM_MINMAX)

# ---------- Save raw heatmap ----------
raw_path = Path(OUT_DIR) / f"raw_heatmap_{Path(IMG_PATH).stem}.png"
cv2.imwrite(str(raw_path), (heatmap * 255).astype(np.uint8))

# ---------- Create overlay ----------
heat_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img, 0.5, heat_color, 0.5, 0)

# Highlight top 20% important regions with border
threshold = np.percentile(heatmap, 80)
highlight_mask = (heatmap >= threshold).astype(np.uint8) * 255
contours, _ = cv2.findContours(highlight_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)  # Yellow border

overlay_path = Path(OUT_DIR) / f"overlay_{Path(IMG_PATH).stem}.jpg"
cv2.imwrite(str(overlay_path), overlay)

# ---------- Save metadata ----------
df = pd.DataFrame([{
    "image": Path(IMG_PATH).name,
    "target_classes": str(TARGET_CLASSES),
    "baseline_conf": baseline_conf,
    "mean_importance": heatmap.mean(),
    "max_importance": heatmap.max(),
    "patch_size": PATCH_SIZE,
    "stride": STRIDE,
    "mask_mode": MASK_MODE
}])

csv_path = Path(OUT_DIR) / "heatmap_metadata.csv"
df.to_csv(csv_path, index=False)

print(f"\n✅ SUCCESS! Heatmap generated for CLASSES {TARGET_CLASSES}:")
print(f"   • Raw heatmap: {raw_path}")
print(f"   • Visualization: {overlay_path}")
print(f"   • Baseline confidence: {baseline_conf:.4f}")