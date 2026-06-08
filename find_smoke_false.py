import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ================= CONFIG =================
MODEL_PATH = "runs/detect/runs/detect/yolo11_preproc/weights/best.pt"
TEST_IMG_DIR = "dataset_preproc/test/images"
TEST_LABEL_DIR = "dataset_preproc/test/labels"
OUTPUT_DIR = "false_positive_smoke_examples"

CONF_THRESHOLD = 0.3  # Only consider confident smoke predictions
MAX_IMAGES_TO_SAVE = 2
TARGET_CLASS = 0  # smoke
# =========================================

# Setup
Path(OUTPUT_DIR).mkdir(exist_ok=True)
model = YOLO(MODEL_PATH)

# Get all test images
image_paths = list(Path(TEST_IMG_DIR).glob("*.jpg")) + list(Path(TEST_IMG_DIR).glob("*.png"))
print(f"🔍 Scanning {len(image_paths)} test images...")

false_positives = []

for img_path in image_paths:
    # Check corresponding label file
    label_path = Path(TEST_LABEL_DIR) / img_path.with_suffix('.txt').name
    
    # Only consider images with NO ground truth objects (empty or missing label)
    if label_path.exists():
        if label_path.stat().st_size > 0:
            continue  # Has real objects → skip
    # If label doesn't exist, treat as background-only (common in some datasets)

    # Run inference
    img = cv2.imread(str(img_path))
    if img is None:
        continue
        
    results = model(img, verbose=False)[0]
    
    # Check for false positive smoke (class 0)
    smoke_detections = []
    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            if cls_id == TARGET_CLASS and conf >= CONF_THRESHOLD:
                smoke_detections.append((box.xyxy[0].cpu().numpy(), conf))
    
    if smoke_detections:
        # Save image info + highest confidence smoke detection
        max_conf = max(d[1] for d in smoke_detections)
        false_positives.append({
            'img_path': img_path,
            'smoke_detections': smoke_detections,
            'max_conf': max_conf
        })

# Sort by confidence (worst false positives first)
false_positives.sort(key=lambda x: x['max_conf'], reverse=True)

print(f"✅ Found {len(false_positives)} false positive smoke detections on background-only images.")

# Save top N
saved = 0
for fp in false_positives:
    if saved >= MAX_IMAGES_TO_SAVE:
        break
        
    img = cv2.imread(str(fp['img_path']))
    if img is None:
        continue
        
    # Draw all smoke detections
    for (xyxy, conf) in fp['smoke_detections']:
        x1, y1, x2, y2 = map(int, xyxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 165, 0), 2)  # Orange box
        cv2.putText(img, f"SMOKE FP {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
    
    out_path = Path(OUTPUT_DIR) / f"fp_smoke_{fp['img_path'].stem}.jpg"
    cv2.imwrite(str(out_path), img)
    print(f"🖼️ Saved: {out_path} (max conf: {fp['max_conf']:.3f})")
    saved += 1

if saved == 0:
    print("❌ No false positive smoke detections found above threshold.")
else:
    print(f"\n✅ Top {saved} false positive examples saved to: {OUTPUT_DIR}")