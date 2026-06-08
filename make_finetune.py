import os
import cv2
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm
import argparse
from concurrent.futures import ThreadPoolExecutor
import threading

# Global cache for background images (thread-safe)
_bg_cache = {}
_bg_lock = threading.Lock()

def load_background_cached(bg_path):
    """Thread-safe cached background loader"""
    with _bg_lock:
        if bg_path not in _bg_cache:
            img = cv2.imread(bg_path)
            if img is not None:
                _bg_cache[bg_path] = img.copy()
        return _bg_cache.get(bg_path, None)

def parse_yolo_label(label_path, img_width, img_height):
    boxes = []
    if not label_path.exists():
        return boxes
    
    try:
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                class_id = int(float(parts[0]))
                if class_id != 1:  # Only fire
                    continue
                    
                cx = float(parts[1]) * img_width
                cy = float(parts[2]) * img_height
                w = float(parts[3]) * img_width
                h = float(parts[4]) * img_height
                area = w * h
                
                boxes.append({
                    'class': class_id,
                    'cx': cx,
                    'cy': cy,
                    'w': w,
                    'h': h,
                    'area': area,
                    'img_path': str(label_path).replace('labels', 'images').replace('.txt', '.jpg')
                })
    except:
        pass
    return boxes

def extract_fire_region_fast(img, box):
    x1 = max(0, int(box['cx'] - box['w']/2))
    y1 = max(0, int(box['cy'] - box['h']/2))
    x2 = min(img.shape[1], int(box['cx'] + box['w']/2))
    y2 = min(img.shape[0], int(box['cy'] + box['h']/2))
    
    if x2 <= x1 or y2 <= y1:
        return None, None
        
    fire_region = img[y1:y2, x1:x2]
    return fire_region, (x1, y1)

def blend_fire_onto_bg(fire_region, bg, pos_x, pos_y):
    """Vectorized blending using OpenCV (no Python loops)"""
    h, w = fire_region.shape[:2]
    bg_roi = bg[pos_y:pos_y+h, pos_x:pos_x+w]
    
    if bg_roi.shape[:2] != (h, w):
        return None
        
    # Create elliptical mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w//2, h//2), (int(w*0.45), int(h*0.45)), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    mask = mask.astype(np.float32) / 255.0
    mask = np.stack([mask]*3, axis=-1)
    
    # Blend
    blended = (mask * fire_region + (1 - mask) * bg_roi).astype(np.uint8)
    bg[pos_y:pos_y+h, pos_x:pos_x+w] = blended
    return bg

def process_single_sample(args):
    fire_box, bg_paths, output_dir, idx = args
    try:
        # Load fire source image ONCE
        fire_img = cv2.imread(fire_box['img_path'])
        if fire_img is None:
            return False
            
        fire_region, coords = extract_fire_region_fast(fire_img, fire_box)
        if fire_region is None:
            return False
            
        # Try up to 5 backgrounds
        for _ in range(5):
            bg_path = random.choice(bg_paths)
            bg = load_background_cached(bg_path)
            if bg is None:
                continue
                
            # Ensure bg is large enough
            if bg.shape[0] < fire_region.shape[0] + 100 or bg.shape[1] < fire_region.shape[1] + 100:
                scale = max((fire_region.shape[0] + 100) / bg.shape[0], 
                           (fire_region.shape[1] + 100) / bg.shape[1])
                new_h = int(bg.shape[0] * scale * 1.2)
                new_w = int(bg.shape[1] * scale * 1.2)
                bg = cv2.resize(bg, (new_w, new_h))
            
            max_x = bg.shape[1] - fire_region.shape[1] - 50
            max_y = bg.shape[0] - fire_region.shape[0] - 50
            if max_x < 50 or max_y < 50:
                continue
                
            pos_x = random.randint(50, max_x)
            pos_y = random.randint(50, max_y)
            
            result_bg = blend_fire_onto_bg(fire_region, bg.copy(), pos_x, pos_y)
            if result_bg is None:
                continue
                
            # Save
            out_img = output_dir / "images" / f"synth_{idx:04d}.jpg"
            out_lbl = output_dir / "labels" / f"synth_{idx:04d}.txt"
            
            cv2.imwrite(str(out_img), result_bg, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            
            new_cx = (pos_x + fire_region.shape[1]/2) / result_bg.shape[1]
            new_cy = (pos_y + fire_region.shape[0]/2) / result_bg.shape[0]
            new_w = fire_region.shape[1] / result_bg.shape[1]
            new_h = fire_region.shape[0] / result_bg.shape[0]
            
            with open(out_lbl, 'w') as f:
                f.write(f"1 {new_cx:.6f} {new_cy:.6f} {new_w:.6f} {new_h:.6f}\n")
                
            return True
    except:
        pass
    return False

def generate_synthetic_dataset(
    data_dir="dataset/train",
    output_dir="small_fire_dataset",
    num_samples=1000,
    min_fire_area=50,
    max_fire_area=500,
    num_workers=8  # Adjust based on your CPU cores
):
    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)
    
    # Get background images (empty labels)
    img_dir = Path(data_dir) / "images"
    label_dir = Path(data_dir) / "labels"
    bg_images = []
    for img_path in img_dir.glob("*"):
        label_path = label_dir / img_path.with_suffix('.txt').name
        if label_path.exists() and label_path.stat().st_size == 0:
            bg_images.append(str(img_path))
    
    print(f"✅ Found {len(bg_images)} background images")
    
    # Collect fire instances
    all_fire_boxes = []
    for label_path in tqdm(label_dir.glob("*.txt"), desc="Scanning labels"):
        if label_path.stat().st_size == 0:
            continue
        img_path = str(label_path).replace('labels', 'images').replace('.txt', '.jpg')
        if not Path(img_path).exists():
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        boxes = parse_yolo_label(label_path, img_w, img_h)
        all_fire_boxes.extend(boxes)
    
    # Filter and sort
    filtered_fires = [b for b in all_fire_boxes if min_fire_area <= b['area'] <= max_fire_area]
    filtered_fires.sort(key=lambda x: x['area'])
    
    if len(filtered_fires) < num_samples:
        selected_fires = filtered_fires
        print(f"⚠️ Only {len(selected_fires)} fires available")
    else:
        selected_fires = filtered_fires[:num_samples]
    
    print(f"🚀 Generating {len(selected_fires)} images with {num_workers} workers...")
    
    # Pre-load a subset of backgrounds into cache
    sample_bgs = random.sample(bg_images, min(200, len(bg_images)))
    for bg in sample_bgs:
        load_background_cached(bg)
    
    # Parallel processing
    tasks = [(selected_fires[i], bg_images, output_dir, i) for i in range(len(selected_fires))]
    
    success_count = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(process_single_sample, tasks), total=len(tasks)))
        success_count = sum(results)
    
    print(f"\n✅ Generated {success_count} synthetic images!")
    
    # Create dataset.yaml
    with open(output_dir / "dataset.yaml", 'w') as f:
        f.write(f"""path: {output_dir.absolute()}
train: images
val: images
names:
  0: smoke
  1: fire
nc: 2
""")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset/train")
    parser.add_argument("--output_dir", default="small_fire_dataset")
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--min_fire_area", type=int, default=50)
    parser.add_argument("--max_fire_area", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=4)  # Increase if you have more cores
    args = parser.parse_args()
    
    generate_synthetic_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        min_fire_area=args.min_fire_area,
        max_fire_area=args.max_fire_area,
        num_workers=args.num_workers
    )