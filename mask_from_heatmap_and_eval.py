
"""
FIXED: Uses RAW heatmap (grayscale) instead of color detection in overlay
Now correctly masks high-importance regions based on actual heatmap values
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import csv
import sys
from datetime import datetime
from ultralytics import YOLO

def load_results(yolo_model, img_bgr):
    """Call Ultralytics YOLO and return the first Results object."""
    try:
        res = yolo_model(img_bgr)
    except Exception:
        res = yolo_model.predict(source=img_bgr)
    if isinstance(res, list) and len(res) > 0:
        return res[0]
    return res

def max_conf_all(results):
    if results is None:
        return 0.0
    boxes = getattr(results, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return 0.0
    try:
        confs = [b.conf.item() for b in boxes]
    except Exception:
        confs = [float(getattr(b, "conf", 0.0)) for b in boxes]
    return float(max(confs)) if confs else 0.0

def max_conf_for_class(results, cls_idx):
    if results is None:
        return 0.0
    boxes = getattr(results, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return 0.0
    vals = []
    for b in boxes:
        try:
            c = int(b.cls.item())
            conf = float(b.conf.item())
        except Exception:
            c = int(getattr(b, "cls", -1))
            conf = float(getattr(b, "conf", 0.0))
        if c == cls_idx:
            vals.append(conf)
    return float(max(vals)) if vals else 0.0

def create_mask_from_raw_heatmap(heatmap_gray, threshold=0.3, dilate=3, min_area=200):
    """
    Create mask directly from RAW grayscale heatmap (NOT overlay)
    - heatmap_gray: uint8 grayscale image (0-255) from first script's raw heatmap
    - threshold: minimum heatmap value to consider (0.0-1.0 scale)
    - dilate: kernel size for expansion (better coverage)
    - min_area: remove small noise regions
    """
    # Convert to float and normalize if needed
    if heatmap_gray.dtype == np.uint8:
        heatmap_norm = heatmap_gray.astype(np.float32) / 255.0
    else:
        heatmap_norm = heatmap_gray.copy()

    # Create initial mask using threshold
    mask = (heatmap_norm >= threshold).astype(np.uint8) * 255

    # Morphological operations for cleanup
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # Dilate to cover full important regions
    if dilate > 0:
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate*2+1, dilate*2+1))
        mask = cv2.dilate(mask, kernel_dilate)

    # Remove small components
    if min_area > 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask_clean = np.zeros_like(mask)
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                cv2.drawContours(mask_clean, [cnt], -1, 255, thickness=cv2.FILLED)
        mask = mask_clean

    return mask

def ensure_path(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to YOLO weights (.pt)")
    p.add_argument("--orig", required=True, help="Path to original image")
    p.add_argument("--raw_heatmap", required=True, help="Path to RAW GRAYSCALE heatmap (NOT overlay)")
    p.add_argument("--out_dir", default="masked_eval_out", help="Output folder")
    p.add_argument("--heatmap_threshold", type=float, default=0.3, 
                  help="Threshold for heatmap values (0.0-1.0). Lower = more regions masked")
    p.add_argument("--dilate", type=int, default=3, help="Dilation radius for mask expansion")
    p.add_argument("--min_area", type=int, default=200, help="Minimum component area (px)")
    p.add_argument("--mask_mode", choices=["black", "blur"], default="black", help="Masking method")
    p.add_argument("--class", dest="class_idx", type=int, default=None, help="Target class ID")
    args = p.parse_args()

    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Validate paths
    orig_path = Path(args.orig)
    heat_path = Path(args.raw_heatmap)  # NOW EXPECTS RAW HEATMAP
    for pth in (orig_path, heat_path):
        if not pth.exists():
            print(f"❌ File not found: {pth}")
            sys.exit(1)

    # Load images
    img_orig_bgr = cv2.imread(str(orig_path))
    if img_orig_bgr is None:
        print(f"❌ Failed to read original image: {orig_path}")
        sys.exit(1)

    # CRITICAL FIX: Read as GRAYSCALE heatmap
    raw_heatmap = cv2.imread(str(heat_path), cv2.IMREAD_GRAYSCALE)
    if raw_heatmap is None:
        print(f"❌ Failed to read RAW heatmap: {heat_path} (must be grayscale!)")
        sys.exit(1)

    # Resize heatmap to match original image dimensions
    if raw_heatmap.shape != img_orig_bgr.shape[:2]:
        raw_heatmap = cv2.resize(
            raw_heatmap,
            (img_orig_bgr.shape[1], img_orig_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    # Create mask from RAW heatmap values
    mask_uint8 = create_mask_from_raw_heatmap(
        raw_heatmap,
        threshold=args.heatmap_threshold,
        dilate=args.dilate,
        min_area=args.min_area
    )

    # Convert to boolean mask
    mask_bool = (mask_uint8 > 0)

    # Save debug visualizations
    mask_debug_path = OUT_DIR / f"mask_binary_{orig_path.stem}.png"
    cv2.imwrite(str(mask_debug_path), mask_uint8)

    # Create mask overlay visualization (red on original)
    mask_vis = np.zeros_like(img_orig_bgr)
    mask_vis[mask_bool] = (0, 0, 255)  # Red
    mask_overlay = cv2.addWeighted(img_orig_bgr, 0.6, mask_vis, 0.4, 0)
    mask_vis_path = OUT_DIR / f"mask_overlay_{orig_path.stem}.jpg"
    cv2.imwrite(str(mask_vis_path), mask_overlay)

    # Apply mask to original image
    masked = img_orig_bgr.copy()
    if args.mask_mode == "black":
        masked[mask_bool] = 0  # Black out
    else:
        blurred = cv2.GaussianBlur(img_orig_bgr, (51, 51), 0)
        masked[mask_bool] = blurred[mask_bool]  # Blur important regions

    masked_path = OUT_DIR / f"masked_{orig_path.stem}.jpg"
    cv2.imwrite(str(masked_path), masked)

    # Load YOLO model
    print("🚀 Loading YOLO model...")
    model = YOLO(args.model)

    # Run inference
    print("🔍 Running inference on original image...")
    res_orig = load_results(model, img_orig_bgr)
    conf_orig_all = max_conf_all(res_orig)
    conf_orig_class = max_conf_for_class(res_orig, args.class_idx) if args.class_idx is not None else None

    print("🔍 Running inference on masked image...")
    res_masked = load_results(model, masked)
    conf_masked_all = max_conf_all(res_masked)
    conf_masked_class = max_conf_for_class(res_masked, args.class_idx) if args.class_idx is not None else None

    # Calculate masked area percentage
    total_pixels = img_orig_bgr.shape[0] * img_orig_bgr.shape[1]
    masked_pixels = np.count_nonzero(mask_bool)
    masked_pct = 100.0 * masked_pixels / total_pixels

    print(f"\n📊 RESULTS:")
    print(f"Original confidence (all): {conf_orig_all:.4f}")
    print(f"Masked confidence (all): {conf_masked_all:.4f} (drop: {conf_orig_all - conf_masked_all:.4f})")
    if args.class_idx is not None:
        print(f"Original confidence (class {args.class_idx}): {conf_orig_class:.4f}")
        print(f"Masked confidence (class {args.class_idx}): {conf_masked_class:.4f} (drop: {conf_orig_class - conf_masked_class:.4f})")
    print(f"Masked area: {masked_pixels}/{total_pixels} px ({masked_pct:.2f}%)")

    # Save results to CSV
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = OUT_DIR / f"results_{orig_path.stem}_{ts}.csv"
    fields = [
        "image", "heatmap_threshold", "dilate", "min_area", "mask_mode",
        "masked_pixels", "masked_pct", "conf_orig_all", "conf_masked_all", "confidence_drop"
    ]
    if args.class_idx is not None:
        fields += [f"conf_orig_class_{args.class_idx}", f"conf_masked_class_{args.class_idx}", f"class_conf_drop"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        row = {
            "image": orig_path.name,
            "heatmap_threshold": args.heatmap_threshold,
            "dilate": args.dilate,
            "min_area": args.min_area,
            "mask_mode": args.mask_mode,
            "masked_pixels": masked_pixels,
            "masked_pct": masked_pct,
            "conf_orig_all": conf_orig_all,
            "conf_masked_all": conf_masked_all,
            "confidence_drop": conf_orig_all - conf_masked_all
        }
        if args.class_idx is not None:
            row[f"conf_orig_class_{args.class_idx}"] = conf_orig_class
            row[f"conf_masked_class_{args.class_idx}"] = conf_masked_class
            row[f"class_conf_drop"] = conf_orig_class - conf_masked_class
        writer.writerow(row)

    print("\n✅ SUCCESS! Outputs saved to:")
    print(f"   Mask visualization: {mask_vis_path}")
    print(f"   Masked image: {masked_path}")
    print(f"   Results CSV: {csv_path}")

if __name__ == "__main__":
    main()