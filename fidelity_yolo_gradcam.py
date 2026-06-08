# fidelity_yolo_gradcam.py
"""
Compute Grad-CAM + fidelity for a YOLO model on one image (or a folder).
Usage example (Windows):
python fidelity_yolo_gradcam.py --model runs/detect/yolo11_preproc/weights/best.pt --img dataset_preproc/test/images/WEB11173.jpg --out_dir fidelity_results --img_size 832 --mask_method blur --thresholds 0.1,0.2,0.3,0.5
"""

import os
import argparse
import csv
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn as nn

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def max_confidence(results):
    if results is None or len(results) == 0: return 0.0
    boxes = getattr(results[0], "boxes", None)
    if boxes is None or len(boxes) == 0: return 0.0
    return max(b.conf.item() for b in boxes)

def apply_mask_zero(rgb_img, mask):
    out = rgb_img.copy()
    out[mask] = 0.0
    return out

def apply_mask_blur(rgb_img, mask, ksize=21):
    img_u8 = (rgb_img * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(img_u8, (ksize, ksize), 0).astype(np.float32) / 255.0
    out = rgb_img.copy()
    out[mask] = blurred[mask]
    return out

def main(args):
    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"
    print("Device:", device)
    ensure_dir(args.out_dir)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    # load YOLO
    print("Loading YOLO model...")
    yolo = YOLO(args.model)
    full_model = yolo.model.to(device).eval()

    # extract backbone (heuristic: slice first N modules before detect head)
    N = args.backbone_modules
    backbone = nn.Sequential(*list(full_model.model[:N])).to(device).eval()
    print(f"Backbone extracted (first {N} modules)")

    # pick a conv layer inside backbone for Grad-CAM
    target_layer = None
    for m in backbone.modules():
        if isinstance(m, nn.Conv2d):
            target_layer = m
    assert target_layer is not None, "No Conv2d found in backbone"

    # wrapper: backbone -> GAP -> tiny FC scalar (so GradCAM has a scalar loss to backprop)
    class BackboneWithScalar(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = None

        def forward(self, x):
            feats = self.backbone(x)                   # (B, C, H, W)
            gap = self.pool(feats).flatten(1)          # (B, C)
            if self.fc is None:
                C = gap.shape[1]
                # initialize fc on same device
                self.fc = nn.Linear(C, 1).to(gap.device)
            return self.fc(gap)                        # (B,1)

    wrapper = BackboneWithScalar(backbone).to(device)

    # Build Grad-CAM on wrapper but target the conv inside backbone
    cam = GradCAM(model=wrapper, target_layers=[target_layer])

    # load and preprocess image (letterbox consistent with YOLO)
    img_bgr = cv2.imread(args.img)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {args.img}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    lb = LetterBox(new_shape=args.img_size)
    img_lb = lb(image=img_rgb)  # letterboxed HxWx3 (numpy)
    img_norm = img_lb.astype(np.float32) / 255.0  # [0,1]

    input_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float().to(device)
    # Make sure autograd can track the input (some libs require this)
    input_tensor.requires_grad_(True)

    # Baseline YOLO on the ORIGINAL (non-letterboxed) image
    print("Running YOLO on original image for baseline confidence...")
    res_orig = yolo(img_bgr)
    conf_orig = max_confidence(res_orig)
    print("Baseline max confidence:", conf_orig)

    # initialize wrapper.fc by doing a forward (creates fc, with requires_grad True)
    wrapper.train()
    _ = wrapper(input_tensor)   # lazy init of fc
    wrapper.eval()

    # Run Grad-CAM: provide an explicit target so GradCAM backpropagates that scalar
    print("Computing Grad-CAM (GradCAM requires autograd)...")
    # Use the classifier target 0 (our wrapper returns shape (B,1) so index 0 exists)
    targets = [ClassifierOutputTarget(0)]
    # do NOT wrap this call with torch.no_grad()
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]  # HxW in [0,1]

    # save heatmap
    heat_vis = show_cam_on_image(img_norm, grayscale_cam, use_rgb=True)
    heat_path = Path(args.out_dir) / f"gradcam_{Path(args.img).stem}_{ts}.jpg"
    cv2.imwrite(str(heat_path), cv2.cvtColor(heat_vis, cv2.COLOR_RGB2BGR))
    print("Saved heatmap:", heat_path)

    thresholds = [float(x) for x in args.thresholds.split(",")]
    rows = []

    for t in thresholds:
        q = np.quantile(grayscale_cam, 1.0 - t)
        mask = grayscale_cam >= q  # HxW boolean (True = salient)
        mask3 = np.repeat(mask[:, :, None], 3, axis=2)

        if args.mask_method == "zero":
            masked_rgb = apply_mask_zero(img_norm, mask3)
        else:
            masked_rgb = apply_mask_blur(img_norm, mask3, ksize=args.blur_ksize)

        masked_bgr = cv2.cvtColor((masked_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        print(f"Running YOLO on masked image (top {int(t*100)}% salient)...")
        res_masked = yolo(masked_bgr)
        conf_masked = max_confidence(res_masked)
        fidelity = conf_orig - conf_masked
        print(f" > conf_masked={conf_masked:.4f} fidelity={fidelity:.4f}")

        out_img = Path(args.out_dir) / f"masked_top{int(t*100)}_{Path(args.img).stem}_{ts}.jpg"
        cv2.imwrite(str(out_img), masked_bgr)

        rows.append({
            "image": Path(args.img).name,
            "threshold": t,
            "conf_original": conf_orig,
            "conf_masked": conf_masked,
            "fidelity": fidelity,
            "heatmap": str(heat_path),
            "masked_image": str(out_img)
        })

    csv_path = Path(args.out_dir) / f"fidelity_{Path(args.img).stem}_{ts}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Saved CSV:", csv_path)
    print("DONE.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="YOLO weights .pt path")
    parser.add_argument("--img", required=True, help="Input image (cv2 readable)")
    parser.add_argument("--out_dir", default="fidelity_out", help="Output directory")
    parser.add_argument("--img_size", type=int, default=640, help="Letterbox size (multiple of 32)")
    parser.add_argument("--thresholds", default="0.1,0.2,0.3,0.5", help="Comma-separated top fractions")
    parser.add_argument("--mask_method", choices=["zero", "blur"], default="blur", help="Masking method")
    parser.add_argument("--blur_ksize", type=int, default=21, help="Kernel size for blur mask")
    parser.add_argument("--backbone_modules", type=int, default=10, help="Heuristic slice count for backbone")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU run")
    args = parser.parse_args()
    main(args)
