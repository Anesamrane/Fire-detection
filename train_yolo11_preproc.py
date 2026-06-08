# train_yolo11_preproc.py
from ultralytics import YOLO
import multiprocessing as mp
import torch

def main():
    assert torch.cuda.is_available(), "CUDA not available - check your PyTorch install"

    # Use pretrained YOLO11 small model as base
    model = YOLO("yolo11s.pt")   # or yolo11m.pt/yolo11l.pt if you want bigger

    model.train(
        data="d_fire_smoke_preproc.yaml",
        epochs=100,
        imgsz=832,        # larger helps small objects
        batch=8,          # safe for RTX 3090 at imgsz=832; drop if OOM
        device=0,
        workers=4,
        amp=True,
        cache=False,
        lr0=1e-3,         # initial LR (fine-tuning from pretrained)
        patience=30,
        project="runs/detect",
        name="yolo11_preproc"
    )

if __name__ == "__main__":
    mp.freeze_support()
    main()
