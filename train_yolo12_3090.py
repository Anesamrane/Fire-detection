from ultralytics import YOLO
import multiprocessing as mp
import torch

def main():
    assert torch.cuda.is_available(), "CUDA not available - check PyTorch install"

    # Use pretrained YOLO12 small (s) as base for fine-tuning
    model = YOLO("yolo12s.pt")   # change to yolo12m.pt / yolo12l.pt for larger models

    model.train(
        data="d_fire_smoke.yaml",  
        epochs=100,
        imgsz=640,
        batch=24,      
        device=0,
        workers=4,     # safe on Windows
        amp=True,      # mixed precision — speeds up & saves memory on RTX 3090
        cache=False,   # keep False on Windows to avoid RAM lockups
        patience=20,   # early stopping
        project="runs/detect",
        name="yolo12_dfire",
        # resume=True  # ONLY enable when you intend to resume a specific run
    )

if __name__ == "__main__":
    mp.freeze_support()
    main()
