from ultralytics import YOLO
import multiprocessing as mp
import torch

def main():
    assert torch.cuda.is_available(), "CUDA not available - check your PyTorch install"

    # Use pretrained YOLO11 small as base:
    model = YOLO("yolo11s.pt")   # will fine-tune the whole network and reinit detection head for nc=2 as needed

    model.train(
        data="d_fire_smoke.yaml",
        epochs=100,      # adjust
        imgsz=640,
        batch=24,
        device=0,
        workers=4,
        amp=True,        # mixed precision
        cache=False,     # avoid big RAM caching on Windows
        patience=20,     
        project="runs/detect",
        name="yolo11_dfire"
    )

if __name__ == "__main__":
    mp.freeze_support()  # windows multiprocessing safety
    main()
