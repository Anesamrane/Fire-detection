# actual_finetune.py
from ultralytics import YOLO
import argparse
from pathlib import Path
import torch

def fine_tune_small_fires(
    pretrained_weights="runs/detect/runs/detect/yolo11_preproc/weights/best.pt",
    data_yaml="small_fire_dataset/dataset.yaml",
    output_dir="runs/detect/small_fire_finetune",
    epochs=35,
    batch_size=8,  # Optimized for RTX 3090 VRAM
):
    # Validate paths
    assert Path(pretrained_weights).exists(), f"Pretrained weights not found: {pretrained_weights}"
    assert Path(data_yaml).exists(), f"Dataset YAML not found: {data_yaml}"

    print(f"🚀 Loading model from: {pretrained_weights}")
    model = YOLO(pretrained_weights)

    print(f"\n🔥 Starting fine-tuning on RTX 3090...")
    print(f"   • Dataset: {data_yaml}")
    print(f"   • Epochs: {epochs}")
    print(f"   • Batch size: {batch_size}")
    print(f"   • Output: {output_dir}")
    print(f"   • Device: GPU (RTX 3090)")

    # Verify CUDA availability
    if torch.cuda.is_available():
        print(f"✅ CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ WARNING: CUDA not available. Training will use CPU instead.")

    # Train with RTX 3090 optimization
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=640,
        project=output_dir,
        name="exp",
        exist_ok=True,

        # Augmentations for small fire detection
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.7,
        shear=2.0,
        perspective=0.001,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.8,
        mixup=0.15,
        copy_paste=0.3,
        erasing=0.3,

        # Optimizer & LR for GPU training
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,

        # RTX 3090 OPTIMIZED SETTINGS ⚡
        device=0,           # Explicitly use GPU 0 (your RTX 3090)
        workers=4,          # Higher workers for GPU throughput
        cache=False,        # Keep false to avoid VRAM overflow
        amp=True,           # Automatic Mixed Precision for RTX 3090
        half=True,          # FP16 precision for faster training
        
        # Training stability
        patience=10,
        close_mosaic=10,
        val=True,
        plots=True,
    )

    best_pt = Path(output_dir) / "exp" / "weights" / "best.pt"
    print(f"\n✅ Training complete! Best model saved to:\n{best_pt}")
    return str(best_pt)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_weights", type=str, required=True)
    parser.add_argument("--data_yaml", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="runs/detect/small_fire_finetune")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    fine_tune_small_fires(
        pretrained_weights=args.pretrained_weights,
        data_yaml=args.data_yaml,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )