# albumentations_augment.py
import albumentations as A
import cv2
from pathlib import Path
import random
import shutil

SRC_IMGS = Path("dataset/train/images")
SRC_LBL = Path("dataset/train/labels")
DST = Path("dataset_aug2/train")
DST_img = DST/"images"
DST_lbl = DST/"labels"

if DST.exists():
    shutil.rmtree(DST)
DST_img.mkdir(parents=True)
DST_lbl.mkdir(parents=True)

transform = A.Compose([
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.MotionBlur(p=0.2),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

imgs = list(SRC_IMGS.glob("*.*"))
for i, imgf in enumerate(random.sample(imgs, min(2000, len(imgs)))):
    img = cv2.imread(str(imgf))
    H,W = img.shape[:2]
    lblf = SRC_LBL/(imgf.stem + ".txt")
    bboxes = []
    cls = []
    if lblf.exists():
        for line in lblf.read_text().strip().splitlines():
            parts = line.split()
            c = int(parts[0])
            x_c,y_c,w,h = map(float, parts[1:])
            bboxes.append([x_c, y_c, w, h])
            cls.append(c)
    # apply augmentation
    try:
        res = transform(image=img, bboxes=bboxes, class_labels=cls)
    except Exception as e:
        # skip if augmentation invalid
        continue
    out_img = DST_img/("aug_"+imgf.name)
    cv2.imwrite(str(out_img), res['image'])
    # write labels
    out_lbl = DST_lbl/("aug_"+imgf.stem+".txt")
    with open(out_lbl, "w") as f:
        for c,bb in zip(res['class_labels'], res['bboxes']):
            x_c,y_c,w,h = bb
            f.write(f"{c} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")

print("Saved augmented images to", DST)
