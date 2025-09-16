import cv2
import os
from glob import glob

# Paths
dataset_dir = "Dataset"
label_dir = "Label"
output_dir = "cells"

# Crop size (adjust depending on cell size in dataset)
CROP_SIZE = 64
half = CROP_SIZE // 2

# Make output folder
os.makedirs(output_dir, exist_ok=True)

# Get all images
image_paths = sorted(glob(os.path.join(dataset_dir, "*.jpg")))

for img_path in image_paths:
    # get image id (e.g. "1" from "1.jpg")
    img_name = os.path.basename(img_path)
    img_id, _ = os.path.splitext(img_name)

    # corresponding label file
    label_path = os.path.join(label_dir, f"{img_id}.txt")
    if not os.path.exists(label_path):
        print(f"⚠️ No label for {img_name}, skipping...")
        continue

    # read image
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # read annotations
    with open(label_path) as f:
        for i, line in enumerate(f):
            try:
                x, y, cls = map(int, line.split())
            except ValueError:
                print(f"⚠️ Bad line in {label_path}: {line.strip()}")
                continue

            # crop patch
            x1, y1 = max(0, x-half), max(0, y-half)
            x2, y2 = min(w, x+half), min(h, y+half)
            crop = img[y1:y2, x1:x2]

            # skip empty crops
            if crop.shape[0] == 0 or crop.shape[1] == 0:
                continue

            # save in class folder
            cls_dir = os.path.join(output_dir, str(cls))
            os.makedirs(cls_dir, exist_ok=True)
            save_path = os.path.join(cls_dir, f"{img_id}_{i}.jpg")
            cv2.imwrite(save_path, crop)

print("✅ Done! Cropped patches saved in:", output_dir)
