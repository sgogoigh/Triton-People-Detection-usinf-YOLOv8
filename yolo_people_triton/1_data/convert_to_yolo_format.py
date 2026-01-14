# convert to yolo label format
import os, json, shutil
from collections import defaultdict
from tqdm import tqdm

ROOT = "/workspace/yolo_people_triton"
COCO_IMG_DIR = f"{ROOT}/1_data/coco_raw/val2017"
COCO_ANN = f"{ROOT}/1_data/coco_raw/annotations/instances_val2017.json"

OUT_IMG_DIR = f"{ROOT}/1_data/coco_person_yolo/images/val"
OUT_LBL_DIR = f"{ROOT}/1_data/coco_person_yolo/labels/val"

os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_LBL_DIR, exist_ok=True)

with open(COCO_ANN, "r") as f:
    coco = json.load(f)

# Find COCO person category id
person_cat_id = None
for c in coco["categories"]:
    if c["name"] == "person":
        person_cat_id = c["id"]
        break
assert person_cat_id is not None, "Could not find 'person' category!"

# Map image_id -> info
img_info = {im["id"]: (im["file_name"], im["width"], im["height"]) for im in coco["images"]}

# Collect person anns per image
anns_by_img = defaultdict(list)
for ann in coco["annotations"]:
    if ann.get("iscrowd", 0) == 1:
        continue
    if ann["category_id"] == person_cat_id:
        anns_by_img[ann["image_id"]].append(ann)

kept_images = 0
total_labels = 0

for image_id, anns in tqdm(anns_by_img.items(), desc="COCO → YOLO (person-only)"):
    if image_id not in img_info:
        continue
    file_name, W, H = img_info[image_id]
    src_img = os.path.join(COCO_IMG_DIR, file_name)
    if not os.path.exists(src_img):
        continue

    yolo_lines = []
    for ann in anns:
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:
            continue

        xc = (x + w / 2) / W
        yc = (y + h / 2) / H
        wn = w / W
        hn = h / H

        # Clamp to [0,1]
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        wn = min(max(wn, 0.0), 1.0)
        hn = min(max(hn, 0.0), 1.0)

        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

    if not yolo_lines:
        continue

    shutil.copy2(src_img, os.path.join(OUT_IMG_DIR, file_name))
    lbl_path = os.path.join(OUT_LBL_DIR, os.path.splitext(file_name)[0] + ".txt")
    with open(lbl_path, "w") as f:
        f.write("\n".join(yolo_lines))

    kept_images += 1
    total_labels += len(yolo_lines)

print("\n✅ Conversion complete.")
print("Images kept:", kept_images)
print("Total person boxes:", total_labels)
print("Images dir:", OUT_IMG_DIR)
print("Labels dir:", OUT_LBL_DIR)