import json
import cv2
import random
from pathlib import Path
import matplotlib.pyplot as plt

# =========================
# PATH SETTINGS
# =========================
PROCESSED_ROOT = Path("data/processed/spd_pairs")

# クラスと色（RGB）
CLASS_COLOR = {
    "car": (0, 255, 0),          # 緑
    "truck": (0, 200, 0),
    "bus": (0, 150, 0),
    "pedestrian": (255, 0, 0),  # 赤
    "cyclist": (0, 0, 255),     # 青
}

# =========================
# LOAD ONE SAMPLE
# =========================
sample_files = list(PROCESSED_ROOT.glob("*.json"))
assert len(sample_files) > 0, "No processed samples found."

sample_path = random.choice(sample_files)

with open(sample_path, "r", encoding="utf-8") as f:
    sample = json.load(f)

image_path = Path(sample["infrastructure"]["image_path"])
label_path = Path(sample["infrastructure"]["label_path"])

print(f"Inspecting sample: {sample_path.name}")
print(f"Image: {image_path}")
print(f"Label: {label_path}")

# =========================
# LOAD IMAGE
# =========================
img = cv2.imread(str(image_path))
assert img is not None, "Failed to load image."

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# =========================
# LOAD LABEL
# =========================
with open(label_path, "r", encoding="utf-8") as f:
    objects = json.load(f)

# =========================
# DRAW BBOX
# =========================
for obj in objects:
    cls = obj.get("type", "").lower()
    if cls not in CLASS_COLOR:
        continue

    bbox = obj.get("bbox", None)
    if bbox is None or len(bbox) != 4:
        continue

    x1, y1, x2, y2 = map(int, bbox)
    color = CLASS_COLOR[cls]

    # bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # label
    track_id = obj.get("track_id", "N/A")
    text = f"{cls}:{track_id}"

    cv2.putText(
        img,
        text,
        (x1, max(y1 - 8, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )

# =========================
# SHOW IMAGE
# =========================
plt.figure(figsize=(14, 8))
plt.imshow(img)
plt.title(sample["pair_id"])
plt.axis("off")
plt.tight_layout()
plt.show()
print("num objects:", len(objects))
for obj in objects:
    print(obj["type"], obj.get("bbox"))
