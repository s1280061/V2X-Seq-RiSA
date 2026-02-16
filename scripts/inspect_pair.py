import json
import cv2
import random
from pathlib import Path
import matplotlib.pyplot as plt

# =========================
# PATH SETTINGS
# =========================
RAW_ROOT = Path(r"D:/V2X-Seq-SPD-Example")
PROCESSED_ROOT = Path("data/processed/spd_pairs")

INFRA_IMAGE_ROOT = RAW_ROOT / "infrastructure-side" / "image"
VEHICLE_IMAGE_ROOT = RAW_ROOT / "vehicle-side" / "image"

# =========================
# LOAD ONE SAMPLE
# =========================
sample_files = list(PROCESSED_ROOT.glob("*.json"))
assert len(sample_files) > 0, "No processed samples found."

sample_path = random.choice(sample_files)

with open(sample_path, "r", encoding="utf-8") as f:
    sample = json.load(f)

pair_id = sample["pair_id"]

infra_frame = sample["infrastructure"]["frame"]
vehicle_frame = sample["vehicle"]["frame"]

infra_image_path = INFRA_IMAGE_ROOT / f"{infra_frame}.jpg"
vehicle_image_path = VEHICLE_IMAGE_ROOT / f"{vehicle_frame}.jpg"

print(f"Pair: {pair_id}")
print(f"Infra image: {infra_image_path}")
print(f"Vehicle image: {vehicle_image_path}")

assert infra_image_path.exists(), "Infra image not found."
assert vehicle_image_path.exists(), "Vehicle image not found."

# =========================
# LOAD IMAGES
# =========================
infra_img = cv2.imread(str(infra_image_path))
vehicle_img = cv2.imread(str(vehicle_image_path))

infra_img = cv2.cvtColor(infra_img, cv2.COLOR_BGR2RGB)
vehicle_img = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2RGB)

# =========================
# RESIZE (optional)
# =========================
h = min(infra_img.shape[0], vehicle_img.shape[0])
infra_img = cv2.resize(
    infra_img, (int(infra_img.shape[1] * h / infra_img.shape[0]), h)
)
vehicle_img = cv2.resize(
    vehicle_img, (int(vehicle_img.shape[1] * h / vehicle_img.shape[0]), h)
)

# =========================
# SHOW SIDE BY SIDE
# =========================
plt.figure(figsize=(18, 6))

plt.subplot(1, 2, 1)
plt.imshow(infra_img)
plt.title("Infrastructure-side view")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(vehicle_img)
plt.title("Vehicle-side (ego) view")
plt.axis("off")

plt.suptitle(pair_id, fontsize=14)
plt.tight_layout()
plt.show()
