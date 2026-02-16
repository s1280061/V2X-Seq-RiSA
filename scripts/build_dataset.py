import json
from pathlib import Path
from tqdm import tqdm

# =========================
# PATH SETTINGS
# =========================
RAW_ROOT = Path(r"D:/V2X-Seq-SPD-Example")
OUT_ROOT = Path("data/processed/spd_pairs")

COOP_INFO = RAW_ROOT / "cooperative" / "data_info.json"

INFRA_ROOT = RAW_ROOT / "infrastructure-side"
INFRA_IMAGE = INFRA_ROOT / "image"
INFRA_LABEL = INFRA_ROOT / "label" / "camera"
INFRA_LIDAR = INFRA_ROOT / "velodyne"

OUT_ROOT.mkdir(parents=True, exist_ok=True)

# =========================
# LOAD PAIRS
# =========================
with open(COOP_INFO, "r", encoding="utf-8") as f:
    pairs = json.load(f)

print(f"Loaded {len(pairs)} cooperative pairs")

# =========================
# BUILD DATASET
# =========================
valid_count = 0

for p in tqdm(pairs):
    veh_frame = p["vehicle_frame"]
    infra_frame = p["infrastructure_frame"]
    seq = p["vehicle_sequence"]

    image_path = INFRA_IMAGE / f"{infra_frame}.jpg"
    label_path = INFRA_LABEL / f"{infra_frame}.json"
    lidar_path = INFRA_LIDAR / f"{infra_frame}.pcd"

    # 必須ファイルがなければスキップ
    if not image_path.exists():
        continue
    if not label_path.exists():
        continue

    sample = {
        "pair_id": f"{seq}_{veh_frame}_{infra_frame}",
        "vehicle": {
            "sequence": seq,
            "frame": veh_frame
        },
        "infrastructure": {
            "sequence": p["infrastructure_sequence"],
            "frame": infra_frame,
            "image_path": str(image_path),
            "label_path": str(label_path),
            "lidar_path": str(lidar_path) if lidar_path.exists() else None
        },
        "system_error_offset": p.get("system_error_offset", None)
    }

    out_path = OUT_ROOT / f"{sample['pair_id']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sample, f, indent=2)

    valid_count += 1

print(f"✅ Created {valid_count} processed samples")
