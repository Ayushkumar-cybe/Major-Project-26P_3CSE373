from pathlib import Path
from collections import Counter
import random
import shutil

SOURCE = Path(r"D:\paddy-disease-classification\train_images")
DEST = Path("data/phase_b")

CLASS_MAP = {
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "bacterial_leaf_streak": "Bacterial Leaf Streak",
    "bacterial_panicle_blight": "Bacterial Panicle Blight",
    "brown_spot": "Brown Spot",
    "dead_heart": "Dead Heart",
    "downy_mildew": "Downy Mildew",
    "hispa": "Hispa",
    "leaf_blast": "Leaf Blast",
    "normal": "Healthy",
    "tungro": "Tungro",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
random.seed(42)

if not SOURCE.exists():
    raise FileNotFoundError(f"Source dataset not found: {SOURCE}")

# Never overwrite an existing Phase B dataset.
existing_images = [
    p for p in DEST.rglob("*")
    if p.is_file() and p.suffix.lower() in EXTENSIONS
]
if existing_images:
    raise RuntimeError(
        f"Destination already contains {len(existing_images)} images. "
        "Stopping to avoid overwriting data."
    )

# Validate all source classes before copying.
for source_name in CLASS_MAP:
    folder = SOURCE / source_name
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing source class: {folder}")
    if not any(p.is_file() and p.suffix.lower() in EXTENSIONS
               for p in folder.iterdir()):
        raise RuntimeError(f"No images found in {folder}")

train_counts = Counter()
val_counts = Counter()

for source_name, class_name in CLASS_MAP.items():
    files = [
        p for p in (SOURCE / source_name).iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    random.shuffle(files)
    split_index = int(len(files) * 0.8)

    train_files = files[:split_index]
    val_files = files[split_index:]

    train_dir = DEST / "train" / class_name
    val_dir = DEST / "val" / class_name

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    for file in train_files:
        shutil.copy2(file, train_dir / file.name)

    for file in val_files:
        shutil.copy2(file, val_dir / file.name)

    train_counts[class_name] = len(train_files)
    val_counts[class_name] = len(val_files)

    print(
        f"{class_name:28} "
        f"Total: {len(files):4} | "
        f"Train: {len(train_files):4} | "
        f"Val: {len(val_files):4}"
    )

print("-" * 75)
print("TOTAL TRAIN:", sum(train_counts.values()))
print("TOTAL VAL:  ", sum(val_counts.values()))
print("TOTAL:      ", sum(train_counts.values()) + sum(val_counts.values()))
print("\nDataset preparation completed.")
