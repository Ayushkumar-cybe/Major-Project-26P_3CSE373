
import os
import random
import shutil

random.seed(42)

raw_path = "data/raw"
train_path = "data/train"
val_path = "data/val"

classes = ["Leaf Blast", "Brown Spot", "Healthy"]

extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for cls in classes:

    source = os.path.join(raw_path, cls)

    if not os.path.isdir(source):
        raise FileNotFoundError(f"Source folder not found: {source}")

    images = [
        f for f in os.listdir(source)
        if f.lower().endswith(extensions)
        and os.path.isfile(os.path.join(source, f))
    ]

    if not images:
        raise ValueError(f"No images found in: {source}")

    random.shuffle(images)

    split_index = int(len(images) * 0.8)

    train_images = images[:split_index]
    val_images = images[split_index:]

    for destination_root, image_list in [
        (train_path, train_images),
        (val_path, val_images)
    ]:

        destination = os.path.join(destination_root, cls)
        os.makedirs(destination, exist_ok=True)

        for img in image_list:
            shutil.copy2(
                os.path.join(source, img),
                os.path.join(destination, img)
            )

    print(
        f"{cls}: "
        f"{len(train_images)} training images, "
        f"{len(val_images)} validation images"
    )

print("\nDataset preparation completed!")
