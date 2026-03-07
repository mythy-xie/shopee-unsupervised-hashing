import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path


def create_mock_dataset(num_groups=5, images_per_group=4):
    """
    Creates a tiny, fake dataset for local pipeline debugging.
    Total images: num_groups * images_per_group
    """
    print("Generating Mock Data for Local Debugging...")

    PROJECT_ROOT = Path(__file__).resolve().parent
    RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
    IMG_DIR = RAW_DATA_DIR / "train_images"

    IMG_DIR.mkdir(parents=True, exist_ok=True)

    image_names = []
    label_groups = []

    for group_id in range(num_groups):
        for img_idx in range(images_per_group):
            img_name = f"mock_group{group_id}_img{img_idx}.jpg"
            image_names.append(img_name)
            label_groups.append(group_id)

            mock_img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
            cv2.imwrite(str(IMG_DIR / img_name), mock_img)

    df = pd.DataFrame({
        'posting_id': [f'mock_post_{i}' for i in range(len(image_names))],
        'image': image_names,
        'image_phash': ['mockhash123' for _ in range(len(image_names))],
        'title': [f'Mock Product {i}' for i in range(len(image_names))],
        'label_group': label_groups
    })

    csv_path = RAW_DATA_DIR / "train.csv"
    df.to_csv(csv_path, index=False)

    print(f"Mock dataset created successfully!")
    print(f"CSV Path: {csv_path}")
    print(f"Images created: {len(image_names)} (in {IMG_DIR})")


if __name__ == "__main__":
    create_mock_dataset()