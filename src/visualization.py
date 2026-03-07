import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src import config


def plot_group_samples(df: pd.DataFrame, num_groups: int = 3, max_images_per_group: int = 5) -> None:
    """Visualizes samples from the same label_group and saves the figure."""
    print("Generating intra-class variations visualization...")

    group_counts = df['label_group'].value_counts()
    valid_groups: list[int] = group_counts[group_counts >= 3].index.tolist()

    selected_groups: np.ndarray = np.random.choice(valid_groups, size=num_groups, replace=False)

    fig, axes = plt.subplots(num_groups, max_images_per_group, figsize=(16, 3 * num_groups))
    fig.suptitle("Shopee Dataset: Intra-class Variations & Noise", fontsize=16, fontweight='bold', y=1.05)

    for i, group_id in enumerate(selected_groups):
        group_imgs: list[str] = df[df['label_group'] == group_id]['image_path'].tolist()

        for j in range(max_images_per_group):
            ax = axes[i, j]
            ax.axis('off')

            if j < (num_imgs := len(group_imgs)):
                if (img := cv2.imread(group_imgs[j])) is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax.imshow(img)

                title: str = f"Group: {group_id}\n(Reference)" if j == 0 else f"Variation {j}"
                ax.set_title(title, fontsize=10)

    plt.tight_layout()

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_path = config.FIGURES_DIR / "01_intra_class_variations.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"Visualization saved to: {save_path}")
    plt.close()