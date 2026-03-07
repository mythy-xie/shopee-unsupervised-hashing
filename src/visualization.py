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


def plot_baseline_features(df: pd.DataFrame, sample_size: int = 3) -> None:
    """Visualizes the Color and Shape features for a few random samples."""
    print("Generating baseline features visualization...")
    from src.features_baseline import extract_color_histogram

    sample_paths: list[str] = df['image_path'].sample(sample_size, random_state=config.RANDOM_SEED).tolist()
    fig, axes = plt.subplots(sample_size, 3, figsize=(15, 4 * sample_size))
    fig.suptitle("What the Algorithms See: Color vs. Packaging Shape", fontsize=16, fontweight='bold', y=1.02)

    for i, path in enumerate(sample_paths):
        if (img := cv2.imread(path)) is None: continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        axes[i, 0].imshow(img_rgb)
        axes[i, 0].set_title("Original Image", fontsize=12)
        axes[i, 0].axis('off')

        hist: np.ndarray = extract_color_histogram(path)
        axes[i, 1].plot(hist, color='teal')
        axes[i, 1].fill_between(range(len(hist)), hist, color='teal', alpha=0.3)
        axes[i, 1].set_title("Color Vector (HSV Histogram)", fontsize=12)
        axes[i, 1].set_xticks([])

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        axes[i, 2].imshow(edges, cmap='gray')
        axes[i, 2].set_title("Packaging Outline (Edge Map)", fontsize=12)
        axes[i, 2].axis('off')

    plt.tight_layout()
    save_path = config.FIGURES_DIR / "02_baseline_features.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()


def plot_training_loss(loss_history: list[float]) -> None:
    """Plots and saves the training loss curve."""
    print("Generating loss curve visualization...")
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker='o', color='crimson', linewidth=2)
    plt.title("Advanced Contrastive Training Loss", fontsize=14, fontweight='bold')
    plt.xlabel("Epoch")
    plt.ylabel("Loss (InfoNCE + Quant + Balance)")
    plt.grid(True, linestyle='--', alpha=0.7)

    save_path = config.FIGURES_DIR / "03_training_loss.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
