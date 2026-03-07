import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE, MDS, Isomap, LocallyLinearEmbedding
from sklearn.decomposition import PCA
import warnings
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


def plot_clustering_results(results_df: pd.DataFrame) -> None:
    """Plots and saves the silhouette score comparison bar chart."""
    print("Generating clustering evaluation chart...")
    plt.figure(figsize=(12, 6))

    # below for local debugging, should be replaced with the commented-out part
    sns.barplot(data=results_df, x="Experiment", y="Silhouette", hue="Experiment", palette="viridis", legend=False)
    # sns.barplot(data=results_df, x="Experiment", y="Silhouette", palette="viridis")

    plt.title("Clustering Tightness (Silhouette Score) - Higher is Better", fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    save_path = config.FIGURES_DIR / "04_clustering_scores.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()


def plot_tsne_manifold(X_deep: np.ndarray, df: pd.DataFrame, best_labels: np.ndarray) -> None:
    """Computes and saves the 2D t-SNE manifold of deep features."""
    print("Computing t-SNE projection (this may take a minute)...")

    # below for local debugging, should be replaced with the commented-out part
    n_samples = X_deep.shape[0]
    pca_dims = min(50, X_deep.shape[1], n_samples)
    X_pca: np.ndarray = PCA(n_components=pca_dims, random_state=42).fit_transform(X_deep)
    perp = min(30, max(2, n_samples // 3))
    tsne = TSNE(n_components=2, perplexity=perp, init='pca', random_state=42, n_jobs=-1)
    X_tsne: np.ndarray = tsne.fit_transform(X_pca)
    # X_pca: np.ndarray = PCA(n_components=min(50, X_deep.shape[1])).fit_transform(X_deep)
    # tsne = TSNE(n_components=2, perplexity=30, init='pca', random_state=42, n_jobs=-1)
    # X_tsne: np.ndarray = tsne.fit_transform(X_pca)

    df_plot = df.copy()
    df_plot['tsne_x'] = X_tsne[:, 0]
    df_plot['tsne_y'] = X_tsne[:, 1]
    df_plot['cluster_label'] = best_labels

    top_n: int = 20
    top_clusters: list[int] = df_plot['cluster_label'].value_counts().nlargest(top_n).index.tolist()
    df_plot['plot_color'] = df_plot['cluster_label'].map(lambda x: x if x in top_clusters else -1)

    plt.figure(figsize=(14, 10))
    sns.scatterplot(
        data=df_plot, x='tsne_x', y='tsne_y', hue='plot_color',
        palette='Spectral', legend=None, alpha=0.6, edgecolor='w', linewidth=0.5
    )
    plt.title("2D Manifold Projection of Deep Hashing Features", fontsize=16, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.3)

    save_path = config.FIGURES_DIR / "05_tsne_manifold.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()


# below for local debugging, should be replaced with the commented-out part
def inspect_cluster_semantics(df: pd.DataFrame, labels: np.ndarray, num_clusters: int = 4,
                              imgs_per_cluster: int = 6) -> None:
    """Saves a grid of images from selected clusters for semantic inspection (with auto-fallback for small datasets)."""
    print("Generating semantic cluster inspection grid...")
    df_temp = df.copy()
    df_temp['cluster_label'] = labels

    cluster_counts = df_temp['cluster_label'].value_counts()

    actual_imgs_per_cluster = min(imgs_per_cluster, cluster_counts.max())

    eligible_clusters: list[int] = cluster_counts[cluster_counts >= actual_imgs_per_cluster].index.tolist()

    actual_num_clusters = min(num_clusters, len(eligible_clusters))

    if actual_num_clusters == 0:
        print("Not enough data to generate semantic inspection grid. Skipping.")
        return

    selected_clusters: np.ndarray = np.random.choice(eligible_clusters, size=actual_num_clusters, replace=False)

    fig, axes = plt.subplots(actual_num_clusters, actual_imgs_per_cluster, figsize=(18, 3 * actual_num_clusters))

    if actual_num_clusters == 1:
        axes = np.expand_dims(axes, axis=0)

    fig.suptitle("Semantic Inspection: What is inside the clusters?", fontsize=18, fontweight='bold', y=1.05)

    for i, cluster_id in enumerate(selected_clusters):
        cluster_samples: list[str] = df_temp[df_temp['cluster_label'] == cluster_id]['image_path'].head(
            actual_imgs_per_cluster).tolist()

        for j in range(actual_imgs_per_cluster):
            ax = axes[i, j]
            ax.axis('off')
            if j < len(cluster_samples):
                if (img := cv2.imread(cluster_samples[j])) is not None:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

                title: str = f"Cluster #{cluster_id}\n(Sample 1)" if j == 0 else f"Sample {j + 1}"
                color = 'red' if j == 0 else 'black'
                weight = 'bold' if j == 0 else 'normal'
                ax.set_title(title, fontsize=10, color=color, fontweight=weight)

    plt.tight_layout()
    save_path = config.FIGURES_DIR / "06_semantic_inspection.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
# def inspect_cluster_semantics(df: pd.DataFrame, labels: np.ndarray, num_clusters: int = 4,
#                               imgs_per_cluster: int = 6) -> None:
#     """Saves a grid of images from selected clusters for semantic inspection."""
#     print("Generating semantic cluster inspection grid...")
#     df_temp = df.copy()
#     df_temp['cluster_label'] = labels
#
#     cluster_counts = df_temp['cluster_label'].value_counts()
#     eligible_clusters: list[int] = cluster_counts[cluster_counts >= imgs_per_cluster].index.tolist()
#     selected_clusters: np.ndarray = np.random.choice(eligible_clusters, size=num_clusters, replace=False)
#
#     fig, axes = plt.subplots(num_clusters, imgs_per_cluster, figsize=(18, 3 * num_clusters))
#     fig.suptitle("Semantic Inspection: What is inside the clusters?", fontsize=18, fontweight='bold', y=1.05)
#
#     for i, cluster_id in enumerate(selected_clusters):
#         cluster_samples: list[str] = df_temp[df_temp['cluster_label'] == cluster_id]['image_path'].head(
#             imgs_per_cluster).tolist()
#
#         for j in range(imgs_per_cluster):
#             ax = axes[i, j]
#             ax.axis('off')
#             if j < len(cluster_samples):
#                 if (img := cv2.imread(cluster_samples[j])) is not None:
#                     ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
#
#                 title: str = f"Cluster #{cluster_id}\n(Sample 1)" if j == 0 else f"Sample {j + 1}"
#                 color = 'red' if j == 0 else 'black'
#                 weight = 'bold' if j == 0 else 'normal'
#                 ax.set_title(title, fontsize=10, color=color, fontweight=weight)
#
#     plt.tight_layout()
#     save_path = config.FIGURES_DIR / "06_semantic_inspection.png"
#     plt.savefig(save_path, bbox_inches='tight', dpi=150)
#     plt.close()


def plot_manifold_comparison(X_deep: np.ndarray, df: pd.DataFrame, best_labels: np.ndarray) -> None:
    """Computes and saves the advanced manifold learning comparison (Top 20 clusters)."""
    print("Computing multi-algorithm manifold comparison (Top 20 clusters)...")
    warnings.filterwarnings("ignore", category=UserWarning)

    df_temp = df.copy()
    df_temp['best_label'] = best_labels

    top_n: int = 20
    top_clusters: list[int] = df_temp['best_label'].value_counts().nlargest(top_n).index.tolist()
    mask: pd.Series = df_temp['best_label'].isin(top_clusters)

    df_top: pd.DataFrame = df_temp[mask].copy()
    X_top: np.ndarray = X_deep[mask]

    # below for local debugging, should be replaced with the commented-out part
    n_samples_top = X_top.shape[0]
    pca_dims = min(50, X_top.shape[1], n_samples_top)
    X_top_pca: np.ndarray = PCA(n_components=pca_dims, random_state=42).fit_transform(X_top)
    perp = min(30, max(2, n_samples_top // 3))
    n_neighbors = min(15, max(2, n_samples_top - 1))
    manifold_methods: dict = {
        "t-SNE": TSNE(n_components=2, perplexity=perp, init='pca', random_state=42),
        "MDS": MDS(n_components=2, random_state=42, normalized_stress='auto'),
        "Isomap": Isomap(n_neighbors=n_neighbors, n_components=2),
        "Hessian LLE": LocallyLinearEmbedding(n_neighbors=n_neighbors, n_components=2, method='hessian',
                                              eigen_solver='dense', random_state=42),
        "LTSA": LocallyLinearEmbedding(n_neighbors=n_neighbors, n_components=2, method='ltsa', eigen_solver='dense',
                                       random_state=42)
    }
    # X_top_pca: np.ndarray = PCA(n_components=min(50, X_top.shape[1]), random_state=42).fit_transform(X_top)
    # manifold_methods: dict = {
    #     "t-SNE": TSNE(n_components=2, perplexity=30, init='pca', random_state=42),
    #     "MDS": MDS(n_components=2, random_state=42, normalized_stress='auto'),
    #     "Isomap": Isomap(n_neighbors=15, n_components=2),
    #     "Hessian LLE": LocallyLinearEmbedding(n_neighbors=15, n_components=2, method='hessian', eigen_solver='dense',
    #                                           random_state=42),
    #     "LTSA": LocallyLinearEmbedding(n_neighbors=15, n_components=2, method='ltsa', eigen_solver='dense',
    #                                    random_state=42)
    # }

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()
    palette = sns.color_palette("tab20", top_n)

    for i, (name, algorithm) in enumerate(manifold_methods.items()):
        try:
            proj_2d: np.ndarray = algorithm.fit_transform(X_top_pca)
            df_top[f'dim1_{name}'] = proj_2d[:, 0]
            df_top[f'dim2_{name}'] = proj_2d[:, 1]

            sns.scatterplot(
                data=df_top, x=f'dim1_{name}', y=f'dim2_{name}', hue='best_label',
                palette=palette, ax=axes[i], legend=False, alpha=0.8, edgecolor='w', linewidth=0.3, s=40
            )
            axes[i].set_title(name, fontsize=15, fontweight='bold')
            axes[i].axis('off')
        except Exception as e:
            axes[i].set_title(f"{name} (Failed)", fontsize=15, color='red')
            axes[i].axis('off')

    fig.delaxes(axes[5])
    plt.suptitle("Manifold Learning Comparison (Top 20 Clusters Only)", fontsize=22, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = config.FIGURES_DIR / "07_manifold_comparison.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
