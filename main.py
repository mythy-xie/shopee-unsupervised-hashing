from src import config
from src.data_sampler import create_mini_dataset
from src.features_baseline import extract_all_baselines
from src.train import train_hashing_model, extract_deep_features
from src.clustering import run_clustering_experiments
from src.visualization import (
    plot_group_samples, plot_baseline_features, plot_training_loss,
    plot_clustering_results, plot_tsne_manifold, inspect_cluster_semantics, plot_manifold_comparison
)


def main():
    print("=== UCI EECS 254 Shopee Unsupervised Clustering Project ===")

    config.seed_everything()
    print(f"Using compute device: {config.DEVICE}")
    print("-" * 50)

    print("\n>>> [Module 1] Starting Data Sampling...")
    mini_df = create_mini_dataset()

    plot_group_samples(mini_df)

    print("\n>>> [Module 2] Extracting Baseline Features...")
    X_color, X_shape = extract_all_baselines(mini_df)
    plot_baseline_features(mini_df)

    print("\n>>> [Module 3] Starting Deep Contrastive Learning...")
    model, loss_history = train_hashing_model(mini_df, num_epochs=2) # 2 for local debugging, should be 20
    plot_training_loss(loss_history)

    X_deep = extract_deep_features(model, mini_df)

    print("\n>>> [Module 4] Executing Algorithm Showdown...")
    feature_sets = {"Color": X_color, "Shape": X_shape, "Deep_Hash": X_deep}
    results_df, clustering_results = run_clustering_experiments(feature_sets, mini_df)
    plot_clustering_results(results_df)

    best_algo_key = "Deep_Hash_Agglo"
    best_labels = clustering_results.get(best_algo_key, clustering_results["Deep_Hash_KMeans"])

    print("\n>>> [Module 5] Unrolling the Manifold & Semantic Inspection...")
    plot_tsne_manifold(X_deep, mini_df, best_labels)
    inspect_cluster_semantics(mini_df, best_labels)
    plot_manifold_comparison(X_deep, mini_df, best_labels)

    print("\n" + "-" * 50)
    print("Pipeline Completed Successfully!")
    print(f"All figures have been saved to the '{config.FIGURES_DIR.name}' directory.")
    print("-" * 50)


if __name__ == "__main__":
    main()