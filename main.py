from src import config
from src.data_sampler import create_mini_dataset
from src.features_baseline import extract_all_baselines
from src.train import train_hashing_model, extract_deep_features
from src.visualization import plot_group_samples, plot_baseline_features, plot_training_loss


def main():
    print("=== UCI EECS 254 Shopee Unsupervised Clustering Project ===")

    config.seed_everything()
    print(f"Using compute device: {config.DEVICE}")
    print("-" * 50)

    print("\n[Module 1] Starting Data Sampling...")
    mini_df = create_mini_dataset()

    plot_group_samples(mini_df)

    print("\n[Module 2] Extracting Baseline Features...")
    X_color, X_shape = extract_all_baselines(mini_df)
    plot_baseline_features(mini_df)

    print("\n[Module 3] Starting Deep Contrastive Learning...")
    model, loss_history = train_hashing_model(mini_df, num_epochs=20)
    plot_training_loss(loss_history)

    X_deep = extract_deep_features(model, mini_df)

    print("\n>>> Pipeline Steps 1-3 Completed Successfully! <<<")


if __name__ == "__main__":
    main()