from src import config
from src.data_sampler import create_mini_dataset
from src.visualization import plot_group_samples


def main():
    print("=== UCI EECS 254 Shopee Unsupervised Clustering Project ===")

    config.seed_everything()
    print(f"Using compute device: {config.DEVICE}")
    print("-" * 50)

    print("\n[Module 1] Starting Data Sampling...")
    mini_df = create_mini_dataset()

    plot_group_samples(mini_df)

    print("\n>>> Pipeline Step 1 Completed Successfully! <<<")


if __name__ == "__main__":
    main()