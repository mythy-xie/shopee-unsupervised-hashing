import pandas as pd
import numpy as np
from src import config


def create_mini_dataset() -> pd.DataFrame:
    """Samples the original dataset and creates a balanced mini dataset."""
    print(f"Reading original dataset from {config.CSV_PATH}...")

    if not config.CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found! Please ensure 'train.csv' is placed in {config.RAW_DATA_DIR}"
        )

    df: pd.DataFrame = pd.read_csv(config.CSV_PATH)
    print(f"Original dataset size: {len(df)} images, {df['label_group'].nunique()} groups.")

    unique_groups: np.ndarray = df['label_group'].unique()

    sampled_groups: np.ndarray = np.random.choice(
        unique_groups, size=config.NUM_GROUPS_TO_SAMPLE, replace=False
    )

    mini_df: pd.DataFrame = df[df['label_group'].isin(sampled_groups)].reset_index(drop=True)

    mini_df['image_path'] = mini_df['image'].map(lambda img_name: str(config.IMG_DIR / img_name))

    mini_df.to_csv(config.MINI_CSV_PATH, index=False)

    print("\nMini dataset successfully created!")
    print(f"Saved to: {config.MINI_CSV_PATH}")
    print(f"Mini dataset size: {len(mini_df)} images, {mini_df['label_group'].nunique()} groups.")

    return mini_df