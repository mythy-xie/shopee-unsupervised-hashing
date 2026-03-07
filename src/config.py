import os
import random
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"

CSV_PATH: Path = RAW_DATA_DIR / "train.csv"
IMG_DIR: Path = RAW_DATA_DIR / "train_images"
MINI_CSV_PATH: Path = PROCESSED_DATA_DIR / "train_mini.csv"

NUM_GROUPS_TO_SAMPLE: int = 4 # 4 for local debugging, should be 3500
RANDOM_SEED: int = 42

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def seed_everything(seed: int = RANDOM_SEED) -> None:
    """Fixes random seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
