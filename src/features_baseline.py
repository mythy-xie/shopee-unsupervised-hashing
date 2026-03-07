import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from tqdm import tqdm


def extract_color_histogram(img_path: str, bins: tuple[int, int, int] = (8, 8, 8)) -> np.ndarray:
    """Extracts a 3D HSV color histogram."""
    if (img := cv2.imread(img_path)) is None:
        return np.zeros(bins[0] * bins[1] * bins[2])

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def extract_shape_hog(img_path: str, image_size: tuple[int, int] = (64, 64)) -> np.ndarray:
    """Extracts HOG features for shape definition."""
    if (img := cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)) is None:
        return np.zeros(1764)

    img_resized = cv2.resize(img, image_size)
    features: np.ndarray = hog(
        img_resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        transform_sqrt=True,
        block_norm="L2-Hys"
    )
    return features


def extract_all_baselines(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Iterates through the dataset to extract both color and shape feature matrices."""
    print("Extracting Baseline Features (Color & Shape)...")

    image_paths: list[str] = df['image_path'].tolist()
    color_features_list: list[np.ndarray] = []
    shape_features_list: list[np.ndarray] = []

    for path in tqdm(image_paths, desc="Extracting Baselines"):
        color_features_list.append(extract_color_histogram(path))
        shape_features_list.append(extract_shape_hog(path))

    X_color: np.ndarray = np.array(color_features_list)
    X_shape: np.ndarray = np.array(shape_features_list)

    print(f"Extraction Complete! Color Matrix: {X_color.shape}, Shape Matrix: {X_shape.shape}")
    return X_color, X_shape