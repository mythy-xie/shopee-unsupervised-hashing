# Unsupervised Deep Hashing for E-commerce Product Clustering
\* UC IRVINE EECS 254 COURSE PROJECT

This repository implements an end-to-end unsupervised machine learning pipeline to cluster highly diverse and noisy e-commerce product images. It contrasts traditional computer vision baseline features (Color HSV Histograms, Shape HOG) against a **Contrastive Deep Hashing Neural Network (ResNet18 + InfoNCE + Quantization)** to extract robust, compact semantic representations.

The project concludes with a comprehensive algorithm showdown (K-Means vs. Agglomerative) and advanced Manifold Learning visualizations (t-SNE, MDS, Isomap, Hessian LLE, LTSA).

##  1. Quick Start (Environment Setup)

This project uses `uv` for high-performance dependency management. Please follow these steps to set up your environment in minutes.

### Step 1: Install uv (Skip if already installed)

**Mac / Linux:**
```bash
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh

```

**Windows (PowerShell):**

```powershell
powershell -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"

```

*(Note: You may need to restart your terminal or run `source $HOME/.cargo/env` after installation.)*

### Step 2: Initialize Environment

Run the following command in the project root directory:

```bash
uv sync

```

*This will automatically create a virtual environment and install Python 3.14+, PyTorch, and all required dependencies.*

---



##  2. Project Structure

```text
shopee_unsupervised_hashing/
├── data/                      # Data directory (ignored in git)
│   ├── raw/                   # Raw images and train.csv
│   └── processed/             # Filtered/sampled mini datasets
├── figures/                   # Auto-generated visualization plots
├── notebooks/                 
│   └── kaggle/                # Original full-scale Kaggle experiment
├── src/                       # Refactored modular source code
│   ├── __init__.py
│   ├── config.py              # Global paths, seeds, and hyperparameters
│   ├── data_sampler.py        # Dataset sampling and preparation
│   ├── features_baseline.py   # HSV and HOG feature extraction
│   ├── model.py               # Contrastive Hashing Network & Advanced Loss
│   ├── train.py               # Heavy augmentations & training loop
│   ├── clustering.py          # K-Means, Agglomerative, ARI & Silhouette evaluation
│   └── visualization.py       # Manifold unrolling & semantic inspection plotting
├── generate_mock_data.py      # Utility to generate fake data for local debugging
├── main.py                    # Pipeline execution entry point
└── pyproject.toml             # uv dependencies and project metadata

```

**Important Note**: Local Debugging vs. Full Training

Please be aware that there are **two different versions** of the codebase in this repository:

1. **The Kaggle Notebook (`notebooks/kaggle/`)**: This is the original, full-scale experimental code designed to run on Kaggle GPUs with the complete dataset (3,500+ classes, 11,000+ images used).
2. **The Modular Python Scripts (`src/` and `main.py`)**: The current version of the `.py` files has been specifically modified and optimized for **fast local debugging** on personal machines (e.g., MacBooks) using a tiny mock dataset.

If you want to run the full-scale training using the modular `.py` scripts, **you must revert/modify the following files**:

* **`src/config.py`**: Change `NUM_GROUPS_TO_SAMPLE` from `4` (mock testing) back to `3500` (or your target size).
* **`main.py`**: In `[Module 3]`, change `num_epochs=2` back to `num_epochs=20`.
* *(Note: Adaptive logic has been built into `train.py` and `visualization.py` to automatically scale `batch_size` and grid sizes down if the dataset is small, preventing crashes during local tests).*




##  3. Data Preparation

You have two options for running the pipeline:

### Option A: Local Debugging (Zero-Storage Mock Data)

If you just want to verify the pipeline logic without downloading gigabytes of images, run the mock data generator. It will create a fake `train.csv` and a few dozen noisy RGB images in `data/raw/`.

```bash
uv run generate_mock_data.py
uv run main.py

```

### Option B: Full Real-World Dataset (Shopee)

To train the actual model, you need the [Shopee - Price Match Guarantee dataset from Kaggle](https://www.kaggle.com/c/shopee-product-matching/data).

1. Download the dataset.
2. Place `train.csv` inside the `data/raw/` directory.
3. Place all training images inside the `data/raw/train_images/` directory.
4. Update `config.py` and `main.py` as mentioned in the *Important Note* above.
5. Run `uv run main.py`.

##  4. Pipeline Overview

1. **Data Sampling**: Creates a class-balanced subset of the massive e-commerce dataset to maintain computational feasibility.
2. **Baseline Features**: Extracts traditional CV representations:
* *Color*: 3D HSV Histograms.
* *Shape/Packaging*: HOG (Histogram of Oriented Gradients) on grayscaled images.


3. **Deep Contrastive Hashing**: Trains a ResNet18 backbone using heavy self-supervised augmentations (SimCLR style), InfoNCE loss with temperature penalty, Quantization loss, and Bit Balance loss to force compact, binary-like semantic vectors.
4. **Algorithm Showdown**: Evaluates KMeans and Agglomerative clustering using Silhouette Score (internal tightness) and Adjusted Rand Index (ARI) against ground truth labels.
5. **Manifold Unrolling**: Projects the high-dimensional hashing space into 2D using PCA + t-SNE, MDS, Isomap, Hessian LLE, and LTSA to visualize semantic boundaries and perform cluster image sampling.

##  5. Results & Artifacts

All generated plots and evaluation tables are automatically saved to the `figures/` directory upon a successful run, including:

* Intra-class variations and noise visualizations.
* Baseline feature edge-maps and histograms.
* Contrastive training loss curves.
* Clustering performance comparison charts.
* High-dimensional Manifold projections (t-SNE comparison).
* Semantic inspection grids for clusters.

