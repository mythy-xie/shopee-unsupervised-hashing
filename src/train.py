import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from src import config
from src.model import ContrastiveHashingNet, advanced_hashing_loss
from typing import Tuple


class ContrastiveShopeeDataset(Dataset):
    def __init__(self, image_paths: list[str], img_size: int = 128) -> None:
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.5),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if (img := Image.open(self.image_paths[idx]).convert('RGB')) is None:
            raise ValueError(f"Failed to load image at {self.image_paths[idx]}")
        return self.transform(img), self.transform(img)


class InferenceDataset(Dataset):
    def __init__(self, image_paths: list[str], img_size: int = 128) -> None:
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img)


def train_hashing_model(df: pd.DataFrame, num_epochs: int = 20) -> tuple[ContrastiveHashingNet, list[float]]:
    """Trains the contrastive hashing model and returns the model & loss history."""
    img_paths: list[str] = df['image_path'].tolist()

    # below for local debugging, should be replaced with the commented-out part
    safe_batch_size = max(2, min(128, len(img_paths) // 2))
    train_loader = DataLoader(
        ContrastiveShopeeDataset(img_paths),
        batch_size=safe_batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )
    # train_loader = DataLoader(
    #     ContrastiveShopeeDataset(img_paths), batch_size=128, shuffle=True, num_workers=0, drop_last=True
    # )

    model = ContrastiveHashingNet(hash_bits=64).to(config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    loss_history: list[float] = []
    print(f"Starting Advanced Training on {config.DEVICE} for {num_epochs} epochs...")
    model.train()

    for epoch in range(num_epochs):
        epoch_loss: float = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

        for view_1, view_2 in loop:
            view_1, view_2 = view_1.to(config.DEVICE), view_2.to(config.DEVICE)

            optimizer.zero_grad()
            z1: torch.Tensor = model(view_1)
            z2: torch.Tensor = model(view_2)

            loss, _ = advanced_hashing_loss(z1, z2)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.6f}")

        scheduler.step()
        avg_loss: float = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

    return model, loss_history


def extract_deep_features(model: ContrastiveHashingNet, df: pd.DataFrame) -> np.ndarray:
    """Extracts the final deep representations using the trained model."""
    print("Extracting Deep Hashing Features...")
    img_paths: list[str] = df['image_path'].tolist()
    inference_loader = DataLoader(InferenceDataset(img_paths), batch_size=128, shuffle=False, num_workers=0)

    model.eval()
    deep_features_list: list[np.ndarray] = []

    with torch.no_grad():
        for imgs in tqdm(inference_loader, desc="Inference"):
            z: torch.Tensor = model(imgs.to(config.DEVICE))
            deep_features_list.append(z.cpu().numpy())

    X_deep: np.ndarray = np.vstack(deep_features_list)
    print(f"Deep Feature Matrix Shape: {X_deep.shape}")
    return X_deep