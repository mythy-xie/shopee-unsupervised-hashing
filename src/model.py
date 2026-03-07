import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from typing import Tuple


class ContrastiveHashingNet(nn.Module):
    """ResNet backbone with a hashing head producing continuous values approaching {-1, 1}."""

    def __init__(self, hash_bits: int = 64) -> None:
        super().__init__()

        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        num_features: int = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.hashing_head = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, hash_bits),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.hashing_head(features)


def advanced_hashing_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> Tuple[
    torch.Tensor, torch.Tensor]:
    """Advanced InfoNCE + Quantization + Bit Balance Loss."""
    batch_size: int = z1.size(0)

    z1_norm = F.normalize(z1, dim=1)
    z2_norm = F.normalize(z2, dim=1)

    labels = torch.arange(batch_size, device=z1.device)
    sim_matrix = torch.matmul(z1_norm, z2_norm.T) / temperature
    loss_contrastive = F.cross_entropy(sim_matrix, labels)

    loss_quantization = torch.mean((torch.abs(z1) - 1.0) ** 2) + torch.mean((torch.abs(z2) - 1.0) ** 2)

    mean_z = torch.mean(torch.cat([z1, z2], dim=0), dim=0)
    loss_balance = torch.mean(mean_z ** 2)

    total_loss = loss_contrastive + 0.1 * loss_quantization + 0.5 * loss_balance
    return total_loss, loss_contrastive