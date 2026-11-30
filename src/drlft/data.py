"""CIFAR-10 loading from the .npy arrays produced by scripts/prepare_cifar10.py."""

from pathlib import Path

import numpy as np
import torch


def load_cifar10(split: str = "train", root: str | Path = "data/cifar10", device: str = "cpu") -> torch.Tensor:
    """Return uint8 tensor (N, 3, 32, 32)."""
    x = np.load(Path(root) / f"{split}_x.npy")
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)


def to_model_range(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float [-1, 1]."""
    return x_uint8.float() / 127.5 - 1.0


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """float [-1, 1] -> uint8 [0, 255]."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
