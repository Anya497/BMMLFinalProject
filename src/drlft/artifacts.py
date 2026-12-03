"""Filesystem artifacts required by CIFAR training/evaluation runs.

The training and runner scripts share these paths so the MMD/Energy runner and the single-run
runner cannot drift on which files must exist before a job starts.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

CIFAR_CACHE_DINO = Path("cache/cifar10_train_dino.pt")
CIFAR_CACHE_INCEPTION_REF = Path("cache/cifar10_train_inception_ref.pt")


def cifar_run_artifacts(base, disc=None, rewards: str | Sequence[str] = ("drl",)) -> list[Path]:
    """Files needed to train/evaluate CIFAR GRPO for the given rewards.

    The discriminator is required only for the DRL reward; MMD/Energy use the cached DINOv2
    train features. Evaluation always needs the Inception reference file.
    """
    if isinstance(rewards, str):
        rewards = (rewards,)
    files = [Path(base), CIFAR_CACHE_DINO, CIFAR_CACHE_INCEPTION_REF]
    if "drl" in set(rewards):
        if disc is None:
            raise ValueError("disc is required for the drl reward")
        files.append(Path(disc))
    return files
