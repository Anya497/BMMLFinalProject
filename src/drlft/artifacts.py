"""Filesystem artifacts required by CIFAR training/evaluation runs.

The training and runner scripts share these paths so the MMD/Energy runner and the single-run
runner cannot drift on which files must exist before a job starts.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

CIFAR_CACHE_DINO = Path("cache/cifar10_train_dino.pt")
CIFAR_CACHE_INCEPTION_REF = Path("cache/cifar10_train_inception_ref.pt")


def cifar_run_artifacts(base, disc=None, rewards: str | Sequence[str] = ("drl",),
                        drl_mode: str = "static", eval: bool = True) -> list[Path]:
    """Files needed to train/evaluate CIFAR GRPO for the given rewards.

    The discriminator is required for a static DRL reward. An online DRL discriminator is trained
    during GRPO, so a checkpoint is only an optional warm start; pass it when available. MMD/Energy
    use the cached DINOv2 train features. Evaluation additionally needs the Inception reference file,
    so pass ``eval=False`` for a train-only run.
    """
    if isinstance(rewards, str):
        rewards = (rewards,)
    if drl_mode not in {"static", "online"}:
        raise ValueError(f"unknown drl_mode: {drl_mode!r}")
    files = [Path(base), CIFAR_CACHE_DINO]
    if eval:
        files.append(CIFAR_CACHE_INCEPTION_REF)
    if "drl" in set(rewards):
        if drl_mode == "static":
            if disc is None:
                raise ValueError("disc is required for static drl")
            files.append(Path(disc))
        elif disc is not None:  # online: optional warm-start checkpoint
            files.append(Path(disc))
    return files
