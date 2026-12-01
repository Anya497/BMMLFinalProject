"""Small device helpers."""

import functools

import torch


@functools.cache
def amp_dtype() -> torch.dtype:
    """bf16 on Ampere+ (RTX 30xx/40xx, A100), fp16 on older GPUs (T4, P100: Kaggle/Colab) where bf16 is emulated."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16
