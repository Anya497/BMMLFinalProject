"""Velocity networks. Convention everywhere: net(t, x) with t in [0, 1], t=0 noise, t=1 data."""

import torch.nn as nn

CIFAR_UNET = dict(
    dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
    num_heads=4, num_head_channels=64, attention_resolutions="16", dropout=0.1,
)


def make_cifar_unet(**overrides) -> nn.Module:
    """torchcfm CIFAR-10 UNet (~35.7M params), same config as torchcfm's examples/images/cifar10."""
    from torchcfm.models.unet.unet import UNetModelWrapper

    return UNetModelWrapper(**{**CIFAR_UNET, **overrides})


def load_cifar_ema(path, device: str = "cuda") -> nn.Module:
    """Load EMA weights saved by scripts/train_fm.py (ema_XXXXXXX.pt or last.pt)."""
    import torch

    st = torch.load(path, map_location=device, weights_only=False)
    net = make_cifar_unet().to(device)
    net.load_state_dict(st["ema"])
    return net.eval().requires_grad_(False)
