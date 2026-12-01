"""Frozen feature extractors. All take uint8 images (N, 3, H, W) on any device and return float32 features.

- Inception-v3 pool3 (2048-d), torch-fidelity's TF-compatible port: for FID and Precision/Recall.
- DINOv2-S/14 CLS token (384-d) at 224x224: reward features phi(x) and FD_DINO.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from drlft.utils import amp_dtype

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InceptionFeatures(nn.Module):
    dim = 2048

    def __init__(self):
        super().__init__()
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

        self.net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        assert x_uint8.dtype == torch.uint8
        return self.net(x_uint8)[0].float()


class DinoFeatures(nn.Module):
    dim = 384

    def __init__(self, size: int = 224):
        super().__init__()
        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval().requires_grad_(False)
        self.size = size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        assert x_uint8.dtype == torch.uint8
        x = x_uint8.float() / 255.0
        x = F.interpolate(x, size=self.size, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=x.is_cuda):
            return self.net(x).float()


def make_extractor(name: str) -> nn.Module:
    return {"inception": InceptionFeatures, "dino": DinoFeatures}[name]()


@torch.no_grad()
def extract(extractor: nn.Module, images_uint8: torch.Tensor, bs: int = 500, device: str = "cuda") -> torch.Tensor:
    """Batched feature extraction, returns features on CPU."""
    out = [extractor(images_uint8[i : i + bs].to(device)).cpu() for i in range(0, images_uint8.shape[0], bs)]
    return torch.cat(out)
