"""2D toy setup: datasets, small velocity MLP, FM training and exact sample-based metrics.

Same conventions as CIFAR (t=0 noise, t=1 data, net(t, x)), so sde.py / rewards.py are reused unchanged.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from drlft.fm import fm_loss

# ---------------------------------------------------------------- datasets


def sample_gmm8(n: int, radius: float = 2.0, std: float = 0.15, generator=None) -> torch.Tensor:
    """8 Gaussians on a circle."""
    k = torch.randint(0, 8, (n,), generator=generator)
    ang = k.float() * (2 * math.pi / 8)
    centers = radius * torch.stack([ang.cos(), ang.sin()], 1)
    return centers + std * torch.randn(n, 2, generator=generator)


def sample_checkerboard(n: int, generator=None) -> torch.Tensor:
    """4x4 checkerboard on [-2, 2]^2, 8 filled cells."""
    x1 = torch.rand(n, generator=generator) * 4 - 2
    x2_ = torch.rand(n, generator=generator) - torch.randint(0, 2, (n,), generator=generator).float() * 2
    x2 = x2_ + (torch.floor(x1) % 2)
    return torch.stack([x1, x2], 1) * 1.0


def sample_moons(n: int, noise: float = 0.08, generator=None) -> torch.Tensor:
    """Two interleaving half circles, rescaled to roughly [-2, 2]."""
    n1 = n // 2
    t1 = torch.rand(n1, generator=generator) * math.pi
    t2 = torch.rand(n - n1, generator=generator) * math.pi
    a = torch.stack([t1.cos(), t1.sin()], 1)
    b = torch.stack([1 - t2.cos(), 0.5 - t2.sin()], 1)
    x = torch.cat([a, b]) + noise * torch.randn(n, 2, generator=generator)
    x = (x - torch.tensor([0.5, 0.25])) * 1.6
    return x[torch.randperm(n, generator=generator)]


DATASETS = {"gmm8": sample_gmm8, "checkerboard": sample_checkerboard, "moons": sample_moons}


# ---------------------------------------------------------------- model


class ToyVelocityNet(nn.Module):
    """MLP v(t, x) with sinusoidal time features."""

    def __init__(self, dim: int = 2, hidden: int = 256, depth: int = 4, t_freqs: int = 16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000), t_freqs)))
        layers, d = [], dim + 2 * t_freqs
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        tf = t.view(-1, 1).to(x.dtype) * self.freqs
        return self.net(torch.cat([x, tf.sin(), tf.cos()], 1))


def train_toy_fm(sampler, steps: int, bs: int = 512, lr: float = 1e-3, device: str = "cpu", seed: int = 0,
                 save_at: tuple[int, ...] = (), **net_kwargs):
    """Train a toy FM model. Returns (net, {step: state_dict} snapshots at save_at, loss history)."""
    torch.manual_seed(seed)
    net = ToyVelocityNet(**net_kwargs).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    snaps, losses = {}, []
    for s in range(1, steps + 1):
        loss = fm_loss(net, sampler(bs).to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if s in save_at:
            snaps[s] = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return net, snaps, losses


@torch.no_grad()
def sample_ode(net, n: int, steps: int = 100, device: str = "cpu", generator=None) -> torch.Tensor:
    x = torch.randn(n, 2, generator=generator).to(device)
    ts = torch.linspace(0, 1, steps + 1, device=device)
    for k in range(steps):
        x = x + net(ts[k].expand(n), x) * (ts[k + 1] - ts[k])
    return x


# ---------------------------------------------------------------- metrics


def w2(x: torch.Tensor, y: torch.Tensor) -> float:
    """Exact W2 between two equal-weight empirical measures (POT network simplex)."""
    import ot

    a = np.full(x.shape[0], 1 / x.shape[0])
    b = np.full(y.shape[0], 1 / y.shape[0])
    m = ot.dist(x.double().cpu().numpy(), y.double().cpu().numpy())  # squared Euclidean
    return float(np.sqrt(ot.emd2(a, b, m, numItermax=10**7)))


def mmd2(x: torch.Tensor, y: torch.Tensor, bandwidths=(0.1, 0.2, 0.5, 1.0, 2.0)) -> float:
    """Unbiased multi-bandwidth RBF MMD^2 (fixed bandwidths, so comparable across runs)."""
    x, y = x.double(), y.double()
    out = 0.0
    for h in bandwidths:
        k = lambda a, b: torch.exp(-torch.cdist(a, b).pow(2) / (2 * h * h))  # noqa: E731
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        n, m = x.shape[0], y.shape[0]
        out += ((kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1)) + (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
                - 2 * kxy.mean()).item()
    return out / len(bandwidths)
