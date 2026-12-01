"""Distributional rewards r_D(x; p, q) = -dD/dp evaluated on a rollout batch (section 1 of the project doc).

Every reward here maps features z = phi(x) of a batch, shape (B, D), to per-sample rewards (B,).
Feature extraction is separate: wrap with FeatureReward(phi, reward) to get x -> r. phi runs under no_grad,
GRPO is zeroth order and does not need grad_x r.

- MMDReward: unbiased U-statistic  r_i = mean_j k(z_i, y_j) - 1/(B-1) sum_{j != i} k(z_i, z_j)
  (attraction to reference set y ~ q, repulsion within the batch, which is the batch estimate of p).
- EnergyReward: the MMD reward with k(z, z') = -||z - z'||, no bandwidth.
- DiscriminatorReward: static logit s_psi(z) ~ log q(z) / p_ref(z) (one-shot DRL), or JS / chi^2 variants.
"""

from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _subsample(ref: torch.Tensor, m: int | None, generator=None) -> torch.Tensor:
    if m is None or m >= ref.shape[0]:
        return ref
    idx = torch.randperm(ref.shape[0], generator=generator, device="cpu")[:m]
    return ref[idx.to(ref.device)]


def median_pairwise_distance(z: torch.Tensor, max_n: int = 4000) -> float:
    z = _subsample(z, max_n)
    d = torch.cdist(z, z)
    return d[torch.triu(torch.ones_like(d, dtype=torch.bool), diagonal=1)].median().item()


class MMDReward:
    """RBF-kernel MMD^2 reward, kernel k(z, z') = mean_s exp(-||z - z'||^2 / (2 (s h)^2)).

    ref_feats: reference features y ~ q (all of them, e.g. 50k cached train DINOv2 features).
    n_ref: size of the random reference subsample drawn on every call (M in the doc); None = use all.
    bandwidth: h; None = median pairwise distance of the reference set. scales: multipliers s (multi-kernel).
    """

    def __init__(self, ref_feats: torch.Tensor, n_ref: int | None = 5000, bandwidth: float | None = None,
                 scales: Sequence[float] = (0.5, 1.0, 2.0), seed: int = 0):
        self.ref = ref_feats
        self.n_ref = n_ref
        self.h = bandwidth if bandwidth is not None else median_pairwise_distance(ref_feats)
        self.scales = tuple(scales)
        self.gen = torch.Generator().manual_seed(seed)

    def kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d2 = torch.cdist(a, b).pow(2)
        return torch.stack([torch.exp(-d2 / (2 * (s * self.h) ** 2)) for s in self.scales]).mean(0)

    @torch.no_grad()
    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float()
        y = _subsample(self.ref, self.n_ref, self.gen).to(z.device, torch.float32)
        attraction = self.kernel(z, y).mean(1)
        kzz = self.kernel(z, z)
        repulsion = (kzz.sum(1) - kzz.diagonal()) / (z.shape[0] - 1)
        return attraction - repulsion


class EnergyReward:
    """Energy distance reward r_i = 1/(B-1) sum_{j != i} ||z_i - z_j|| - mean_j ||z_i - y_j||."""

    def __init__(self, ref_feats: torch.Tensor, n_ref: int | None = 5000, seed: int = 0):
        self.ref = ref_feats
        self.n_ref = n_ref
        self.gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float()
        y = _subsample(self.ref, self.n_ref, self.gen).to(z.device, torch.float32)
        dzz = torch.cdist(z, z)
        return dzz.sum(1) / (z.shape[0] - 1) - torch.cdist(z, y).mean(1)


class Discriminator(nn.Module):
    """MLP logit s_psi(z); at the BCE optimum s = log q(z) / p(z) with q = positives (data), p = negatives."""

    def __init__(self, dim: int, hidden: int = 512, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers, d = [], dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net((z - self.mu) / self.sd).squeeze(-1)


def train_discriminator(pos: torch.Tensor, neg: torch.Tensor, val_frac: float = 0.1, epochs: int = 50,
                        bs: int = 512, lr: float = 1e-3, wd: float = 1e-4, device: str = "cuda", seed: int = 0,
                        **disc_kwargs) -> tuple[Discriminator, dict]:
    """Balanced BCE training of s_psi on features: pos ~ q (data, label 1), neg ~ p_ref (label 0).

    Returns the model with the best validation BCE and a dict of validation stats.
    """
    g = torch.Generator().manual_seed(seed)
    n = min(pos.shape[0], neg.shape[0])  # balanced classes, so the logit has no prior offset
    pos = pos[torch.randperm(pos.shape[0], generator=g)[:n]].float()
    neg = neg[torch.randperm(neg.shape[0], generator=g)[:n]].float()
    n_val = int(n * val_frac)
    x_tr = torch.cat([pos[n_val:], neg[n_val:]]).to(device)
    y_tr = torch.cat([torch.ones(n - n_val), torch.zeros(n - n_val)]).to(device)
    x_va = torch.cat([pos[:n_val], neg[:n_val]]).to(device)
    y_va = torch.cat([torch.ones(n_val), torch.zeros(n_val)]).to(device)

    torch.manual_seed(seed)
    disc = Discriminator(pos.shape[1], **disc_kwargs).to(device)
    disc.mu.copy_(x_tr.mean(0))
    disc.sd.copy_(x_tr.std(0) + 1e-6)
    opt = torch.optim.AdamW(disc.parameters(), lr=lr, weight_decay=wd)
    best, best_state, hist = float("inf"), None, []
    for ep in range(epochs):
        disc.train()
        perm = torch.randperm(x_tr.shape[0], device=device)
        for i in range(0, x_tr.shape[0], bs):
            b = perm[i : i + bs]
            loss = F.binary_cross_entropy_with_logits(disc(x_tr[b]), y_tr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        disc.eval()
        with torch.no_grad():
            logit = disc(x_va)
            vl = F.binary_cross_entropy_with_logits(logit, y_va).item()
            acc = ((logit > 0).float() == y_va).float().mean().item()
        hist.append(dict(epoch=ep, val_bce=vl, val_acc=acc))
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in disc.state_dict().items()}
    disc.load_state_dict(best_state)
    disc.eval().requires_grad_(False)
    best_ep = min(hist, key=lambda h: h["val_bce"])
    return disc, dict(best=best_ep, history=hist)


class DiscriminatorReward:
    """One-shot DRL reward from a frozen discriminator logit s = log D / (1 - D).

    kind: 'rkl' -> s (reverse KL, DRL paper), 'js' -> -log(1 - D) = softplus(s), 'chi2' -> 1 - exp(-s).
    clip: optional symmetric clamp of the logit (keeps a few out-of-distribution samples from dominating).
    """

    def __init__(self, disc: Discriminator, kind: str = "rkl", clip: float | None = None):
        self.disc, self.kind, self.clip = disc, kind, clip

    @torch.no_grad()
    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        s = self.disc(z.float())
        if self.clip is not None:
            s = s.clamp(-self.clip, self.clip)
        if self.kind == "rkl":
            return s
        if self.kind == "js":
            return F.softplus(s)
        if self.kind == "chi2":
            return 1 - torch.exp(-s)
        raise ValueError(self.kind)


class FeatureReward:
    """x (model space) -> phi(x) -> reward. phi is any callable, e.g. identity on toy data or DINOv2 on images."""

    def __init__(self, phi: Callable[[torch.Tensor], torch.Tensor], reward: Callable[[torch.Tensor], torch.Tensor]):
        self.phi, self.reward = phi, reward

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.reward(self.phi(x))


def load_discriminator(path, device: str = "cuda") -> Discriminator:
    """Load a discriminator saved by scripts/train_discriminator.py."""
    ck = torch.load(path, map_location=device, weights_only=False)
    disc = Discriminator(**ck["config"]).to(device)
    disc.load_state_dict(ck["state"])
    return disc.eval().requires_grad_(False)


def make_cifar_reward(kind: str, device: str = "cuda", disc_path=None, cache_dir="cache", **kwargs) -> FeatureReward:
    """x in [-1, 1] (B, 3, 32, 32) -> reward (B,) on DINOv2-S features.

    kind='drl': static discriminator logit (needs disc_path, e.g. checkpoints/disc/base20k.pt);
    kind='mmd' / 'energy': online batch rewards against cached train DINOv2 features.
    Extra kwargs go to the reward class (e.g. n_ref, scales, clip, kind for DiscriminatorReward via drl_kind).
    """
    from pathlib import Path

    from drlft.data import to_uint8
    from drlft.features import DinoFeatures

    dino = DinoFeatures().to(device)
    phi = lambda x: dino(to_uint8(x))  # noqa: E731
    if kind == "drl":
        return FeatureReward(phi, DiscriminatorReward(load_discriminator(disc_path, device), kind=kwargs.pop("drl_kind", "rkl"), **kwargs))
    ref = torch.load(Path(cache_dir) / "cifar10_train_dino.pt").to(device)
    if kind == "mmd":
        return FeatureReward(phi, MMDReward(ref, **kwargs))
    if kind == "energy":
        return FeatureReward(phi, EnergyReward(ref, **kwargs))
    raise ValueError(kind)
