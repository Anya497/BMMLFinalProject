"""Distributional rewards r_D(x; p, q) = -dD/dp evaluated on a rollout batch (section 1 of the project doc).

Every reward here maps features z = phi(x) of a batch, shape (B, D), to per-sample rewards (B,).
Feature extraction is separate: wrap with FeatureReward(phi, reward) to get x -> r. phi runs under no_grad,
GRPO is zeroth order and does not need grad_x r.

- MMDReward: unbiased U-statistic  r_i = mean_j k(z_i, y_j) - 1/(B-1) sum_{j != i} k(z_i, z_j)
  (attraction to reference set y ~ q, repulsion within the batch, which is the batch estimate of p).
  The kernel is selectable: RBF (default, light Gaussian tails), IMQ / RQ (polynomial tails), or
  Laplacian / Matern nu=1/2, 3/2, 5/2 (slower exponential tails); see ``RadialKernel``.
- EnergyReward: the MMD reward with k(z, z') = -||z - z'||, no bandwidth.
- DiscriminatorReward: static logit s_psi(z) ~ log q(z) / p_ref(z) (one-shot DRL), or JS / nonsat / chi^2 variants.
- OnlineDiscriminatorReward: the same discriminator, but its MLP is updated during GRPO on real vs current
  policy features, with a non-saturating GAN reward by default. DINOv2 stays frozen.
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


MMD_KERNELS = ("rbf", "imq", "rq", "laplacian", "matern12", "matern32", "matern52")


class RadialKernel:
    """Multi-scale radial kernel used by ``MMDReward``.

    Every variant is normalized to ``k(x, x) = 1`` and shares the multi-scale rule ``L = s * length``
    for each multiplier ``s`` in ``scales``; the result is the mean kernel over scales. Distance is the
    Euclidean norm except for ``laplacian``, which uses the pairwise ``p``-norm.

    kind:
      rbf       ``exp(-d^2 / (2 L^2))`` -- Gaussian, light tails (the historical default).
      imq       ``(1 + d^2 / (2 L^2))^(-beta)`` -- inverse multiquadric, polynomial tails.
      rq        ``(1 + d^2 / (2 alpha L^2))^(-alpha)`` -- rational quadratic, a scale mixture of RBFs.
      laplacian ``exp(-d_p / L)`` -- ``p=2`` is the Matérn nu=1/2 kernel; ``p=1`` is the L1 version.
      matern12  ``exp(-r)`` with ``r = d / L``.
      matern32  ``(1 + sqrt(3) r) exp(-sqrt(3) r)``.
      matern52  ``(1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)``.

    IMQ/RQ keep polynomial reward signal for far samples (beta/alpha smaller = heavier tails);
    Laplacian/Matérn decay slower than RBF, so MMD reacts more to sharp or high-frequency structure.
    """

    def __init__(self, kind: str = "rbf", length: float = 1.0,
                 scales: Sequence[float] = (0.5, 1.0, 2.0),
                 beta: float = 0.5, alpha: float = 1.0, p: int = 2):
        if kind not in MMD_KERNELS:
            raise ValueError(f"unknown MMD kernel: {kind!r}; choose from {MMD_KERNELS}")
        if length <= 0:
            raise ValueError("kernel length must be > 0")
        scales = tuple(float(s) for s in scales)
        if not scales or any(s <= 0 for s in scales):
            raise ValueError("scales must be a non-empty sequence of positive numbers")
        if beta <= 0:
            raise ValueError("beta must be > 0")
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        if p not in (1, 2):
            raise ValueError("laplacian p must be 1 or 2")
        self.kind, self.length, self.scales = kind, float(length), scales
        self.beta, self.alpha, self.p = float(beta), float(alpha), p

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = torch.cdist(a, b, p=float(self.p)) if self.kind == "laplacian" else torch.cdist(a, b)
        out = []
        for s in self.scales:
            L = s * self.length
            if self.kind == "rbf":
                k = torch.exp(-d.pow(2) / (2 * L**2))
            elif self.kind == "imq":
                k = (1 + d.pow(2) / (2 * L**2)).pow(-self.beta)
            elif self.kind == "rq":
                k = (1 + d.pow(2) / (2 * self.alpha * L**2)).pow(-self.alpha)
            elif self.kind in ("laplacian", "matern12"):
                k = torch.exp(-d / L)
            elif self.kind == "matern32":
                r = 3**0.5 * d / L
                k = (1 + r) * torch.exp(-r)
            else:  # matern52
                r = 5**0.5 * d / L
                k = (1 + r + r.pow(2) / 3) * torch.exp(-r)
            out.append(k)
        return torch.stack(out).mean(0)


class MMDReward:
    """MMD^2 reward with a selectable, multi-scale radial kernel (see ``RadialKernel``).

    ref_feats: reference features y ~ q (all of them, e.g. 50k cached train DINOv2 features).
    n_ref: size of the random reference subsample drawn on every call (M in the doc); None = use all.
    bandwidth: h; None = median pairwise distance of the reference set. scales: multipliers s (multi-kernel).
    kernel/kernel_beta/kernel_alpha/kernel_p: kernel variant and its shape/norm parameters (see
    ``RadialKernel``). The defaults reproduce the historical RBF multi-kernel reward.
    """

    def __init__(self, ref_feats: torch.Tensor, n_ref: int | None = 5000, bandwidth: float | None = None,
                 scales: Sequence[float] = (0.5, 1.0, 2.0), seed: int = 0,
                 kernel: str = "rbf", kernel_beta: float = 0.5, kernel_alpha: float = 1.0,
                 kernel_p: int = 2):
        self.ref = ref_feats
        self.n_ref = n_ref
        self.h = bandwidth if bandwidth is not None else median_pairwise_distance(ref_feats)
        self.scales = tuple(scales)
        self.gen = torch.Generator().manual_seed(seed)
        self.kind = kernel
        self.kernel_fn = RadialKernel(kernel, self.h, scales, beta=kernel_beta, alpha=kernel_alpha,
                                      p=kernel_p)

    def kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.kernel_fn(a, b)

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
    """DRL reward from a discriminator logit s = log D / (1 - D).

    kind: 'rkl' -> s (reverse KL, DRL paper), 'js' -> -log(1 - D) = softplus(s),
          'nonsat' -> log(D) = -softplus(-s) (non-saturating GAN), 'chi2' -> 1 - exp(-s).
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
        if self.kind == "nonsat":
            return -F.softplus(-s)
        if self.kind == "chi2":
            return 1 - torch.exp(-s)
        raise ValueError(self.kind)


class OnlineDiscriminatorReward:
    """DRL reward with a discriminator that keeps learning during GRPO.

    The reward is the same logit transform as ``DiscriminatorReward`` (default ``nonsat``:
    ``log D = -softplus(-s)``). Between rollouts the small discriminator MLP is updated with BCE on
    positives (real features) and negatives (features of the current policy, optionally mixed with a
    replay buffer of older fakes). DINOv2 / the feature map are not updated.

    Ordering: ``__call__`` scores the batch with the current discriminator, then ``update`` trains it
    on that same batch. The reward therefore has a one-step lag: a rollout is scored by the
    discriminator trained on the previous rollouts, and the next rollout sees the update. This is the
    usual simultaneous GAN ordering and avoids rewarding a discriminator that was just fit to the
    very samples being scored.
    """

    def __init__(self, disc: Discriminator, real_feats: torch.Tensor, kind: str = "nonsat",
                 clip: float | None = None, lr: float = 1e-4, steps: int = 1, bs: int = 256,
                 replay_batches: int = 4, weight_decay: float = 1e-4, max_grad_norm: float | None = 1.0,
                 seed: int = 0):
        self.disc = disc.requires_grad_(True)  # online reward is responsible for training it
        self.device = next(self.disc.parameters()).device
        self.real = real_feats.float().to(self.device)
        self.kind = kind
        self.clip = clip
        self.steps = int(steps)
        self.bs = int(bs)
        self.replay_batches = int(replay_batches)
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.bs < 2:
            raise ValueError("bs must be >= 2")
        if self.replay_batches < 0:
            raise ValueError("replay_batches must be >= 0")
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.gen = torch.Generator().manual_seed(seed)
        self.opt = torch.optim.AdamW(self.disc.parameters(), lr=lr, weight_decay=weight_decay)
        self.replay: torch.Tensor | None = None
        self.last_stats: dict[str, float] = {}

    @torch.no_grad()
    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        self.disc.eval()
        return DiscriminatorReward(self.disc, kind=self.kind, clip=self.clip)(z)

    def _real_batch(self, n: int) -> torch.Tensor:
        idx = torch.randint(self.real.shape[0], (n,), generator=self.gen)
        return self.real[idx.to(self.device)]

    def update(self, z_fake: torch.Tensor) -> None:
        """One or more BCE steps on real features vs the given fake features (+ replay)."""
        z_fake = z_fake.detach().float().to(self.device)
        pool = z_fake if self.replay is None else torch.cat([self.replay.to(self.device), z_fake])
        n = min(self.bs, pool.shape[0], self.real.shape[0])
        if n < 2:
            return
        self.disc.train()
        losses, accs = [], []
        # enable_grad lets this run inside the rollout's no_grad block without tracking the policy.
        with torch.enable_grad():
            for _ in range(self.steps):
                real = self._real_batch(n)
                idx = torch.randint(pool.shape[0], (n,), generator=self.gen).to(pool.device)
                fake = pool[idx]
                x = torch.cat([real, fake])
                y = torch.cat([torch.ones(n, device=x.device), torch.zeros(n, device=x.device)])
                logit = self.disc(x)
                loss = F.binary_cross_entropy_with_logits(logit, y)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.disc.parameters(), self.max_grad_norm)
                self.opt.step()
                losses.append(loss.item())
                accs.append(((logit.detach() > 0).float() == y).float().mean().item())
        self.disc.eval()
        if self.replay_batches > 0:
            self.replay = z_fake if self.replay is None else torch.cat([self.replay.to(self.device), z_fake])
            max_n = self.replay_batches * z_fake.shape[0]
            if self.replay.shape[0] > max_n:
                self.replay = self.replay[-max_n:]
        self.last_stats = {"disc_loss": sum(losses) / len(losses), "disc_acc": sum(accs) / len(accs)}


class FeatureReward:
    """x (model space) -> phi(x) -> reward. phi is any callable, e.g. identity on toy data or DINOv2 on images."""

    def __init__(self, phi: Callable[[torch.Tensor], torch.Tensor], reward: Callable[[torch.Tensor], torch.Tensor]):
        self.phi, self.reward = phi, reward

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.reward(self.phi(x))


class OnlineFeatureReward(FeatureReward):
    """x -> phi(x) -> reward with the current discriminator, then update the discriminator on the batch."""

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        z = self.phi(x)
        r = self.reward(z)
        self.reward.update(z)
        return r


def load_discriminator(path, device: str = "cuda") -> Discriminator:
    """Load a discriminator saved by scripts/train_discriminator.py."""
    ck = torch.load(path, map_location=device, weights_only=False)
    disc = Discriminator(**ck["config"]).to(device)
    disc.load_state_dict(ck["state"])
    disc.config = ck["config"]
    return disc.eval().requires_grad_(False)


def make_cifar_reward(kind: str, device: str = "cuda", disc_path=None, cache_dir="cache",
                      online: bool = False, drl_kind: str | None = None, clip: float | None = None,
                      disc_lr: float = 1e-4, disc_steps: int = 1, disc_bs: int = 256,
                      disc_replay: int = 4, disc_weight_decay: float = 1e-4,
                      disc_hidden: int = 512, disc_depth: int = 3, disc_dropout: float = 0.1,
                      seed: int = 0, **kwargs) -> FeatureReward:
    """x in [-1, 1] (B, 3, 32, 32) -> reward (B,) on DINOv2-S features.

    kind='drl': discriminator reward. ``online=False`` (default) is the old static one-shot discriminator;
    ``online=True`` trains the discriminator MLP during GRPO on real vs current-policy features and
    defaults to the non-saturating reward ``log D``. ``disc_path`` is required for static DRL and is an
    optional warm start for online DRL.
    kind='mmd' / 'energy': batch rewards against cached train DINOv2 features (Energy uses k=-||z-z'||).
    Extra kwargs go to the MMD/Energy reward class (e.g. n_ref, scales, kernel, kernel_beta,
    kernel_alpha, kernel_p for the selectable MMD radial kernel).
    """
    from pathlib import Path

    from drlft.data import to_uint8
    from drlft.features import DinoFeatures

    dino = DinoFeatures().to(device)
    phi = lambda x: dino(to_uint8(x))  # noqa: E731
    if kind == "drl":
        drl_kind = drl_kind or ("nonsat" if online else "rkl")
        if not online:
            if disc_path is None:
                raise ValueError("disc_path is required for static DRL; use online=True for a trainable discriminator")
            return FeatureReward(phi, DiscriminatorReward(load_discriminator(disc_path, device), kind=drl_kind, clip=clip))
        real = torch.load(Path(cache_dir) / "cifar10_train_dino.pt").to(device)
        if disc_path is not None:
            disc = load_discriminator(disc_path, device)
        else:
            disc = Discriminator(real.shape[1], hidden=disc_hidden, depth=disc_depth, dropout=disc_dropout).to(device)
            disc.config = dict(dim=real.shape[1], hidden=disc_hidden, depth=disc_depth, dropout=disc_dropout)
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(real.shape[0], generator=g)[: min(10000, real.shape[0])].to(real.device)
            sample = real[idx]
            with torch.no_grad():
                disc.mu.copy_(sample.mean(0))
                disc.sd.copy_(sample.std(0) + 1e-6)
        reward = OnlineDiscriminatorReward(disc, real, kind=drl_kind, clip=clip, lr=disc_lr, steps=disc_steps,
                                           bs=disc_bs, replay_batches=disc_replay, weight_decay=disc_weight_decay,
                                           seed=seed)
        return OnlineFeatureReward(phi, reward)
    ref = torch.load(Path(cache_dir) / "cifar10_train_dino.pt").to(device)
    if kind == "mmd":
        return FeatureReward(phi, MMDReward(ref, **kwargs))
    if kind == "energy":
        return FeatureReward(phi, EnergyReward(ref, **kwargs))
    raise ValueError(kind)
