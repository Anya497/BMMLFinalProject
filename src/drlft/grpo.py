"""Flow-GRPO training loop for flow-matching policies (GRPO.md, project3_distributional_rl.md §2).

Conventions follow the rest of the package: t=0 noise, t=1 data, net(t, x) predicts v = x1 - x0.
The policy is the marginal-preserving SDE from `drlft.sde`; GRPO optimizes it with group advantages
computed over the rollout batch (group=batch for unconditional models).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn as nn

from drlft.sde import FlowGRPOSigma, gaussian_logprob, sde_rollout, sde_step_mean_std


@dataclass
class GRPOConfig:
    # rollout / policy sampler
    n_steps: int = 10
    sigma_a: float = 0.3
    ode_last_step: bool = True
    amp_policy: bool = False  # keep False for GRPO: logp sum over dims is bf16-sensitive (GRPO.md #5)

    # PPO / optimization
    ppo_epochs: int = 4
    clip_eps: float = 0.2
    lr: float = 1e-6
    weight_decay: float = 0.0
    max_grad_norm: float | None = 1.0
    adv_eps: float = 1e-8
    # logp normalization: "sum" matches gaussian_logprob; "mean" divides by sample dimensionality.
    logp_normalize: str = "sum"
    # Which source steps to train on. None = all eligible steps (0..N-2 when ode_last_step, else 0..N-1).
    # Can be an int (random subset size per PPO epoch) or an explicit sequence of step indices.
    train_steps: int | Sequence[int] | None = None

    # KL regularizer (GRPO.md #2 / project3 doc §0,2)
    beta: float = 0.0  # KL coefficient; 0 disables KL and net_ref forward

    device: str = "cuda"


def compute_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Group-normalized advantages over the rollout batch. Returns shape (B,)."""
    r = rewards.float()
    return (r - r.mean()) / (r.std(unbiased=False) + eps)


def normalize_logp(logp: torch.Tensor, shape: tuple[int, ...], mode: str = "sum") -> torch.Tensor:
    """Normalize per-sample log-probabilities. shape is the non-batch sample shape."""
    if mode == "sum":
        return logp
    if mode == "mean":
        d = math.prod(shape)
        return logp / d
    raise ValueError(f"unknown logp_normalize mode: {mode!r}")


def eligible_step_indices(n_steps: int, ode_last_step: bool) -> list[int]:
    last = n_steps - 1 if ode_last_step else n_steps
    return list(range(last))


def select_train_steps(eligible: Sequence[int], train_steps: int | Sequence[int] | None,
                       generator: torch.Generator | None = None) -> list[int]:
    if train_steps is None:
        return list(eligible)
    if isinstance(train_steps, int):
        k = min(train_steps, len(eligible))
        perm = torch.randperm(len(eligible), generator=generator)
        return sorted(eligible[i] for i in perm[:k].tolist())
    steps = [int(s) for s in train_steps]
    eligible_set = set(eligible)
    bad = [s for s in steps if s not in eligible_set]
    if bad:
        raise ValueError(f"train steps {bad} are not eligible; eligible={list(eligible)}")
    return steps


def kl_penalty(v_theta: torch.Tensor, v_ref: torch.Tensor, x: torch.Tensor, t: torch.Tensor,
               dt: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-sample KL penalty term beta*dt/2*||u||^2 before multiplying by beta.

    u = (b_theta - b_ref) / sigma = (v_theta - v_ref) * (1 + sigma^2 * t / (2*(1-t))) / sigma
    Returns shape (B,), summed over non-batch dims.
    """
    # x is unused in the formula but kept for signature clarity/future checks.
    del x
    scale = (1 + sigma**2 * t / (2 * (1 - t))) / sigma
    u = (v_theta.float() - v_ref.float()) * scale
    return 0.5 * dt * u.flatten(1).pow(2).sum(1)


def refresh_anchor(net_ref: nn.Module, net: nn.Module) -> None:
    """Copy current policy weights into the reference/anchor model (iterative anchor refresh)."""
    net_ref.load_state_dict(net.state_dict())


class GRPOTrainer:
    """Minimal Flow-GRPO trainer.

    reward_fn maps a final sample batch xs[-1] to per-sample rewards (B,).
    net_ref is required when config.beta > 0.
    """

    def __init__(self, net: nn.Module, reward_fn: Callable[[torch.Tensor], torch.Tensor], shape: tuple[int, ...],
                 net_ref: nn.Module | None = None, config: GRPOConfig | None = None):
        self.net = net
        self.net_ref = net_ref
        self.reward_fn = reward_fn
        self.shape = tuple(shape)
        self.cfg = config or GRPOConfig()
        if self.cfg.beta > 0 and self.net_ref is None:
            raise ValueError("net_ref is required when beta > 0")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        self._step = 0

    @property
    def device(self) -> str:
        return self.cfg.device

    def _sigma_fn(self, ts: torch.Tensor) -> FlowGRPOSigma:
        return FlowGRPOSigma(a=self.cfg.sigma_a, t_min=float(ts[1]))

    @torch.no_grad()
    def collect(self, batch_size: int, generator: torch.Generator | None = None):
        ts = torch.linspace(0, 1, self.cfg.n_steps + 1, device=self.device)
        sigma_fn = FlowGRPOSigma(a=self.cfg.sigma_a, t_min=float(ts[1]))
        traj = sde_rollout(self.net, batch_size, self.shape, n_steps=self.cfg.n_steps,
                           sigma_fn=sigma_fn, device=self.device, generator=generator,
                           ode_last_step=self.cfg.ode_last_step, amp=self.cfg.amp_policy)
        rewards = self.reward_fn(traj.xs[-1]).float().view(-1)
        if rewards.shape[0] != batch_size:
            raise ValueError(f"reward_fn must return (B,), got {tuple(rewards.shape)}")
        old_logp = normalize_logp(traj.logp, self.shape, self.cfg.logp_normalize)
        adv = compute_advantages(rewards, self.cfg.adv_eps)
        return traj, rewards, old_logp, adv, sigma_fn

    def train_step(self, batch_size: int, generator: torch.Generator | None = None) -> dict[str, float]:
        self.net.train()
        traj, rewards, old_logp, adv, sigma_fn = self.collect(batch_size, generator=generator)
        eligible = eligible_step_indices(self.cfg.n_steps, self.cfg.ode_last_step)
        adv_b = adv.detach()

        metrics_acc: dict[str, list[float]] = {}
        for _ in range(self.cfg.ppo_epochs):
            step_ids = select_train_steps(eligible, self.cfg.train_steps, generator=generator)
            loss_sum = torch.zeros((), device=self.device)
            kl_sum = torch.zeros((), device=self.device)
            clip_frac_sum = 0.0
            ratio_abs_sum = 0.0
            n_terms = 0
            for k in step_ids:
                t = traj.ts[k]
                dt = traj.ts[k + 1] - traj.ts[k]
                mean, std, v_theta = sde_step_mean_std(self.net, traj.xs[k], t, dt, sigma_fn, amp=self.cfg.amp_policy)
                logp_theta = normalize_logp(gaussian_logprob(traj.xs[k + 1], mean, std), self.shape, self.cfg.logp_normalize)
                log_ratio = logp_theta - old_logp[k]
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps)
                surrogate = torch.min(ratio * adv_b, clipped * adv_b).mean()
                loss = -surrogate
                if self.cfg.beta > 0:
                    assert self.net_ref is not None
                    with torch.no_grad():
                        _, _, v_ref = sde_step_mean_std(self.net_ref, traj.xs[k], t, dt, sigma_fn, amp=self.cfg.amp_policy)
                    sigma = sigma_fn(t)
                    kl = kl_penalty(v_theta, v_ref, traj.xs[k], t, dt, sigma).mean()
                    loss = loss + self.cfg.beta * kl
                    kl_sum = kl_sum + kl.detach()
                loss_sum = loss_sum + loss
                clip_frac_sum += ((ratio - clipped).abs() > 1e-8).float().mean().item()
                ratio_abs_sum += (log_ratio.detach().abs().mean().item())
                n_terms += 1
            loss_mean = loss_sum / max(n_terms, 1)
            self.opt.zero_grad(set_to_none=True)
            loss_mean.backward()
            if self.cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
            self.opt.step()
            metrics_acc.setdefault("loss", []).append(loss_mean.item())
            metrics_acc.setdefault("kl", []).append((kl_sum / max(n_terms, 1)).item())
            metrics_acc.setdefault("clip_frac", []).append(clip_frac_sum / max(n_terms, 1))
            metrics_acc.setdefault("mean_abs_log_ratio", []).append(ratio_abs_sum / max(n_terms, 1))

        self._step += 1
        self.net.eval()
        out = {
            "reward_mean": rewards.mean().item(),
            "reward_std": rewards.std(unbiased=False).item(),
            "adv_std": adv.std(unbiased=False).item(),
            "step": float(self._step),
        }
        for k, vals in metrics_acc.items():
            out[k] = float(sum(vals) / len(vals))
        return out
