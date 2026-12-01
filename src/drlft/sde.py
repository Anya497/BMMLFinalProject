"""Marginal-preserving SDE sampler with Gaussian transition log-probs (the policy for Flow-GRPO).

Convention: t=0 noise, t=1 data, linear path x_t = t x1 + (1 - t) x0, net(t, x) predicts v = x1 - x0.

    score(x, t) = (t v - x) / (1 - t)
    dX = b dt + sigma_t dW,   b = v + sigma_t^2 / 2 * score

Euler-Maruyama step: X_{k+1} ~ N(X_k + b_k dt_k, sigma_k^2 dt_k I), so log pi(X_{k+1} | X_k) is analytic.

Default noise schedule is Flow-GRPO's sigma = a sqrt(tau / (1 - tau)) rewritten in our time tau = 1 - t:
    sigma_t = a sqrt((1 - t) / t)
so sigma_t^2 * score = a^2 (t v - x) / t has no singularity at t -> 1 (data end), and sigma -> 0 there.
At t -> 0 sigma blows up; like Flow-GRPO we evaluate sigma at max(t, t_min) with t_min = first nonzero grid time.
"""

import math
from dataclasses import dataclass

import torch

from drlft.utils import amp_dtype


@dataclass
class FlowGRPOSigma:
    a: float = 0.7
    t_min: float = 0.1  # set to the first nonzero time of the grid, see time_grid()

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        t = t.clamp(min=self.t_min)
        return self.a * torch.sqrt((1 - t) / t)


def time_grid(n_steps: int, device="cuda") -> torch.Tensor:
    return torch.linspace(0, 1, n_steps + 1, device=device)


def _bcast(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return t.view(-1, *([1] * (x.dim() - 1))) if t.dim() > 0 else t


def sde_step_mean_std(net, x: torch.Tensor, t: torch.Tensor, dt: torch.Tensor, sigma_fn, amp: bool = False):
    """Mean and std of the Gaussian transition X_{t+dt} | X_t = x. t is a scalar tensor.

    Returns (mean, std, v) with mean/v in float32 and std a scalar tensor. v is returned so callers can build
    the KL regulariser u = (b_theta - b_ref) / sigma without another forward pass.

    amp=False by default on purpose. log pi sums over all 3072 pixel dims, so bf16 rounding of v shows up in
    log pi as 0.03-0.2 nats of noise whenever the batch composition differs from the rollout (measured on the
    CIFAR UNet, 01.12), comparable to or larger than a real policy change and to the PPO clip window.
    fp32 (TF32 matmuls are fine) keeps the noise below 0.01 nats. Use amp=True only for plain sampling.
    """
    with torch.autocast("cuda", dtype=amp_dtype(), enabled=amp and x.is_cuda):
        v = net(t.expand(x.shape[0]), x)
    v = v.float()
    sigma = sigma_fn(t)
    # sigma^2/2 * score, with score = (t v - x)/(1 - t); for the last step t < 1 so this is finite
    drift = v + 0.5 * sigma**2 * (t * v - x) / (1 - t)
    return x + drift * dt, sigma * dt.sqrt(), v


def gaussian_logprob(x_next: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Per-sample log N(x_next; mean, std^2 I), summed over all non-batch dims. Shape (B,)."""
    d = x_next[0].numel()
    sq = ((x_next - mean) ** 2).flatten(1).sum(1)
    return -sq / (2 * std**2) - d * torch.log(std) - 0.5 * d * math.log(2 * math.pi)


@dataclass
class Trajectory:
    xs: torch.Tensor  # (N+1, B, *shape), xs[0] noise, xs[-1] final sample
    logp: torch.Tensor  # (N, B) log pi_old(x_{k+1} | x_k) at sampling time
    ts: torch.Tensor  # (N+1,) time grid


@torch.no_grad()
def sde_rollout(net, n: int, shape, n_steps: int = 10, sigma_fn=None, device="cuda", generator=None,
                ode_last_step: bool = True, amp: bool = False) -> Trajectory:
    """Sample n trajectories with Euler-Maruyama.

    ode_last_step: the step into t=1 has sigma(t_{N-1}) > 0, which adds visible noise to the final image.
    If True, the last step is deterministic (mean only) and its logp is 0 (it does not depend on the policy
    through any random choice, so it is excluded from the GRPO ratio). Flow-GRPO-style SDE samplers usually
    keep it stochastic; flip this to compare.
    amp: bf16 forward, only for plain sampling (eval); keep False for GRPO, see sde_step_mean_std.
    """
    ts = time_grid(n_steps, device)
    if sigma_fn is None:
        sigma_fn = FlowGRPOSigma(t_min=float(ts[1]))
    x = torch.randn(n, *shape, device=device, generator=generator)
    xs, logps = [x], []
    for k in range(n_steps):
        mean, std, _ = sde_step_mean_std(net, x, ts[k], ts[k + 1] - ts[k], sigma_fn, amp=amp)
        if ode_last_step and k == n_steps - 1:
            x = mean
            logps.append(torch.zeros(n, device=device))
        else:
            x = mean + std * torch.randn(mean.shape, device=device, generator=generator)
            logps.append(gaussian_logprob(x, mean, std))
        xs.append(x)
    return Trajectory(torch.stack(xs), torch.stack(logps), ts)
