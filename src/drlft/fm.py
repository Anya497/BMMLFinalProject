"""Flow matching: linear path x_t = t * x1 + (1 - t) * x0, target velocity x1 - x0."""

import torch
import torch.nn.functional as F

from drlft.utils import amp_dtype


def fm_loss(net, x1: torch.Tensor) -> torch.Tensor:
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device)
    tb = t.view(-1, *([1] * (x1.dim() - 1)))
    xt = tb * x1 + (1 - tb) * x0
    v = net(t, xt)
    return F.mse_loss(v.float(), x1 - x0)


@torch.no_grad()
def sample_euler(net, n: int, shape, steps: int = 100, device="cuda", amp: bool = True, generator=None):
    """Deterministic Euler ODE sampler from t=0 (noise) to t=1 (data)."""
    x = torch.randn(n, *shape, device=device, generator=generator)
    ts = torch.linspace(0, 1, steps + 1, device=device)
    for k in range(steps):
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=amp):
            v = net(ts[k].expand(n), x)
        x = x + v.float() * (ts[k + 1] - ts[k])
    return x


@torch.no_grad()
def sample_dopri5(net, n: int, shape, device="cuda", atol: float = 1e-5, rtol: float = 1e-5, generator=None):
    """Adaptive dopri5 ODE sampler in fp32 (torchdiffeq), as in torchcfm's CIFAR-10 FID evaluation.
    Returns (x, nfe)."""
    from torchdiffeq import odeint

    x = torch.randn(n, *shape, device=device, generator=generator)
    nfe = 0

    def f(t, x):
        nonlocal nfe
        nfe += 1
        return net(t.expand(x.shape[0]), x)

    ts = torch.tensor([0.0, 1.0], device=device)
    return odeint(f, x, ts, method="dopri5", atol=atol, rtol=rtol)[-1], nfe
