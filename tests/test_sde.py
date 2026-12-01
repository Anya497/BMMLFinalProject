"""SDE sampler sanity checks against a Gaussian target where the FM velocity is known in closed form."""

import torch

from drlft.sde import FlowGRPOSigma, gaussian_logprob, sde_rollout, sde_step_mean_std, time_grid

M, S = 2.0, 0.5  # target N(M, S^2 I)


def exact_velocity(t, x):
    """E[x1 - x0 | x_t = x] for x1 ~ N(M, S^2), x0 ~ N(0, 1), x_t = t x1 + (1 - t) x0."""
    t = t.view(-1, *([1] * (x.dim() - 1)))
    var = t**2 * S**2 + (1 - t) ** 2
    return M + (t * S**2 - (1 - t)) / var * (x - t * M)


def test_sde_preserves_marginals():
    torch.manual_seed(0)
    n_steps = 500
    traj = sde_rollout(exact_velocity, 20000, (2,), n_steps=n_steps, device="cpu",
                       sigma_fn=FlowGRPOSigma(a=0.7, t_min=1 / n_steps))
    x = traj.xs[-1]
    assert abs(x.mean().item() - M) < 0.02, x.mean()
    assert abs(x.std().item() - S) < 0.02, x.std()
    # intermediate marginal at t=0.5: N(t M, t^2 S^2 + (1-t)^2)
    xm = traj.xs[n_steps // 2]
    assert abs(xm.mean().item() - 0.5 * M) < 0.03
    assert abs(xm.var().item() - (0.25 * S**2 + 0.25)) < 0.02


def test_logprob_matches_rollout():
    """Recomputing log pi of stored transitions with the same net reproduces the rollout logp (ratio = 1)."""
    torch.manual_seed(0)
    traj = sde_rollout(exact_velocity, 64, (2,), n_steps=10, device="cpu")
    sig = FlowGRPOSigma(t_min=float(traj.ts[1]))
    for k in range(9):  # last step is deterministic
        mean, std, _ = sde_step_mean_std(exact_velocity, traj.xs[k], traj.ts[k], traj.ts[k + 1] - traj.ts[k], sig)
        lp = gaussian_logprob(traj.xs[k + 1], mean, std)
        assert torch.allclose(lp, traj.logp[k], atol=1e-4)


def test_logprob_is_normalised():
    mean, std = torch.zeros(1, 1), torch.tensor(0.3)
    xs = torch.linspace(-3, 3, 20001).view(-1, 1)
    p = gaussian_logprob(xs, mean, std).exp()
    assert abs(torch.trapezoid(p, xs[:, 0]).item() - 1) < 1e-4


def test_time_grid():
    ts = time_grid(10, "cpu")
    assert ts[0] == 0 and ts[-1] == 1 and len(ts) == 11
