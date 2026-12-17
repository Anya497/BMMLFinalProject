"""Flow-GRPO sanity checks (CPU, small 2D toy nets)."""

import copy

import pytest
import torch

from drlft.grpo import GRPOConfig, GRPOTrainer, compute_advantages, eligible_step_indices, normalize_logp
from drlft.sde import FlowGRPOSigma, gaussian_logprob, sde_rollout, sde_step_mean_std
from drlft.toy import ToyVelocityNet


def tiny_net():
    return ToyVelocityNet(dim=2, hidden=32, depth=2, t_freqs=8)


class DropoutVelocityNet(torch.nn.Module):
    """Tiny velocity net with dropout, to catch train/eval-mode bugs in the GRPO ratio."""

    def __init__(self, dim: int = 8, hidden: int = 32, p: float = 0.5):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim + 1, hidden), torch.nn.SiLU(), torch.nn.Dropout(p),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Dropout(p),
            torch.nn.Linear(hidden, dim),
        )

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, t.view(-1, 1).to(x.dtype)], 1))


def test_advantage_normalization():
    r = torch.tensor([1.0, 2.0, 3.0, 4.0])
    a = compute_advantages(r)
    assert torch.allclose(a.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(a.std(unbiased=False), torch.tensor(1.0), atol=1e-6)


def test_advantage_constant_rewards():
    r = torch.ones(8)
    a = compute_advantages(r, eps=1e-8)
    assert torch.isfinite(a).all()
    assert torch.allclose(a, torch.zeros_like(a))


def test_normalize_logp_mean():
    logp = torch.tensor([6.0, -3.0])
    out = normalize_logp(logp, (3, 2), mode="mean")
    assert torch.allclose(out, logp / 6)


def test_eligible_step_indices():
    assert eligible_step_indices(10, ode_last_step=True) == list(range(9))
    assert eligible_step_indices(10, ode_last_step=False) == list(range(10))


def test_logp_ratio_one_before_update():
    torch.manual_seed(0)
    net = tiny_net()
    n_steps = 6
    ts = torch.linspace(0, 1, n_steps + 1)
    sigma_fn = FlowGRPOSigma(a=0.3, t_min=float(ts[1]))
    traj = sde_rollout(net, 16, (2,), n_steps=n_steps, sigma_fn=sigma_fn, device="cpu")
    for k in range(n_steps - 1):  # last is deterministic
        mean, std, _ = sde_step_mean_std(net, traj.xs[k], traj.ts[k], traj.ts[k + 1] - traj.ts[k], sigma_fn)
        lp = gaussian_logprob(traj.xs[k + 1], mean, std)
        assert torch.allclose(lp, traj.logp[k], atol=1e-4)


def test_policy_is_eval_mode_with_dropout():
    """Regression for the 200k rerun: train-mode dropout made ratio != 1 and KL > 0 before any update.

    With the policy and the reference in eval() and lr=0, the first PPO pass must reproduce the
    rollout log-prob exactly (ratio = 1, KL = 0). A dropout net makes this fail if train_step ever
    calls net.train().
    """
    torch.manual_seed(0)
    net = DropoutVelocityNet()
    ref = copy.deepcopy(net)
    cfg = GRPOConfig(n_steps=4, ppo_epochs=1, lr=0.0, device="cpu", beta=0.01,
                     logp_normalize="sum")
    trainer = GRPOTrainer(net, reward_fn=lambda x: x[:, 0], shape=(8,), net_ref=ref, config=cfg)
    metrics = trainer.train_step(batch_size=16)
    assert not net.training
    assert not ref.training
    assert abs(metrics["mean_abs_log_ratio"]) < 1e-6
    assert abs(metrics["kl"]) < 1e-6
    assert metrics["clip_frac"] == 0.0


def test_per_step_backward_matches_single_backward():
    """The memory-saving per-step path must produce the same update as one backward over the sum."""
    torch.manual_seed(0)
    init = tiny_net()

    def run(per_step: bool):
        net = copy.deepcopy(init)
        ref = copy.deepcopy(init)
        cfg = GRPOConfig(n_steps=4, ppo_epochs=2, lr=1e-4, device="cpu", beta=0.1,
                         per_step_backward=per_step)
        tr = GRPOTrainer(net, reward_fn=lambda x: x[:, 0], shape=(2,), net_ref=ref, config=cfg)
        torch.manual_seed(123)  # identical rollout and dropout-free forwards
        metrics = tr.train_step(batch_size=32)
        return net, metrics

    net_step, m_step = run(per_step=True)
    net_single, m_single = run(per_step=False)
    for (k, a), b in zip(net_step.state_dict().items(), net_single.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6), f"parameter {k} diverged"
    assert m_step["loss"] == pytest.approx(m_single["loss"], abs=1e-5)
    assert m_step["kl"] == pytest.approx(m_single["kl"], abs=1e-6)


def test_grpo_step_runs_and_updates():
    torch.manual_seed(0)
    net = tiny_net()
    cfg = GRPOConfig(n_steps=4, ppo_epochs=2, lr=1e-4, device="cpu", beta=0.0)
    trainer = GRPOTrainer(net, reward_fn=lambda x: -x[:, 0], shape=(2,), config=cfg)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    metrics = trainer.train_step(batch_size=32)
    changed = any(not torch.allclose(before[k], v) for k, v in net.state_dict().items())
    assert changed
    for key in ["reward_mean", "reward_std", "loss", "clip_frac", "mean_abs_log_ratio", "kl"]:
        assert key in metrics
        assert torch.isfinite(torch.tensor(metrics[key]))


def test_grpo_improves_simple_reward():
    torch.manual_seed(2)
    net = tiny_net()
    # reward favors positive x[0]; simple directional reward should improve with GRPO updates.
    cfg = GRPOConfig(n_steps=4, ppo_epochs=2, lr=3e-4, device="cpu", beta=0.0, clip_eps=0.2)
    trainer = GRPOTrainer(net, reward_fn=lambda x: x[:, 0], shape=(2,), config=cfg)
    with torch.no_grad():
        ts = torch.linspace(0, 1, cfg.n_steps + 1)
        sigma_fn = FlowGRPOSigma(a=cfg.sigma_a, t_min=float(ts[1]))
        r0 = sde_rollout(net, 256, (2,), n_steps=cfg.n_steps, sigma_fn=sigma_fn, device="cpu").xs[-1][:, 0].mean().item()
    rewards = []
    for _ in range(60):
        m = trainer.train_step(batch_size=64)
        rewards.append(m["reward_mean"])
    with torch.no_grad():
        r1 = sde_rollout(net, 256, (2,), n_steps=cfg.n_steps, sigma_fn=sigma_fn, device="cpu").xs[-1][:, 0].mean().item()
    # Check final and also best moving average trend to reduce stochastic flakiness.
    tail = sum(rewards[-10:]) / 10
    assert r1 > r0 or tail > r0


def test_kl_zero_when_same_net():
    torch.manual_seed(0)
    net = tiny_net()
    ref = copy.deepcopy(net)
    cfg = GRPOConfig(n_steps=4, ppo_epochs=1, lr=1e-4, device="cpu", beta=0.1)
    trainer = GRPOTrainer(net, reward_fn=lambda x: x.sum(1), shape=(2,), net_ref=ref, config=cfg)
    metrics = trainer.train_step(batch_size=16)
    assert abs(metrics["kl"]) < 1e-5


def test_kl_positive_after_update():
    torch.manual_seed(0)
    net = tiny_net()
    ref = copy.deepcopy(net)
    cfg = GRPOConfig(n_steps=4, ppo_epochs=2, lr=5e-4, device="cpu", beta=0.1)
    trainer = GRPOTrainer(net, reward_fn=lambda x: x[:, 0], shape=(2,), net_ref=ref, config=cfg)
    trainer.train_step(batch_size=32)
    metrics = trainer.train_step(batch_size=32)
    assert metrics["kl"] > 0.0


def test_ode_last_step_excluded():
    # With ode_last_step=True, last transition has logp 0 and must not be trained.
    # We verify by checking eligible indices helper and that training runs with n_steps=2.
    assert eligible_step_indices(2, ode_last_step=True) == [0]
    torch.manual_seed(0)
    net = tiny_net()
    cfg = GRPOConfig(n_steps=2, ppo_epochs=1, lr=1e-4, device="cpu", beta=0.0)
    trainer = GRPOTrainer(net, reward_fn=lambda x: x[:, 0], shape=(2,), config=cfg)
    metrics = trainer.train_step(batch_size=16)
    assert torch.isfinite(torch.tensor(metrics["loss"]))


class DropoutToyNet(torch.nn.Module):
    """Toy velocity net with dropout, like the CIFAR UNet (dropout=0.1)."""

    def __init__(self):
        super().__init__()
        self.inner = tiny_net()
        self.drop = torch.nn.Dropout(0.5)

    def forward(self, t, x):
        return self.drop(self.inner(t, x))


def test_train_step_disables_dropout():
    """With lr=0 the policy never changes, so the PPO ratio must stay exactly 1 even for a dropout net;
    a nonzero log ratio means rollout and recompute used different dropout masks."""
    torch.manual_seed(0)
    net = DropoutToyNet().train()
    cfg = GRPOConfig(n_steps=6, lr=0.0, ppo_epochs=2, device="cpu")
    tr = GRPOTrainer(net, lambda x: -(x**2).sum(1), (2,), config=cfg)
    out = tr.train_step(32)
    assert out["mean_abs_log_ratio"] < 1e-4
    assert out["clip_frac"] == 0.0
