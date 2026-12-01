"""Reward sanity checks on Gaussians where the right answer is known."""

import torch

from drlft.rewards import DiscriminatorReward, EnergyReward, MMDReward, train_discriminator


def _corr(a, b):
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def test_mmd_and_energy_reward_point_towards_q():
    torch.manual_seed(0)
    ref = torch.randn(5000, 2)  # q = N(0, I)
    z = torch.randn(256, 2) + torch.tensor([2.0, 0.0])  # p shifted along x
    for rew in (MMDReward(ref, n_ref=2000), EnergyReward(ref, n_ref=2000)):
        r = rew(z)
        assert r.shape == (256,)
        assert _corr(r, -z[:, 0]) > 0.7  # samples closer to q get more reward


def test_mmd_reward_zero_mean_when_p_equals_q():
    torch.manual_seed(0)
    ref = torch.randn(20000, 2)
    r = MMDReward(ref, n_ref=None)(torch.randn(512, 2))
    assert abs(r.mean().item()) < 0.01


def test_mmd_repulsion_rewards_spreading():
    """A collapsed batch has lower reward than a spread batch for the same q."""
    torch.manual_seed(0)
    ref = torch.randn(5000, 2)
    rew = MMDReward(ref, n_ref=None)
    collapsed = 0.05 * torch.randn(256, 2)
    spread = torch.randn(256, 2)
    assert rew(collapsed).mean() < rew(spread).mean()


def test_discriminator_recovers_log_ratio():
    torch.manual_seed(0)
    shift = torch.tensor([1.0, 0.0])
    pos = torch.randn(20000, 2)  # q = N(0, I)
    neg = torch.randn(20000, 2) + shift  # p = N(shift, I)
    disc, info = train_discriminator(pos, neg, epochs=20, device="cpu", hidden=64)
    z = torch.randn(2000, 2) * 1.5 + 0.5 * shift
    true = -(z @ shift) + 0.5 * shift.dot(shift)  # log q(z)/p(z)
    s = DiscriminatorReward(disc)(z)
    assert _corr(s, true) > 0.97
    assert (s - true).abs().mean() < 0.25
    assert 0.65 < info["best"]["val_acc"] < 0.75  # Bayes accuracy is Phi(0.5) ~ 0.69
