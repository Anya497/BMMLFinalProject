"""Reward sanity checks on Gaussians where the right answer is known."""

import copy

import pytest
import torch

from drlft.rewards import (
    MMD_KERNELS,
    Discriminator,
    DiscriminatorReward,
    EnergyReward,
    MMDReward,
    OnlineDiscriminatorReward,
    OnlineFeatureReward,
    RadialKernel,
    train_discriminator,
)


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


def _kernel_at(kind: str, d: float, **kwargs) -> float:
    a, b = torch.zeros(1, 1), torch.tensor([[float(d)]])
    return RadialKernel(kind, length=1.0, scales=(1.0,), **kwargs)(a, b).item()


def test_radial_kernels_normalized_symmetric_and_positive():
    torch.manual_seed(0)
    x, y = torch.randn(12, 3), torch.randn(9, 3)
    for kind in MMD_KERNELS:
        kernel = RadialKernel(kind, length=0.7, scales=(0.5, 1.0, 2.0))
        kxy = kernel(x, y)
        assert kxy.shape == (12, 9)
        assert torch.allclose(kxy, kernel(y, x).T, atol=1e-6)
        assert torch.allclose(kernel(x, x).diagonal(), torch.ones(12), atol=1e-6)
        assert (kxy > 0).all()


def test_default_rbf_matches_historical_formula():
    """The refactor must keep the old multi-scale RBF reward bit-for-bit close."""
    torch.manual_seed(0)
    x, y = torch.randn(32, 4), torch.randn(24, 4)
    h, scales = 1.7, (0.5, 1.0, 2.0)
    expected = torch.stack([torch.exp(-torch.cdist(x, y).pow(2) / (2 * (s * h) ** 2))
                            for s in scales]).mean(0)
    reward = MMDReward(torch.randn(100, 4), bandwidth=h, scales=scales)
    assert torch.allclose(reward.kernel(x, y), expected, atol=1e-6)


def test_heavy_tailed_kernels_decay_slower_than_rbf():
    """Far samples keep polynomial/exponential signal instead of the vanishing Gaussian tail."""
    rbf = _kernel_at("rbf", 5.0)
    for kind in ("imq", "rq", "laplacian", "matern12", "matern32", "matern52"):
        assert _kernel_at(kind, 5.0) > 10 * rbf
    # Smaller IMQ beta means heavier polynomial tails.
    assert _kernel_at("imq", 5.0, beta=0.25) > _kernel_at("imq", 5.0, beta=0.5)


def test_matern12_equals_laplacian_p2():
    torch.manual_seed(0)
    x, y = torch.randn(8, 2), torch.randn(7, 2)
    assert torch.allclose(RadialKernel("matern12", 1.3)(x, y),
                          RadialKernel("laplacian", 1.3, p=2)(x, y), atol=1e-6)
    # The L1 Laplacian is a different kernel.
    assert not torch.allclose(RadialKernel("laplacian", 1.3, p=1)(x, y),
                              RadialKernel("laplacian", 1.3, p=2)(x, y))


@pytest.mark.parametrize("kind", MMD_KERNELS)
def test_mmd_kernel_variants_point_towards_q(kind):
    torch.manual_seed(0)
    ref = torch.randn(4000, 2)  # q = N(0, I)
    z = torch.randn(256, 2) + torch.tensor([2.0, 0.0])  # p shifted along x
    r = MMDReward(ref, n_ref=2000, kernel=kind)(z)
    assert r.shape == (256,)
    assert _corr(r, -z[:, 0]) > 0.5  # samples closer to q get more reward


def test_unknown_mmd_kernel_and_bad_params_raise():
    with pytest.raises(ValueError):
        RadialKernel("bogus")
    with pytest.raises(ValueError):
        RadialKernel("imq", beta=0.0)
    with pytest.raises(ValueError):
        RadialKernel("laplacian", p=3)
    with pytest.raises(ValueError):
        MMDReward(torch.randn(10, 2), kernel="bogus")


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


def test_nonsat_reward_is_log_d():
    torch.manual_seed(0)
    disc = Discriminator(2, hidden=8, depth=2).eval()
    z = torch.randn(64, 2)
    with torch.no_grad():
        s = disc(z)
    r = DiscriminatorReward(disc, kind="nonsat")(z)
    assert torch.allclose(r, -torch.nn.functional.softplus(-s), atol=1e-6)


def test_online_discriminator_learns_to_separate_real_from_fake():
    torch.manual_seed(0)
    real = torch.randn(6000, 2)
    fake = torch.randn(1000, 2) + torch.tensor([2.0, 0.0])
    disc = Discriminator(2, hidden=64, depth=2).eval()
    with torch.no_grad():
        disc.mu.copy_(real.mean(0))
        disc.sd.copy_(real.std(0) + 1e-6)
    rew = OnlineDiscriminatorReward(disc, real, kind="nonsat", lr=3e-3, bs=256,
                                    replay_batches=0, seed=0)
    probe_real, probe_fake = real[:512], fake[:512]
    before = (rew(probe_real) - rew(probe_fake)).mean().item()
    for _ in range(60):
        idx = torch.randperm(fake.shape[0])[:256]
        rew.update(fake[idx])
    after = (rew(probe_real) - rew(probe_fake)).mean().item()
    assert after > before
    assert rew.last_stats["disc_acc"] > 0.6  # learns to tell real from shifted fakes


def test_online_feature_reward_scores_before_updating_discriminator():
    torch.manual_seed(0)
    real = torch.randn(4000, 2)
    fake = torch.randn(300, 2) + torch.tensor([1.5, 0.0])
    disc = Discriminator(2, hidden=32, depth=2).eval()
    with torch.no_grad():
        disc.mu.copy_(real.mean(0))
        disc.sd.copy_(real.std(0) + 1e-6)
    inner = OnlineDiscriminatorReward(disc, real, lr=1e-2, bs=128, replay_batches=0, seed=0)
    reward_fn = OnlineFeatureReward(lambda x: x, inner)
    disc_before = copy.deepcopy(disc)
    expected = DiscriminatorReward(disc_before, kind="nonsat")(fake)
    params_before = [p.detach().clone() for p in disc.parameters()]

    r = reward_fn(fake)

    params_after = [p.detach().clone() for p in disc.parameters()]
    assert r.shape == (fake.shape[0],)
    assert any(not torch.equal(a, b) for a, b in zip(params_before, params_after))
    # The reward uses the pre-update discriminator; the next rollout sees the update.
    assert torch.allclose(r, expected, atol=1e-6)
    assert inner.last_stats["disc_acc"] > 0.0
