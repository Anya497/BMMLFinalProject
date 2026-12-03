import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    spec = importlib.util.spec_from_file_location("run_cifar_mmd_energy", ROOT / "scripts/run_cifar_mmd_energy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_args(**overrides):
    values = dict(
        base=Path("checkpoints/fm_cifar/ema_0020000.pt"), disc=Path("checkpoints/disc/base20k.pt"),
        out_dir=Path("runs/cifar_grpo_mmd_energy_20k"), rewards=["mmd", "energy"],
        modes=["beta0", "beta_static"],
        iters=1000, batch=64, n_steps=10, sigma_a=0.3, ppo_epochs=4, lr=1e-6, beta=0.01,
        anchor_refresh=200, logp_normalize="sum", per_step_backward=True, save_every=200,
        log_every=10, eval_n=10000, eval_steps_ode=100, eval_steps_sde=10,
        skip_eval=False, resume=False, allow_cpu=False, dry_run=False, force=False, print_memory=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_estimate_is_monotone_and_per_step_is_smaller():
    mod = load_runner()
    small = mod.estimate_peak_gb(32)
    assert mod.estimate_peak_gb(64) > small
    assert mod.estimate_peak_gb(64, per_step_backward=False) > mod.estimate_peak_gb(64)
    assert mod.estimate_peak_gb(64, use_ref=True) > mod.estimate_peak_gb(64, use_ref=False)


def test_estimate_matches_known_t4_behaviour():
    mod = load_runner()
    # The old path ran at batch 16 (~8.7 GB) and OOMed at batch 32 on a 15 GB T4.
    assert 8.0 < mod.estimate_peak_gb(16, per_step_backward=False) < 9.5
    assert mod.estimate_peak_gb(32, per_step_backward=False) > 15.0


def test_memory_table_has_headroom():
    mod = load_runner()
    for row in mod.memory_table(batches=(32, 64, 128), n_steps=10):
        assert row["recommended"] >= row["step_beta"] * mod.HEADROOM
        assert row["old"] > row["step_beta"]


def test_child_commands_use_distinct_directories_and_forward_flag():
    mod = load_runner()
    args = make_args()
    mmd = mod.build_child_cmd(args, "mmd")
    energy = mod.build_child_cmd(args, "energy")
    assert "--reward" in mmd and mmd[mmd.index("--reward") + 1] == "mmd"
    assert "--reward" in energy and energy[energy.index("--reward") + 1] == "energy"
    assert mmd[mmd.index("--out_dir") + 1] != energy[energy.index("--out_dir") + 1]
    assert mod.reward_out_dir(args.out_dir, "mmd") != mod.reward_out_dir(args.out_dir, "energy")
    assert "--per_step_backward" in mmd
    assert "--no-per-step_backward" in mod.build_child_cmd(make_args(per_step_backward=False), "mmd")


def isolate_memory_check(monkeypatch, mod):
    monkeypatch.setattr(mod, "required_artifacts", lambda args: [])
    monkeypatch.setattr(mod, "gpu_memory_gb", lambda: (0.5, 8.0))
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda path: SimpleNamespace(free=100e9))


def test_dry_run_warns_but_does_not_abort_on_low_gpu_memory(monkeypatch):
    mod = load_runner()
    isolate_memory_check(monkeypatch, mod)
    facts = mod.preflight(make_args(dry_run=True))
    assert facts["gpu_free_gb"] == 0.5


def test_real_run_aborts_on_low_gpu_memory(monkeypatch):
    mod = load_runner()
    isolate_memory_check(monkeypatch, mod)
    with pytest.raises(SystemExit, match="exceeds"):
        mod.preflight(make_args(dry_run=False))


def test_print_memory_works_without_cuda():
    cmd = [sys.executable, "scripts/run_cifar_mmd_energy.py", "--print_memory", "--batch", "64"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "recommended GPU" in r.stdout
    assert "batch=64" in r.stdout


def test_dry_run_prints_one_command_per_reward():
    cmd = [sys.executable, "scripts/run_cifar_mmd_energy.py", "--dry_run"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    commands = [line for line in r.stdout.splitlines() if line.startswith("$ ") and "run_cifar_night.py" in line]
    assert len(commands) == 2
    assert any("--reward mmd" in line for line in commands)
    assert any("--reward energy" in line for line in commands)
