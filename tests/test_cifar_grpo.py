import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from drlft.artifacts import cifar_run_artifacts
from drlft.toy import ToyVelocityNet


def test_cifar_grpo_helpers(tmp_path: Path):
    # Import helpers from script by loading as module.
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_cifar_grpo", Path("scripts/train_cifar_grpo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    net = ToyVelocityNet(dim=2, hidden=8, depth=2)
    ema = mod.make_ema(net)
    assert set(ema.keys()) == set(net.state_dict().keys())
    mod.update_ema(ema, net, decay=0.5)
    out = tmp_path / "ckpt.pt"
    mod.save_ckpt(out, ema, net, step=7, config={"a": 1})
    ck = torch.load(out, map_location="cpu", weights_only=False)
    assert ck["step"] == 7
    assert "ema" in ck and "model" in ck and "config" in ck

    from types import SimpleNamespace

    from drlft.rewards import Discriminator

    disc = Discriminator(2, hidden=8, depth=2)
    disc.config = dict(dim=2, hidden=8, depth=2, dropout=0.1)
    disc_out = tmp_path / "disc_last.pt"
    mod.save_disc(disc_out, SimpleNamespace(reward=SimpleNamespace(disc=disc)))
    dck = torch.load(disc_out, map_location="cpu", weights_only=False)
    assert dck["config"] == disc.config
    assert set(dck["state"]) == set(disc.state_dict())


def test_cifar_grpo_argparse_smoke():
    cmd = [sys.executable, "scripts/train_cifar_grpo.py", "--help"]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0
    assert "--beta" in r.stdout
    assert "--reward" in r.stdout
    assert "--per_step_backward" in r.stdout
    assert "--no-per_step_backward" in r.stdout
    assert "--drl_mode" in r.stdout
    assert "--drl_kind" in r.stdout
    assert "--drl_clip" in r.stdout
    assert "--disc_lr" in r.stdout
    assert "--disc_replay" in r.stdout
    assert "--mmd_kernel" in r.stdout
    assert "--mmd_scales" in r.stdout
    assert "--mmd_bandwidth" in r.stdout
    assert "--mmd_n_ref" in r.stdout
    assert "--mmd_beta" in r.stdout
    assert "--mmd_alpha" in r.stdout
    assert "--mmd_p" in r.stdout
    assert "--save_weights" in r.stdout
    assert "--no-save_weights" in r.stdout


def _load_script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_cifar_grpo_required_artifacts_follow_drl_mode():
    from types import SimpleNamespace

    mod = _load_script("run_cifar_grpo")
    base, disc = Path("base.pt"), Path("disc.pt")
    for reward in ("mmd", "energy"):
        args = SimpleNamespace(base=base, disc=disc, reward=reward, drl_mode="static")
        assert disc not in mod.required_artifacts(args)
    # Online DRL trains its discriminator, so the checkpoint is only an optional warm start.
    assert disc not in mod.required_artifacts(SimpleNamespace(base=base, disc=None, reward="drl",
                                                              drl_mode="online"))
    assert disc in mod.required_artifacts(SimpleNamespace(base=base, disc=disc, reward="drl",
                                                          drl_mode="online"))
    assert disc in mod.required_artifacts(SimpleNamespace(base=base, disc=disc, reward="drl",
                                                          drl_mode="static"))


def test_run_cifar_grpo_dry_run_writes_nothing(tmp_path: Path):
    out = tmp_path / "existing_run"
    out.mkdir()
    summary = out / "night_summary.json"
    summary.write_text("sentinel")
    cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "mmd", "--dry_run",
           "--modes", "beta0", "--out_dir", str(out)]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert summary.read_text() == "sentinel"
    assert [p.name for p in out.iterdir()] == ["night_summary.json"]
    # Evaluation uses the SDE policy sampler plus the adaptive Dormand-Prince ODE by default.
    assert "--sampler sde" in r.stdout
    assert "--sampler dopri5" in r.stdout
    assert "--sampler ode" not in r.stdout


def test_run_cifar_grpo_eval_sampler_ode_flag(tmp_path: Path):
    cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "mmd", "--dry_run",
           "--modes", "beta0", "--eval_sampler_ode", "ode",
           "--eval_steps_ode", "50", "--out_dir", str(tmp_path / "out")]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--sampler ode" in r.stdout
    assert "--steps 50" in r.stdout
    assert "--sampler dopri5" not in r.stdout


def test_run_cifar_grpo_dry_run_forwards_mmd_kernel(tmp_path: Path):
    out = tmp_path / "out"
    cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "mmd", "--dry_run",
           "--modes", "beta0", "--mmd_kernel", "imq", "--mmd_beta", "0.25",
           "--mmd_scales", "1", "2", "--out_dir", str(out)]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--mmd_kernel imq" in r.stdout
    assert "--mmd_beta 0.25" in r.stdout
    assert "--mmd_scales 1.0 2.0" in r.stdout
    assert "--mmd_p 2" in r.stdout
    assert not out.exists()


def test_run_cifar_grpo_energy_dry_run_omits_mmd_kernel_flags(tmp_path: Path):
    cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "energy", "--dry_run",
           "--modes", "beta0", "--out_dir", str(tmp_path / "out")]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--mmd_kernel" not in r.stdout


def test_run_cifar_grpo_eval_all_checkpoints_dry_run(tmp_path: Path):
    out = tmp_path / "out"
    cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "mmd", "--dry_run",
           "--modes", "beta0", "--eval_all_checkpoints", "--out_dir", str(out)]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    # Evaluation itself can only glob real files, so the dry run shows the pattern and curve output.
    assert "ema_*.pt" in r.stdout
    assert "eval_curve.jsonl" in r.stdout
    assert "eval.jsonl" not in r.stdout
    assert not out.exists()


def test_cifar_run_artifacts_reward_rule():
    base, disc = Path("base.pt"), Path("disc.pt")
    assert disc in cifar_run_artifacts(base, disc, "drl")  # a bare string must work too
    assert disc not in cifar_run_artifacts(base, disc, ("mmd", "energy"))
    with pytest.raises(ValueError):
        cifar_run_artifacts(base, None, "drl")


def test_cifar_run_artifacts_online_drl_makes_discriminator_optional():
    base, disc = Path("base.pt"), Path("disc.pt")
    assert disc not in cifar_run_artifacts(base, None, "drl", drl_mode="online")
    assert disc in cifar_run_artifacts(base, disc, "drl", drl_mode="online")
    with pytest.raises(ValueError):
        cifar_run_artifacts(base, None, "drl", drl_mode="static")
    with pytest.raises(ValueError):
        cifar_run_artifacts(base, disc, "drl", drl_mode="bogus")


def test_cifar_run_artifacts_eval_flag_controls_inception_ref():
    from drlft.artifacts import CIFAR_CACHE_INCEPTION_REF

    base = Path("base.pt")
    assert CIFAR_CACHE_INCEPTION_REF in cifar_run_artifacts(base, None, "mmd", eval=True)
    assert CIFAR_CACHE_INCEPTION_REF not in cifar_run_artifacts(base, None, "mmd", eval=False)


def test_run_cifar_grpo_dry_run_online_drl_prints_iterative(tmp_path: Path):
    out = tmp_path / "dry_run"
    cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "drl", "--dry_run",
           "--modes", "beta_iterative", "--out_dir", str(out)]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--drl_mode online" in r.stdout
    assert "--drl_kind nonsat" in r.stdout
    assert "--mode iterative" in r.stdout
    assert "--disc_path" not in r.stdout  # online DRL without a warm-start checkpoint
    assert not out.exists()  # dry runs must not create output directories


def test_run_cifar_grpo_static_drl_requires_disc_and_defaults_to_rkl(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    base_cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "drl",
                "--drl_mode", "static", "--dry_run", "--modes", "beta0",
                "--out_dir", str(tmp_path / "out")]
    missing = subprocess.run(base_cmd, cwd=root, capture_output=True, text=True, timeout=120)
    assert missing.returncode == 2
    assert "--disc is required" in missing.stderr

    disc = tmp_path / "disc.pt"
    disc.write_bytes(b"sentinel")
    r = subprocess.run(base_cmd + ["--disc", str(disc)], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--drl_kind rkl" in r.stdout
    assert f"--disc_path {disc}" in r.stdout


def test_launch_cifar_rerun_dry_run_writes_nothing(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "launch_cifar_rerun.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0

    base = tmp_path / "base.pt"
    base.write_bytes(b"sentinel")
    out = tmp_path / "out"
    env = os.environ | {"DRY_RUN": "1", "SKIP_DISC": "1", "BASE": str(base), "OUT": str(out)}
    r = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not out.exists()
    assert r.stdout.count("scripts/run_cifar_grpo.py") == 3
    for reward in ("drl", "mmd", "energy"):
        assert f"--out_dir {out}/{reward}" in r.stdout
    assert "--drl_mode online --drl_kind nonsat" in r.stdout
    assert "--modes beta0 beta_static beta_iterative" in r.stdout
    # The policy normalization and SDE protocol are explicit in the experiment command.
    assert "--logp_normalize sum" in r.stdout
    assert "--sigma_a 0.3" in r.stdout
    assert "--eval_steps_sde 10" in r.stdout
    # Base eval uses the same SDE-10/a=0.3 and ODE protocol, into the run root.
    assert r.stdout.count("scripts/eval_fm.py") == 2
    assert f"--out {out}/base_eval.jsonl" in r.stdout
    assert "--sampler sde" in r.stdout
    assert "--sampler dopri5" in r.stdout
    # Per-checkpoint evaluation is on by default.
    assert "--eval_all_checkpoints" in r.stdout


def test_launch_cifar_rerun_can_disable_eval_all_checkpoints(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "launch_cifar_rerun.sh"

    base = tmp_path / "base.pt"
    base.write_bytes(b"sentinel")
    out = tmp_path / "out"
    env = os.environ | {"DRY_RUN": "1", "SKIP_DISC": "1", "BASE": str(base), "OUT": str(out),
                        "EVAL_ALL_CHECKPOINTS": "0"}
    r = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--eval_all_checkpoints" not in r.stdout
    assert "eval_all: 0" in r.stdout


def test_launch_cifar_rerun_runs_one_mmd_experiment_per_kernel(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "launch_cifar_rerun.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0

    base = tmp_path / "base.pt"
    base.write_bytes(b"sentinel")
    out = tmp_path / "out"
    env = os.environ | {"DRY_RUN": "1", "SKIP_DISC": "1", "BASE": str(base), "OUT": str(out),
                        "REWARDS": "mmd", "MMD_KERNELS": "rbf imq", "MMD_P": "1", "MODES": "beta0"}
    r = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("scripts/run_cifar_grpo.py") == 2
    assert f"--out_dir {out}/mmd --reward mmd" in r.stdout
    assert f"--out_dir {out}/mmd_imq --reward mmd" in r.stdout
    assert "--mmd_kernel rbf" in r.stdout
    assert "--mmd_kernel imq" in r.stdout
    assert "--mmd_p 1" in r.stdout
    assert not out.exists()


def test_launch_cifar_kernels_preset_dry_run(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "launch_cifar_kernels.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0

    base = tmp_path / "base.pt"
    base.write_bytes(b"sentinel")
    out = tmp_path / "out"
    env = os.environ | {"DRY_RUN": "1", "SKIP_DISC": "1", "BASE": str(base), "OUT": str(out),
                        "MMD_KERNELS": "rbf imq", "MODES": "beta0"}
    r = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("scripts/run_cifar_grpo.py") == 2
    for sub in (f"{out}/mmd", f"{out}/mmd_imq"):
        assert f"--out_dir {sub} --reward mmd" in r.stdout
    assert "--mmd_kernel imq" in r.stdout
    assert "--modes beta0" in r.stdout
    assert not out.exists()


def test_run_cifar_grpo_no_save_weights_skips_eval(tmp_path: Path):
    out = tmp_path / "out"
    cmd = [sys.executable, "scripts/run_cifar_grpo.py", "--reward", "drl", "--dry_run",
           "--modes", "beta0", "--no-save_weights", "--out_dir", str(out)]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "note: --no-save_weights disables evaluation" in r.stdout
    assert r.stdout.count("--no-save_weights") == 2  # the note plus the forwarded training flag
    assert "scripts/eval_fm.py" not in r.stdout
    assert not out.exists()


def test_launch_cifar_drl_test_dry_run_writes_nothing(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "launch_cifar_drl_test.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0

    base = tmp_path / "base.pt"
    base.write_bytes(b"sentinel")
    out = tmp_path / "out"
    disc = tmp_path / "missing_disc.pt"
    env = os.environ | {"DRY_RUN": "1", "BASE": str(base), "OUT": str(out), "DISC": str(disc)}
    r = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not out.exists()
    # Only DRL is run, with the two completed beta modes, and no weights or evaluations.
    assert r.stdout.count("scripts/run_cifar_grpo.py") == 1
    assert "--reward drl" in r.stdout
    assert "--drl_mode online --drl_kind nonsat" in r.stdout
    assert "--modes beta0 beta_static" in r.stdout
    assert "--no-save_weights" in r.stdout
    assert "--skip_eval" in r.stdout
    assert "scripts/eval_fm.py" not in r.stdout
    assert "--disc " not in r.stdout  # absent warm start is skipped instead of training one
    assert "save_wts: 0" in r.stdout


def test_launch_cifar_rerun_save_weights_zero_is_metrics_only(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    base = tmp_path / "base.pt"
    base.write_bytes(b"sentinel")
    out = tmp_path / "out"
    env = os.environ | {"DRY_RUN": "1", "SKIP_DISC": "1", "BASE": str(base), "OUT": str(out),
                        "SAVE_WEIGHTS": "0"}
    r = subprocess.run(["bash", str(root / "scripts" / "launch_cifar_rerun.sh")], cwd=root,
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("--no-save_weights") == 3
    assert "scripts/eval_fm.py" not in r.stdout  # base eval is disabled too
    assert not out.exists()


def test_eval_cifar_curve_dry_run_and_truncation_guard(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "eval_cifar_curve.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0

    run_dir = tmp_path / "beta0"
    run_dir.mkdir()
    for step in (200, 400):
        (run_dir / f"ema_{step:07d}.pt").write_bytes(b"stub")
    out = run_dir / "eval_curve.jsonl"
    env = os.environ | {"DRY_RUN": "1"}
    r = subprocess.run(["bash", str(script), str(run_dir)], cwd=root, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not out.exists()
    assert "checkpoint looks truncated" in r.stderr
    assert "--sampler sde" in r.stdout
    assert "--sampler dopri5" in r.stdout
    assert "ema_0000200.pt" in r.stdout and "ema_0000400.pt" in r.stdout

    # A real run refuses truncated checkpoints before spending GPU time.
    r = subprocess.run(["bash", str(script), str(run_dir)], cwd=root, env=os.environ,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 1
    assert "checkpoint looks truncated" in r.stderr


def test_launch_cifar_rerun_can_skip_base_eval(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    base = tmp_path / "base.pt"
    base.write_bytes(b"sentinel")
    out = tmp_path / "out"
    env = os.environ | {"DRY_RUN": "1", "SKIP_DISC": "1", "BASE": str(base), "OUT": str(out),
                        "BASE_EVAL": "0"}
    r = subprocess.run(["bash", str(root / "scripts" / "launch_cifar_rerun.sh")], cwd=root, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "scripts/eval_fm.py" not in r.stdout
    assert not out.exists()
