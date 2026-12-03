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


def test_cifar_grpo_argparse_smoke():
    cmd = [sys.executable, "scripts/train_cifar_grpo.py", "--help"]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0
    assert "--beta" in r.stdout
    assert "--reward" in r.stdout
    assert "--per_step_backward" in r.stdout
    assert "--no-per_step_backward" in r.stdout


def _load_script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_cifar_night_requires_discriminator_only_for_drl():
    from types import SimpleNamespace

    mod = _load_script("run_cifar_night")
    args = dict(base=Path("base.pt"), disc=Path("disc.pt"))
    assert Path("disc.pt") not in mod.required_artifacts(SimpleNamespace(reward="mmd", **args))
    assert Path("disc.pt") not in mod.required_artifacts(SimpleNamespace(reward="energy", **args))
    assert Path("disc.pt") in mod.required_artifacts(SimpleNamespace(reward="drl", **args))


def test_run_cifar_night_dry_run_writes_nothing(tmp_path: Path):
    out = tmp_path / "existing_run"
    out.mkdir()
    summary = out / "night_summary.json"
    summary.write_text("sentinel")
    cmd = [sys.executable, "scripts/run_cifar_night.py", "--reward", "mmd", "--dry_run",
           "--modes", "beta0", "--out_dir", str(out)]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert summary.read_text() == "sentinel"
    assert [p.name for p in out.iterdir()] == ["night_summary.json"]


def test_cifar_run_artifacts_reward_rule():
    base, disc = Path("base.pt"), Path("disc.pt")
    assert disc in cifar_run_artifacts(base, disc, "drl")  # a bare string must work too
    assert disc not in cifar_run_artifacts(base, disc, ("mmd", "energy"))
    with pytest.raises(ValueError):
        cifar_run_artifacts(base, None, "drl")
