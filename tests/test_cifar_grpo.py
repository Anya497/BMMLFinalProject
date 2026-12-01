import subprocess
import sys
from pathlib import Path

import torch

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
