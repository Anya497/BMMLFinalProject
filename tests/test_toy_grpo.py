import json
import subprocess
import sys
from pathlib import Path


def test_train_toy_grpo_smoke(tmp_path: Path):
    out = tmp_path / "toy.json"
    cmd = [
        sys.executable,
        "scripts/train_toy_grpo.py",
        "--dataset", "gmm8",
        "--reward", "mmd",
        "--mode", "beta0",
        "--base_step", "1000",
        "--iters", "5",
        "--batch", "32",
        "--eval_every", "5",
        "--n_eval", "64",
        "--n_ref", "128",
        "--out", str(out),
    ]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    data = json.loads(out.read_text())
    assert "history" in data
    assert data["eval_final"]["iter"] == 5
