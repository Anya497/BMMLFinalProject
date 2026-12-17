"""Checks that the FID-vs-iteration report is reproducible from eval JSONL rows."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_eval_curve_report.py"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _row(sampler: str, step: int, fid: float) -> dict:
    return {
        "ckpt": f"/tmp/{sampler}_{step}.pt",
        "step": step,
        "n": 100,
        "sampler": sampler,
        "sde_a": 0.3 if sampler == "sde" else None,
        "steps": 10 if sampler == "sde" else None,
        "seed": 0,
        "fid": fid,
        "fd_dino": fid * 20,
        "precision": 0.60,
        "recall": 0.55,
    }


def test_make_eval_curve_report_writes_table_and_plot(tmp_path: Path):
    curve = tmp_path / "eval_curve.jsonl"
    base = tmp_path / "base_eval.jsonl"
    _write_jsonl(curve, [
        _row("sde", 200, 11.0), _row("sde", 400, 9.5), _row("dopri5", 200, 7.5), _row("dopri5", 400, 6.8),
    ])
    _write_jsonl(base, [_row("sde", 0, 10.8), _row("dopri5", 0, 6.2)])

    out_dir = tmp_path / "report"
    cmd = [sys.executable, str(SCRIPT), "--curve", str(curve), "--base", str(base),
           "--out-dir", str(out_dir), "--title", "Test curve"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "| sde | 200 |" in report
    assert "| dopri5 | 400 |" in report
    assert "-12.04%" in report  # sde 9.5 vs base 10.8
    assert "Best checkpoint" in report
    assert "best FID **6.800** at step **400**" in report
    assert (out_dir / "fid_curve.png").exists()
