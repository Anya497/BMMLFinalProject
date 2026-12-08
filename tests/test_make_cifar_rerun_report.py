"""Checks that the CIFAR 200k rerun report is reproducible from logs only."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_cifar_rerun_report.py"

EXPECTED_FIGURES = (
    "eval_dopri5_bars.png",
    "fid_heatmap.png",
    "training_rewards.png",
    "training_kl.png",
    "drl_discriminator.png",
    "precision_recall.png",
    "training_time.png",
    "base_fm_context.png",
)

EXPECTED_TABLES = (
    "summary.csv",
    "deltas.csv",
    "timing.csv",
    "base_eval.csv",
    "base_comparison.csv",
    "summary.tex",
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _eval_row(sampler: str, fid: float) -> dict:
    return {
        "ckpt": f"/tmp/{sampler}.pt",
        "step": 1000,
        "n": 100,
        "sampler": sampler,
        "sde_a": 0.3 if sampler == "sde" else None,
        "steps": 10 if sampler == "sde" else None,
        "seed": 0,
        "fid": fid,
        "fd_dino": fid * 20,
        "precision": 0.60 if sampler == "sde" else 0.65,
        "recall": 0.55 if sampler == "sde" else 0.58,
        "t_gen": 1.0 if sampler == "sde" else 90.0,
        "t_total": 2.0 if sampler == "sde" else 100.0,
    }


def _make_run(runs_root: Path, reward: str, mode: str, sde_fid: float, dopri_fid: float) -> None:
    mode_dir = runs_root / reward / mode
    train = [
        {"iter": 1, "seconds": 10.0, "reward_mean": -1.0, "kl": 0.0},
        {"iter": 2, "seconds": 20.0, "reward_mean": -0.5, "kl": 1.0},
    ]
    if mode == "beta_static":
        for row in train:
            row["kl"] = 1.0 + row["iter"]
    if reward == "drl":
        for row in train:
            row["disc_loss"] = 0.5
            row["disc_acc"] = 0.9
    _write_jsonl(mode_dir / "train.jsonl", train)
    _write_jsonl(mode_dir / "eval.jsonl", [_eval_row("sde", sde_fid), _eval_row("dopri5", dopri_fid)])


def _build_logs(root: Path) -> Path:
    runs_root = root / "runs" / "cifar_grpo_200k_rerun"
    _make_run(runs_root, "mmd", "beta0", 10.0, 6.0)
    _make_run(runs_root, "mmd", "beta_static", 11.0, 7.0)
    _make_run(runs_root, "drl", "beta0", 12.0, 8.0)
    _make_run(runs_root, "drl", "beta_static", 11.0, 7.0)
    # Unfinished mode: only the beginning of a log, no JSON artifacts.
    iterative = runs_root / "mmd" / "beta_iterative"
    iterative.mkdir(parents=True)
    (iterative / "train.log").write_text("iter 1\n", encoding="utf-8")
    # Same-protocol base eval: one dopri5 row.
    _write_jsonl(
        root / "runs" / "eval_base200k_n10000.jsonl",
        [
            {
                "ckpt": "/tmp/base.pt",
                "step": 200000,
                "n": 1000,
                "sampler": "dopri5",
                "sde_a": None,
                "steps": None,
                "seed": 0,
                "fid": 5.5,
                "fd_dino": 100.0,
                "precision": 0.70,
                "recall": 0.62,
                "t_gen": 80.0,
                "t_total": 90.0,
            }
        ],
    )
    _write_jsonl(
        root / "runs" / "fid_curve.jsonl",
        [
            {"step": 5000, "n": 5000, "fid": 50.0, "fd_dino": 900.0},
            {"step": 200000, "n": 5000, "fid": 9.5, "fd_dino": 136.0},
        ],
    )
    return runs_root


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            hasher.update(item.relative_to(path).as_posix().encode())
            hasher.update(item.read_bytes())
    return hasher.hexdigest()


def _run_report(root: Path, runs_root: Path, out_dir: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--repo-root", str(root),
         "--runs-root", str(runs_root), "--out-dir", str(out_dir), *extra],
        capture_output=True,
        text=True,
        check=False,
    )


def test_report_bundle_is_reproducible_from_logs(tmp_path: Path) -> None:
    runs_root = _build_logs(tmp_path)
    before = _digest(runs_root)
    out_dir = tmp_path / "presentation_200k"

    result = _run_report(tmp_path, runs_root, out_dir)
    assert result.returncode == 0, result.stderr

    report = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "β iterative" in report
    assert "не завершён" in report
    assert "dopri5" in report
    # The bundle is dopri5-only: no SDE analysis section or SDE figure.
    assert "## Качество: SDE" not in report
    assert "eval_sde_bars" not in report
    assert "sde_vs_dopri5" not in report
    # Base rows and comparisons are present.
    assert "Base FM 200k" in report
    assert "База 200k против лучшего GRPO" in report
    # Figures are embedded as data URIs by default.
    assert "data:image/png;base64," in report
    assert "](figures/" not in report

    for name in EXPECTED_TABLES:
        assert (out_dir / "tables" / name).exists(), name
    for name in EXPECTED_FIGURES:
        assert (out_dir / "figures" / name).exists(), name

    with (out_dir / "tables" / "summary.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        summary_rows = list(reader)
        assert "sampler" not in (reader.fieldnames or [])
    # 2 completed rewards × 2 modes + the base row; SDE rows are ignored.
    assert len(summary_rows) == 5
    assert {row["reward"] for row in summary_rows} == {"mmd", "drl", "base"}

    with (out_dir / "tables" / "deltas.csv").open(encoding="utf-8", newline="") as handle:
        delta_rows = list(csv.DictReader(handle))
    # 2 rewards × 4 metrics.
    assert len(delta_rows) == 8

    with (out_dir / "tables" / "timing.csv").open(encoding="utf-8", newline="") as handle:
        timing_rows = list(csv.DictReader(handle))
    # 2 completed rewards × 2 modes + the base row.
    assert len(timing_rows) == 5
    base_timing = next(row for row in timing_rows if row["reward"] == "base")
    assert base_timing["train_s"] == ""
    assert base_timing["dopri5_eval_s"] == "90.0"

    with (out_dir / "tables" / "base_eval.csv").open(encoding="utf-8", newline="") as handle:
        base_rows = list(csv.DictReader(handle))
    assert len(base_rows) == 1
    assert base_rows[0]["step"] == "200000"

    with (out_dir / "tables" / "base_comparison.csv").open(encoding="utf-8", newline="") as handle:
        comparison_rows = list(csv.DictReader(handle))
    assert len(comparison_rows) == 4

    tex = (out_dir / "tables" / "summary.tex").read_text(encoding="utf-8")
    assert "dopri5" not in tex
    assert "Base FM 200k" in tex

    # Raw logs must stay byte-for-byte identical.
    assert _digest(runs_root) == before


def test_no_embed_images_flag_links_figures(tmp_path: Path) -> None:
    runs_root = _build_logs(tmp_path)
    out_dir = tmp_path / "presentation_linked"

    result = _run_report(tmp_path, runs_root, out_dir, "--no-embed-images")
    assert result.returncode == 0, result.stderr

    report = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "data:image/png;base64," not in report
    assert "![dopri5 quality](figures/eval_dopri5_bars.png)" in report
