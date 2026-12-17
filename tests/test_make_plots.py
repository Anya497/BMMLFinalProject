"""Checks that the presentation bundle is reproducible from the saved logs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_plots.py"

pytestmark = pytest.mark.skipif(
    not (ROOT / "runs" / "toy_grpo_matrix").exists(),
    reason="experiment logs are not present in this checkout",
)
EXPECTED_FIGURES = (
    "toy_dynamics_w2.png",
    "toy_dynamics_mmd2.png",
    "toy_final_w2.png",
    "cifar_reward_kl.png",
    "cifar_quality_before_after.png",
    "cifar_sampler_comparison.png",
    "cifar_base_fm_curve.png",
)


def test_toy_table_matches_saved_metrics():
    payload = json.loads((ROOT / "runs/toy_grpo_matrix/gmm8_mmd_beta0.json").read_text())
    text = (ROOT / "runs/toy_grpo_matrix/results.md").read_text()
    row = next(line for line in text.splitlines() if line.startswith("| gmm8 | mmd |"))
    cell = [part.strip() for part in row.strip("|").split("|")][2].replace(" ", "")
    expected = (
        f"{payload['eval_initial']['w2']:.3g}→{payload['eval_final']['w2']:.3g}"
    )
    assert cell == expected


@pytest.mark.skipif(
    not (ROOT / "runs" / "cifar_grpo_20k").exists(),
    reason="logs of the 20k-base CIFAR grid are not present in this checkout",
)
def test_generator_is_deterministic(tmp_path):
    out = tmp_path / "presentation"

    def run() -> None:
        subprocess.run(
            [sys.executable, str(SCRIPT), "--repo-root", str(ROOT), "--out-dir", str(out)],
            check=True,
            capture_output=True,
            text=True,
        )

    run()
    report = out / "README.md"
    assert report.exists()
    first_report = report.read_bytes()
    for name in EXPECTED_FIGURES:
        path = out / "figures" / name
        assert path.exists(), f"missing figure: {name}"
        assert path.stat().st_size > 1000, f"empty figure: {name}"

    run()
    assert report.read_bytes() == first_report
