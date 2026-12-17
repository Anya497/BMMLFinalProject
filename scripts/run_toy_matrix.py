"""Run the full 3x3x3 toy GRPO matrix from notes/GRPO.md item 3.

Each run writes metrics JSON, log, and (optionally) model checkpoints.
Pass --out_dir to keep runs from different batches separate.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["gmm8", "checkerboard", "moons"]
REWARDS = ["mmd", "energy", "drl"]
MODES = ["beta0", "beta_static", "beta_iterative"]


def write_results_md(run_dir: Path) -> None:
    res = {}
    for f in glob.glob(str(run_dir / "*.json")):
        if os.path.basename(f) == "summary.jsonl":
            continue
        d = json.load(open(f))
        res[os.path.basename(f)[:-5]] = (d["history"][0], d["history"][-1])

    def cell(name, key, fmt):
        a, b = res[name]
        s = fmt.format(a[key]) + "→" + fmt.format(b[key])
        if key == "w2" and b[key] > 5 * a[key]:
            s += " ⚠️"
        return s

    lines = [
        "# Toy GRPO matrix results\n",
        "Data-vs-data floors (runs/toy_base.json): gmm8 W2=0.177; checkerboard W2=0.105; moons W2=0.092.",
        "DRL runs diverge (reward hacking); β>0 static slows it but does not fix it.\n",
    ]
    for key, fmt in (("w2", "{:.3f}"), ("mmd2", "{:.5f}")):
        lines.append(f"## {'W2' if key == 'w2' else 'MMD²'} (start → final)\n")
        lines.append("| dataset | reward | β=0 | β static | β iterative |")
        lines.append("|---|---|---:|---:|---:|")
        for ds in DATASETS:
            for rew in REWARDS:
                cells = [cell(f"{ds}_{rew}_{m}", key, fmt) for m in MODES]
                lines.append(f"| {ds} | {rew} | " + " | ".join(cells) + " |")
        lines.append("")
    (run_dir / "results.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=ROOT / "runs" / "toy_grpo_matrix")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=0, help="0 = only final model checkpoint")
    ap.add_argument("--no_ckpt", action="store_true", help="disable model checkpoint saving")
    args = ap.parse_args()

    run_dir = args.out_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.jsonl"

    for i, (ds, rew, mode) in enumerate(((d, r, m) for d in DATASETS for r in REWARDS for m in MODES), 1):
        name = f"{ds}_{rew}_{mode}"
        out = run_dir / f"{name}.json"
        log = run_dir / f"{name}.log"
        ckpt_dir = run_dir / "checkpoints" / name
        if out.exists() and out.stat().st_size > 100:
            print(f"[{i}/27] skip {name} (exists)", flush=True)
            continue
        cmd = [
            sys.executable, str(ROOT / "scripts/train_toy_grpo.py"),
            "--dataset", ds, "--reward", rew, "--mode", mode,
            "--base_step", "1000", "--iters", str(args.iters), "--batch", str(args.batch),
            "--n_steps", "10", "--sigma_a", "0.3", "--ppo_epochs", "4", "--lr", "1e-5",
            "--beta", "0.01", "--anchor_refresh", "100",
            "--eval_every", str(args.eval_every), "--n_eval", "1000", "--n_ref", "4096",
            "--seed", "0", "--out", str(out),
        ]
        if not args.no_ckpt:
            cmd += ["--ckpt_dir", str(ckpt_dir), "--save_every", str(args.save_every)]

        print(f"[{i}/27] start {name}", flush=True)
        st = time.time()
        with open(log, "w") as lf:
            r = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - st
        status = "ok" if r.returncode == 0 and out.exists() else "failed"
        print(f"[{i}/27] {status} {name} in {dt:.1f}s", flush=True)
        with open(summary_path, "a") as sf:
            sf.write(json.dumps({"name": name, "status": status, "seconds": dt, "returncode": r.returncode}) + "\n")

    write_results_md(run_dir)
    print(f"matrix done: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
