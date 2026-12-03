"""Run CIFAR-10 Flow-GRPO with the batch-dependent MMD and Energy rewards.

MMD/Energy rewards are estimated *within* the rollout batch, so they need a larger batch than the
DRL run to be useful. The old GRPOTrainer kept one UNet activation graph per trained SDE step (nine
for ``n_steps=10``); ``--per_step_backward`` (default) keeps one graph at a time, which makes batch
64 fit on a normal GPU while leaving the update mathematically unchanged.

This script fans out over rewards (default ``mmd energy``) and beta modes (default ``beta0
beta_static``), giving every run its own directory::

    runs/cifar_grpo_mmd_energy_20k/<reward>/<mode>/

It forwards training and evaluation to ``scripts/run_cifar_night.py`` so there is one implementation
of the per-mode run/eval sequence. Existing runs (``runs/cifar_grpo_20k`` etc.) are never touched.

Usage:
  uv run python scripts/run_cifar_mmd_energy.py --print_memory --batch 64
  uv run python scripts/run_cifar_mmd_energy.py --dry_run
  uv run python scripts/run_cifar_mmd_energy.py --batch 64 --iters 1000

Memory numbers are estimates calibrated to the known T4 behaviour (batch 16 used ~8.7 GB, batch 32
OOMed at 15 GB). The authoritative value is ``gpu_peak_reserved_gb`` in the first ``train.jsonl``
rows written by ``scripts/train_cifar_grpo.py``; the preflight refuses to start when the estimate
does not fit in currently free GPU memory (override with ``--force``).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from drlft.artifacts import cifar_run_artifacts

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("runs/cifar_grpo_mmd_energy_20k")

# Rough peak-memory model (GB). Fixed fp32 state: 35.7M params, gradients, AdamW moments, reward
# feature extractor, optional frozen reference, CUDA context/workspace. Activation cost per sample
# per live UNet graph comes from the CPU saved-tensor measurement (0.20 GB at B=1, 0.26 GB at B=2)
# and reproduces the T4 observation: 1.2 + 9*0.05*16 = 8.4 GB (ran), 1.2 + 9*0.05*32 = 15.6 GB (OOM).
FIXED_GB = 1.2
ACT_GB_PER_SAMPLE_PER_GRAPH = 0.05
REF_GB = 0.15
HEADROOM = 1.3
CHECKPOINT_GB = 2 * 35.7e6 * 4 / 1e9  # ema + model, fp32


def estimate_peak_gb(batch: int, *, per_step_backward: bool = True, use_ref: bool = False,
                     n_steps: int = 10) -> float:
    """Conservative peak GPU memory estimate for one training run, in GB."""
    graphs = 1 if per_step_backward else max(n_steps - 1, 1)
    return FIXED_GB + graphs * ACT_GB_PER_SAMPLE_PER_GRAPH * batch + (REF_GB if use_ref else 0.0)


def recommended_gpu_gb(estimate_gb: float) -> int:
    """Round the estimate with headroom up to a common GPU size (multiples of 4 GB)."""
    return max(4, math.ceil(estimate_gb * HEADROOM / 4) * 4)


def memory_table(batches: tuple[int, ...] = (16, 32, 64, 128, 256), n_steps: int = 10) -> list[dict]:
    """Rows for the printed table: old single-backward path vs per-step path."""
    rows = []
    for b in batches:
        old = estimate_peak_gb(b, per_step_backward=False, use_ref=True, n_steps=n_steps)
        step0 = estimate_peak_gb(b, per_step_backward=True, use_ref=False, n_steps=n_steps)
        stepb = estimate_peak_gb(b, per_step_backward=True, use_ref=True, n_steps=n_steps)
        rows.append(dict(batch=b, old=old, step_beta0=step0, step_beta=stepb,
                         recommended=recommended_gpu_gb(stepb)))
    return rows


def format_memory_table(rows: list[dict]) -> str:
    lines = [
        "batch | old path (single backward) | per-step beta=0 | per-step beta>0 | recommended GPU",
        "-----:|--------------------------:|---------------:|----------------:|---------------:",
    ]
    for r in rows:
        lines.append(f"{r['batch']:>5} | {r['old']:>17.1f} GB | {r['step_beta0']:>13.1f} GB | "
                     f"{r['step_beta']:>14.1f} GB | {r['recommended']:>10} GB")
    return "\n".join(lines)


def reward_out_dir(out_root: Path, reward: str) -> Path:
    return out_root / reward


def build_child_cmd(args, reward: str) -> list[str]:
    """Command for one reward; ``run_cifar_night.py`` writes ``<out_root>/<reward>/<mode>``."""
    cmd = [
        sys.executable, str(ROOT / "scripts/run_cifar_night.py"),
        "--base", str(args.base), "--disc", str(args.disc), "--reward", reward,
        "--out_dir", str(reward_out_dir(args.out_dir, reward)),
        "--modes", *args.modes,
        "--iters", str(args.iters), "--batch", str(args.batch),
        "--n_steps", str(args.n_steps), "--sigma_a", str(args.sigma_a),
        "--ppo_epochs", str(args.ppo_epochs), "--lr", str(args.lr), "--beta", str(args.beta),
        "--anchor_refresh", str(args.anchor_refresh), "--logp_normalize", args.logp_normalize,
        "--per_step_backward" if args.per_step_backward else "--no-per-step_backward",
        "--save_every", str(args.save_every), "--log_every", str(args.log_every),
        "--eval_n", str(args.eval_n), "--eval_steps_ode", str(args.eval_steps_ode),
        "--eval_steps_sde", str(args.eval_steps_sde),
    ]
    if args.skip_eval:
        cmd.append("--skip_eval")
    if args.resume:
        cmd.append("--resume")
    if args.allow_cpu:
        cmd.append("--allow_cpu")
    return cmd


def required_artifacts(args) -> list[Path]:
    return cifar_run_artifacts(args.base, args.disc, args.rewards)


def gpu_memory_gb() -> tuple[float, float] | None:
    import torch

    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return free / 1e9, total / 1e9


def preflight(args) -> dict:
    """Validate artifacts, disk, and GPU memory. Returns the memory facts for the summary."""
    missing = [str(p) for p in required_artifacts(args) if not (ROOT / p).exists()]
    if missing and not args.dry_run:
        raise SystemExit("missing artifacts:\n  " + "\n  ".join(missing))
    if missing:
        print("warning: dry run with missing artifacts:\n  " + "\n  ".join(missing), flush=True)

    use_ref = any(m != "beta0" for m in args.modes)
    est = estimate_peak_gb(args.batch, per_step_backward=args.per_step_backward,
                           use_ref=use_ref, n_steps=args.n_steps)
    print(f"memory estimate: batch={args.batch}, per_step_backward={args.per_step_backward}, "
          f"beta>0={use_ref} -> ~{est:.1f} GB peak", flush=True)

    n_saves = args.iters // max(args.save_every, 1) + 2
    need_disk = len(args.rewards) * len(args.modes) * n_saves * CHECKPOINT_GB * 1.1
    have_disk = shutil.disk_usage(ROOT).free / 1e9
    print(f"disk: {have_disk:.1f} GB free, estimated checkpoints ~{need_disk:.1f} GB", flush=True)
    if have_disk < need_disk + 2 and not args.dry_run:
        raise SystemExit(f"not enough disk: need ~{need_disk + 2:.1f} GB, have {have_disk:.1f} GB")

    facts = dict(estimate_gb=est, use_ref=use_ref, disk_free_gb=have_disk, disk_need_gb=need_disk)
    mem = gpu_memory_gb()
    if mem is None:
        if not (args.dry_run or args.allow_cpu):
            raise SystemExit("CUDA is not available; use --dry_run or --allow_cpu for a smoke run")
        print("CUDA is not available; skipping the GPU-memory check", flush=True)
        return facts

    free_gb, total_gb = mem
    facts.update(gpu_free_gb=free_gb, gpu_total_gb=total_gb)
    print(f"GPU: {free_gb:.1f} GB free of {total_gb:.1f} GB", flush=True)
    if est * 1.1 > free_gb:
        msg = (f"estimate ~{est:.1f} GB (x1.1 = {est * 1.1:.1f} GB) exceeds {free_gb:.1f} GB free; "
               f"lower --batch or free the GPU")
        if args.force or args.dry_run:
            print("warning: " + msg, flush=True)
        else:
            raise SystemExit(msg + " (override with --force)")
    return facts


def run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$ " + " ".join(cmd), flush=True)
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("checkpoints/fm_cifar/ema_0020000.pt"))
    ap.add_argument("--disc", type=Path, default=Path("checkpoints/disc/base20k.pt"))
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--rewards", nargs="+", choices=["mmd", "energy"], default=["mmd", "energy"])
    ap.add_argument("--modes", nargs="+", choices=["beta0", "beta_static", "beta_iterative"],
                    default=["beta0", "beta_static"])
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64, help="rollout batch; 64 is the recommended normal batch")
    ap.add_argument("--n_steps", type=int, default=10)
    ap.add_argument("--sigma_a", type=float, default=0.3)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.01, help="KL coefficient for beta_* modes")
    ap.add_argument("--anchor_refresh", type=int, default=200)
    ap.add_argument("--logp_normalize", choices=["sum", "mean"], default="sum")
    ap.add_argument("--per_step_backward", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_n", type=int, default=10000)
    ap.add_argument("--eval_steps_ode", type=int, default=100)
    ap.add_argument("--eval_steps_sde", type=int, default=10)
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="forward --resume to run_cifar_night.py (skip modes whose last.pt exists)")
    ap.add_argument("--force", action="store_true", help="start even if the memory estimate does not fit")
    ap.add_argument("--print_memory", action="store_true", help="print the estimate table and exit")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()

    if args.print_memory:
        use_ref = any(m != "beta0" for m in args.modes)
        print(format_memory_table(memory_table(n_steps=args.n_steps)), flush=True)
        print(f"\nrequested batch={args.batch} -> ~"
              f"{estimate_peak_gb(args.batch, per_step_backward=args.per_step_backward, use_ref=use_ref, n_steps=args.n_steps):.1f} GB "
              f"(per_step_backward={args.per_step_backward}, beta>0={use_ref})", flush=True)
        return

    out_root = ROOT / args.out_dir
    if out_root.is_file():
        raise SystemExit(f"{out_root} is a file, not a directory")
    if out_root.is_dir() and any(out_root.iterdir()) and not (args.resume or args.dry_run):
        raise SystemExit(f"{out_root} already exists and is not empty; use --resume or another --out_dir")

    facts = preflight(args)

    summary, t_all = [], time.time()
    for reward in args.rewards:
        cmd = build_child_cmd(args, reward)
        if args.dry_run:
            print("$ " + " ".join(cmd), flush=True)
            continue
        st = time.time()
        rc = run(cmd, reward_out_dir(out_root, reward) / "runner.log")
        summary.append({"reward": reward, "rc": rc, "seconds": time.time() - st})
        if rc != 0:
            print(f"[{reward}] failed rc={rc}; see {reward_out_dir(out_root, reward) / 'runner.log'}", flush=True)
            break

    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        payload = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   "memory": facts, "runs": summary, "seconds": time.time() - t_all}
        (out_root / "run_summary.json").write_text(json.dumps(payload, indent=2))
        print(f"done in {time.time() - t_all:.1f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
