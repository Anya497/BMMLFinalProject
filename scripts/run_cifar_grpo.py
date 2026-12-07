"""Sequential overnight CIFAR-10 Flow-GRPO run (GRPO.md item 4).

Runs one reward (DRL, MMD or Energy) on the 20k base for beta=0, then beta>0 (static or
iterative anchor), then evaluates each final checkpoint with the SDE-10/a=0.3 policy
sampler and ODE-100. For several rewards, run this script once per reward (with different
--reward and --out_dir) so runs do not overwrite each other.

Designed for a GPU box (Kaggle/Colab). On CPU it refuses to start unless --allow_cpu.

Prerequisites (place in the repo root):
  checkpoints/fm_cifar/ema_0020000.pt
  checkpoints/disc/base20k.pt
  cache/cifar10_train_dino.pt
  cache/cifar10_train_inception_ref.pt

Example (GPU):
  uv run python scripts/run_cifar_grpo.py --modes beta0 beta_static --iters 1000 --eval_n 10000
  uv run python scripts/run_cifar_grpo.py --dry_run            # print commands only
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from drlft.artifacts import cifar_run_artifacts

ROOT = Path(__file__).resolve().parents[1]


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def required_artifacts(args) -> list[Path]:
    return cifar_run_artifacts(args.base, args.disc, (args.reward,))


def preflight(args) -> None:
    missing = [str(p) for p in required_artifacts(args) if not (ROOT / p).exists()]
    if missing:
        raise SystemExit("missing artifacts:\n  " + "\n  ".join(missing))
    if not args.dry_run and not args.allow_cpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available on this machine; use --allow_cpu only for a tiny smoke run, "
                             "not for the overnight experiment.")
    # Rough checkpoint footprint: 2 x 35.7M fp32 per file (ema + model).
    n_saves = args.iters // max(args.save_every, 1) + 2
    need = n_saves * 2 * 35.7e6 * 4 / 1e9 * len(args.modes)
    have = free_gb(ROOT)
    print(f"disk: {have:.1f} GB free, estimated checkpoints ~{need:.1f} GB")
    if have < need + 2:
        msg = f"not enough disk: need ~{need + 2:.1f} GB, have {have:.1f} GB"
        if args.dry_run:
            print("warning: " + msg)
        else:
            raise SystemExit(msg)


def run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$ " + " ".join(cmd), flush=True)
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def mode_args(mode: str) -> list[str]:
    if mode == "beta0":
        return ["--beta", "0.0"]
    if mode == "beta_static":
        return ["--beta", "0.01", "--mode", "static"]
    if mode == "beta_iterative":
        return ["--beta", "0.01", "--mode", "iterative"]
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("checkpoints/fm_cifar/ema_0020000.pt"))
    ap.add_argument("--disc", type=Path, default=Path("checkpoints/disc/base20k.pt"))
    ap.add_argument("--out_dir", type=Path, default=Path("runs/cifar_grpo_20k"))
    ap.add_argument("--modes", nargs="+", choices=["beta0", "beta_static", "beta_iterative"],
                    default=["beta0", "beta_static"])
    ap.add_argument("--reward", choices=["drl", "mmd", "energy"], default="drl")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n_steps", type=int, default=10)
    ap.add_argument("--sigma_a", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--ppo_epochs", type=int, default=4)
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
    ap.add_argument("--resume", action="store_true", help="skip modes whose last.pt already exists")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()

    preflight(args)
    out_root = ROOT / args.out_dir
    summary = []
    t_all = time.time()

    for mode in args.modes:
        run_dir = out_root / mode
        if not args.dry_run:  # a dry run must not create output directories
            run_dir.mkdir(parents=True, exist_ok=True)
        last_ckpt = run_dir / "last.pt"
        if args.resume and last_ckpt.exists():
            print(f"[{mode}] skip training (resume, {last_ckpt} exists)", flush=True)
        else:
            cmd = [
                sys.executable, str(ROOT / "scripts/train_cifar_grpo.py"),
                "--base", str(args.base), "--reward", args.reward,
                "--disc_path", str(args.disc),
                "--iters", str(args.iters), "--batch", str(args.batch),
                "--n_steps", str(args.n_steps), "--sigma_a", str(args.sigma_a),
                "--ppo_epochs", str(args.ppo_epochs), "--lr", str(args.lr),
                "--beta", str(args.beta if mode != "beta0" else 0.0),
                "--logp_normalize", args.logp_normalize,
                "--per_step_backward" if args.per_step_backward else "--no-per_step_backward",
                "--save_every", str(args.save_every), "--log_every", str(args.log_every),
                "--out_dir", str(run_dir),
            ]
            if mode != "beta0":
                cmd += ["--mode", "iterative" if mode == "beta_iterative" else "static",
                        "--anchor_refresh", str(args.anchor_refresh)]
            if args.dry_run:
                print("$ " + " ".join(cmd))
            else:
                st = time.time()
                rc = run(cmd, run_dir / "train.log")
                summary.append({"mode": mode, "train_rc": rc, "train_seconds": time.time() - st})
                if rc != 0:
                    print(f"[{mode}] training failed rc={rc}; see {run_dir/'train.log'}", flush=True)
                    continue

        if args.skip_eval:
            continue
        if not last_ckpt.exists() and not args.dry_run:
            print(f"[{mode}] no {last_ckpt}; skip eval", flush=True)
            continue
        eval_out = run_dir / "eval.jsonl"
        for sampler, steps in (("sde", args.eval_steps_sde), ("ode", args.eval_steps_ode)):
            cmd = [
                sys.executable, str(ROOT / "scripts/eval_fm.py"),
                "--ckpt", str(last_ckpt), "--n", str(args.eval_n), "--steps", str(steps),
                "--sampler", sampler, "--sde_a", str(args.sigma_a), "--out", str(eval_out),
            ]
            if args.dry_run:
                print("$ " + " ".join(cmd))
                continue
            st = time.time()
            rc = run(cmd, run_dir / "eval.log")
            summary.append({"mode": mode, "sampler": sampler, "eval_rc": rc, "eval_seconds": time.time() - st})

    if not args.dry_run:
        payload = {"args": vars(args) | {"base": str(args.base), "disc": str(args.disc),
                                         "out_dir": str(args.out_dir)},
                   "runs": summary, "seconds": time.time() - t_all}
        (out_root / "night_summary.json").write_text(json.dumps(payload, indent=2, default=str))
        print(f"done in {time.time()-t_all:.1f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
