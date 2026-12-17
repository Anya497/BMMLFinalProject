"""Sequential CIFAR-10 Flow-GRPO run (notes/GRPO.md item 4).

Runs one reward (DRL, MMD or Energy) on the chosen base for beta=0, then beta>0 (static or
iterative anchor), then evaluates each final checkpoint once with the SDE-10/a=0.3 policy
sampler and once with the deterministic ODE sampler (Dormand-Prince by default, ``--eval_sampler_ode``
switches back to Euler). By default only the final ``last.pt`` of each mode is evaluated; pass
``--eval_all_checkpoints`` to evaluate every saved ``ema_*.pt`` into ``eval_curve.jsonl`` instead.
For several rewards, run this script once per reward (with different
--reward and --out_dir) so runs do not overwrite each other; the top-level
``scripts/launch_cifar_rerun.sh`` does exactly that for the full experiment grid.

DRL defaults to ``--drl_mode online``: the discriminator MLP is updated during GRPO and the
reward is the non-saturating ``log D``. Pass ``--drl_mode static`` for the old one-shot
discriminator. ``--disc`` is required for static DRL and is an optional warm start for online DRL.

``--no-save_weights`` is a metrics-only mode intended for quick fix checks: it forwards
``--no-save_weights`` to training and disables evaluation, because there is no checkpoint to
load. ``train.jsonl`` and ``night_summary.json`` are still written.

Designed for a GPU box (Kaggle/Colab). On CPU it refuses to start unless --allow_cpu.

Prerequisites (place in the repo root):
  checkpoints/fm_cifar/ema_0200000.pt
  checkpoints/disc/base200k.pt        (only for DRL; optional warm start in online mode)
  cache/cifar10_train_dino.pt
  cache/cifar10_train_inception_ref.pt

Example (GPU):
  uv run python scripts/run_cifar_grpo.py --reward drl --drl_mode online \
      --disc checkpoints/disc/base200k.pt --modes beta0 beta_static beta_iterative --iters 1000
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
from drlft.rewards import MMD_KERNELS

ROOT = Path(__file__).resolve().parents[1]


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def required_artifacts(args) -> list[Path]:
    return cifar_run_artifacts(args.base, args.disc, (args.reward,), drl_mode=args.drl_mode,
                               eval=not getattr(args, "skip_eval", False))


def preflight(args) -> None:
    missing = [str(p) for p in required_artifacts(args) if not (ROOT / p).exists()]
    if missing:
        msg = "missing artifacts:\n  " + "\n  ".join(missing)
        if args.dry_run:  # dry runs only inspect the command grid; a real run still fails below
            print("warning: " + msg)
        else:
            raise SystemExit(msg)
    if not args.dry_run and not args.allow_cpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available on this machine; use --allow_cpu only for a tiny smoke run, "
                             "not for the overnight experiment.")
    # Rough checkpoint footprint: 2 x 35.7M fp32 per file (ema + model).
    n_saves = args.iters // max(args.save_every, 1) + 2 if args.save_weights else 0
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
    ap.add_argument("--base", type=Path, default=Path("checkpoints/fm_cifar/ema_0200000.pt"))
    ap.add_argument("--disc", type=Path, default=None,
                    help="discriminator checkpoint; required for static DRL, optional warm start for online DRL")
    ap.add_argument("--drl_mode", choices=["static", "online"], default="online")
    ap.add_argument("--drl_kind", choices=["rkl", "js", "nonsat", "chi2"], default=None,
                    help="logit -> reward transform; default: nonsat for online DRL, rkl for static")
    ap.add_argument("--drl_clip", type=float, default=None)
    ap.add_argument("--disc_lr", type=float, default=1e-4)
    ap.add_argument("--disc_steps", type=int, default=1)
    ap.add_argument("--disc_bs", type=int, default=256)
    ap.add_argument("--disc_replay", type=int, default=4)
    ap.add_argument("--disc_wd", type=float, default=1e-4)
    ap.add_argument("--disc_hidden", type=int, default=512)
    ap.add_argument("--disc_depth", type=int, default=3)
    ap.add_argument("--disc_dropout", type=float, default=0.1)
    ap.add_argument("--out_dir", type=Path, default=Path("runs/cifar_grpo_200k_rerun"))
    ap.add_argument("--modes", nargs="+", choices=["beta0", "beta_static", "beta_iterative"],
                    default=["beta0", "beta_static"])
    ap.add_argument("--reward", choices=["drl", "mmd", "energy"], default="drl")
    ap.add_argument("--mmd_kernel", choices=list(MMD_KERNELS), default="rbf",
                    help="MMD radial kernel; heavy-tailed variants keep reward signal for far features")
    ap.add_argument("--mmd_scales", nargs="+", type=float, default=[0.5, 1.0, 2.0],
                    help="MMD multi-kernel length multipliers")
    ap.add_argument("--mmd_bandwidth", type=float, default=None,
                    help="MMD kernel length; default = median pairwise reference distance")
    ap.add_argument("--mmd_n_ref", type=int, default=5000, help="MMD reference subsample per call")
    ap.add_argument("--mmd_beta", type=float, default=0.5, help="IMQ tail exponent beta > 0")
    ap.add_argument("--mmd_alpha", type=float, default=1.0, help="RQ scale-mixture shape alpha > 0")
    ap.add_argument("--mmd_p", type=int, choices=[1, 2], default=2, help="Laplacian pairwise norm p")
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
    ap.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=True,
                    help="save checkpoints; --no-save_weights keeps only logs and forces --skip_eval")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_n", type=int, default=10000)
    ap.add_argument("--eval_sampler_ode", choices=["dopri5", "ode"], default="dopri5",
                    help="deterministic ODE sampler for evaluation: adaptive dopri5 (default) or fixed-step Euler")
    ap.add_argument("--eval_steps_ode", type=int, default=100,
                    help="Euler steps; ignored by dopri5, whose NFE is adaptive")
    ap.add_argument("--eval_steps_sde", type=int, default=10)
    ap.add_argument("--eval_all_checkpoints", action="store_true",
                    help="after training, evaluate every saved ema_*.pt into eval_curve.jsonl (FID curve)")
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip modes whose last.pt already exists")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()
    if args.reward == "drl" and args.drl_mode == "static" and args.disc is None:
        ap.error("--disc is required for --drl_mode static")
    if args.reward == "drl" and args.drl_kind is None:
        args.drl_kind = "nonsat" if args.drl_mode == "online" else "rkl"
    if not args.save_weights and not args.skip_eval:
        print("note: --no-save_weights disables evaluation (no checkpoint is written)", flush=True)
        args.skip_eval = True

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
                "--iters", str(args.iters), "--batch", str(args.batch),
                "--n_steps", str(args.n_steps), "--sigma_a", str(args.sigma_a),
                "--ppo_epochs", str(args.ppo_epochs), "--lr", str(args.lr),
                "--beta", str(args.beta if mode != "beta0" else 0.0),
                "--logp_normalize", args.logp_normalize,
                "--per_step_backward" if args.per_step_backward else "--no-per_step_backward",
                "--save_every", str(args.save_every), "--log_every", str(args.log_every),
                "--save_weights" if args.save_weights else "--no-save_weights",
                "--out_dir", str(run_dir),
            ]
            if args.reward == "drl":
                if args.disc is not None:
                    cmd += ["--disc_path", str(args.disc)]
                cmd += ["--drl_mode", args.drl_mode, "--drl_kind", args.drl_kind]
                if args.drl_clip is not None:
                    cmd += ["--drl_clip", str(args.drl_clip)]
                cmd += ["--disc_lr", str(args.disc_lr), "--disc_steps", str(args.disc_steps),
                        "--disc_bs", str(args.disc_bs), "--disc_replay", str(args.disc_replay),
                        "--disc_wd", str(args.disc_wd), "--disc_hidden", str(args.disc_hidden),
                        "--disc_depth", str(args.disc_depth), "--disc_dropout", str(args.disc_dropout)]
            if args.reward == "mmd":
                cmd += ["--mmd_kernel", args.mmd_kernel,
                        "--mmd_scales", *[str(s) for s in args.mmd_scales],
                        "--mmd_n_ref", str(args.mmd_n_ref), "--mmd_beta", str(args.mmd_beta),
                        "--mmd_alpha", str(args.mmd_alpha), "--mmd_p", str(args.mmd_p)]
                if args.mmd_bandwidth is not None:
                    cmd += ["--mmd_bandwidth", str(args.mmd_bandwidth)]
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
        curve_out = run_dir / "eval_curve.jsonl"
        if args.eval_all_checkpoints:
            # One evaluation per saved checkpoint (the final save is the last ema_*.pt). A dry run
            # cannot glob real files, so show the command with the literal pattern.
            ckpts = [run_dir / "ema_*.pt"] if args.dry_run else sorted(run_dir.glob("ema_*.pt"))
            ckpts = ckpts or [last_ckpt]
            eval_jobs = [(ckpts, curve_out)]
        else:
            eval_jobs = [([last_ckpt], eval_out)]
        for ckpts, out_path in eval_jobs:
            for sampler, steps in (("sde", args.eval_steps_sde),
                                   (args.eval_sampler_ode, args.eval_steps_ode)):
                cmd = [
                    sys.executable, str(ROOT / "scripts/eval_fm.py"),
                    "--ckpt", *[str(ck) for ck in ckpts], "--n", str(args.eval_n),
                    "--steps", str(steps), "--sampler", sampler, "--sde_a", str(args.sigma_a),
                    "--out", str(out_path),
                ]
                if args.dry_run:
                    print("$ " + " ".join(cmd))
                    continue
                st = time.time()
                rc = run(cmd, run_dir / "eval.log")
                summary.append({"mode": mode, "sampler": sampler, "eval_rc": rc,
                                "eval_seconds": time.time() - st, "n_ckpts": len(ckpts),
                                "out": str(out_path)})
        if args.eval_all_checkpoints and not args.dry_run and curve_out.exists():
            # Keep the final-checkpoint rows in eval.jsonl for the report and eval_fm callers;
            # eval_curve.jsonl remains the full FID-vs-iteration curve.
            rows = [json.loads(line) for line in curve_out.read_text().splitlines() if line.strip()]
            if rows:
                final_step = max(row["step"] for row in rows)
                with open(eval_out, "w") as f:
                    for row in rows:
                        if row["step"] == final_step:
                            f.write(json.dumps(row) + "\n")

    if not args.dry_run:
        payload = {"args": vars(args) | {"base": str(args.base),
                                         "disc": str(args.disc) if args.disc is not None else None,
                                         "out_dir": str(args.out_dir)},
                   "runs": summary, "seconds": time.time() - t_all}
        (out_root / "night_summary.json").write_text(json.dumps(payload, indent=2, default=str))
        print(f"done in {time.time()-t_all:.1f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
