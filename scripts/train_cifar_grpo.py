"""Flow-GRPO fine-tuning on CIFAR-10 (GRPO.md item 4).

Example:
  uv run python scripts/train_cifar_grpo.py --base checkpoints/fm_cifar/ema_0020000.pt \
      --reward drl --disc_path checkpoints/disc/base20k.pt --beta 0.0 --iters 1000

Saves checkpoints as {"ema": state_dict, "model": state_dict, "step": int, "config": ...}
compatible with scripts/eval_fm.py.

--per_step_backward (default) accumulates gradients one PPO step at a time instead of keeping all
SDE-step activation graphs until one backward; same update, much lower peak memory. Each logged row
contains gpu_peak_alloc_gb/gpu_peak_reserved_gb on CUDA, i.e. the actual measured requirement.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from drlft.grpo import GRPOConfig, GRPOTrainer, refresh_anchor
from drlft.models import load_cifar_ema, make_cifar_unet
from drlft.rewards import make_cifar_reward


def make_ema(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


@torch.no_grad()
def update_ema(ema: dict[str, torch.Tensor], net: torch.nn.Module, decay: float) -> None:
    for k, v in net.state_dict().items():
        if v.dtype.is_floating_point:
            ema[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
        else:
            ema[k].copy_(v)


def save_ckpt(path: Path, ema: dict[str, torch.Tensor], net: torch.nn.Module, step: int, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ema": ema, "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "step": step, "config": config}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("checkpoints/fm_cifar/ema_0020000.pt"))
    ap.add_argument("--reward", choices=["drl", "mmd", "energy"], default="drl")
    ap.add_argument("--disc_path", type=Path, default=Path("checkpoints/disc/base20k.pt"))
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n_steps", type=int, default=10)
    ap.add_argument("--sigma_a", type=float, default=0.3)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--mode", choices=["static", "iterative"], default="static")
    ap.add_argument("--anchor_refresh", type=int, default=200)
    ap.add_argument("--logp_normalize", choices=["sum", "mean"], default="sum")
    # Equivalent math, but one activation graph at a time; keeps CIFAR batch 64 within a normal GPU.
    ap.add_argument("--per_step_backward", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--out_dir", type=Path, default=Path("runs/cifar_grpo"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = args.device
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    # Load base as trainable policy net; keep a frozen ref copy.
    base = load_cifar_ema(args.base, device=device)
    net = make_cifar_unet().to(device)
    net.load_state_dict(base.state_dict())
    net.train()
    net_ref = copy.deepcopy(net).eval().requires_grad_(False) if args.beta > 0 else None
    del base

    reward_kwargs = {}
    if args.reward == "drl":
        reward_kwargs["disc_path"] = str(args.disc_path)
    reward_fn = make_cifar_reward(args.reward, device=device, cache_dir=args.cache_dir, **reward_kwargs)

    cfg = GRPOConfig(n_steps=args.n_steps, sigma_a=args.sigma_a, ppo_epochs=args.ppo_epochs,
                     clip_eps=args.clip_eps, lr=args.lr, weight_decay=args.weight_decay,
                     beta=args.beta, logp_normalize=args.logp_normalize,
                     per_step_backward=args.per_step_backward, device=device)
    trainer = GRPOTrainer(net, reward_fn=reward_fn, shape=(3, 32, 32), net_ref=net_ref, config=cfg)

    ema = make_ema(net)
    log_path = out_dir / "train.jsonl"
    t0 = time.time()
    for it in range(1, args.iters + 1):
        m = trainer.train_step(args.batch)
        update_ema(ema, net, args.ema_decay)
        if args.beta > 0 and args.mode == "iterative" and net_ref is not None and it % args.anchor_refresh == 0:
            refresh_anchor(net_ref, net)
            net_ref.eval().requires_grad_(False)
        if it % args.log_every == 0 or it == 1:
            row = {"iter": it, "seconds": time.time() - t0, **m}
            if torch.cuda.is_available() and device.startswith("cuda"):
                # Peak since process start: the authoritative answer to "how much GPU memory does this need".
                row["gpu_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
                row["gpu_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)
            print(json.dumps(row), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        if it % args.save_every == 0 or it == args.iters:
            save_ckpt(out_dir / f"ema_{it:07d}.pt", ema, net, it, config)
            save_ckpt(out_dir / "last.pt", ema, net, it, config)

    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
