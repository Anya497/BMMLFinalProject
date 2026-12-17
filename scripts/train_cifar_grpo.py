"""Flow-GRPO fine-tuning on CIFAR-10 (notes/GRPO.md item 4).

Example (online DRL, non-saturating reward, optional warm-start discriminator):
  uv run python scripts/train_cifar_grpo.py --base checkpoints/fm_cifar/ema_0200000.pt \
      --reward drl --drl_mode online --disc_path checkpoints/disc/base200k.pt --beta 0.0 --iters 1000

Example (static one-shot DRL, the old behaviour):
  uv run python scripts/train_cifar_grpo.py --base checkpoints/fm_cifar/ema_0020000.pt \
      --reward drl --drl_mode static --disc_path checkpoints/disc/base20k.pt --beta 0.0 --iters 1000

Saves checkpoints as {"ema": state_dict, "model": state_dict, "step": int, "config": ...}
compatible with scripts/eval_fm.py. Online DRL also saves the current discriminator to disc_last.pt.
Pass --no-save_weights for a metrics-only run: train.jsonl is still written, but no policy or
discriminator checkpoints are produced (so scripts/eval_fm.py has nothing to load).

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
from drlft.rewards import MMD_KERNELS, make_cifar_reward


def make_ema(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


@torch.no_grad()
def update_ema(ema: dict[str, torch.Tensor], net: torch.nn.Module, decay: float) -> None:
    for k, v in net.state_dict().items():
        if v.dtype.is_floating_point:
            ema[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
        else:
            ema[k].copy_(v)


def save_ckpt(path: Path, ema: dict[str, torch.Tensor], net: torch.nn.Module, step: int, config: dict,
              opt: torch.optim.Optimizer | None = None) -> None:
    """Write to a temp file and rename, so an interrupted save never leaves a truncated checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    st = {"ema": ema, "model": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "step": step, "config": config}
    if opt is not None:
        st["opt"] = opt.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(st, tmp)
    tmp.replace(path)


def save_disc(path: Path, reward_fn) -> None:
    """Save the online discriminator (state + config) next to the policy checkpoints."""
    disc = reward_fn.reward.disc
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.detach().cpu() for k, v in disc.state_dict().items()},
                "config": getattr(disc, "config", {})}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("checkpoints/fm_cifar/ema_0200000.pt"))
    ap.add_argument("--reward", choices=["drl", "mmd", "energy"], default="drl")
    ap.add_argument("--disc_path", type=Path, default=None,
                    help="discriminator checkpoint; required for static DRL, optional warm start for online DRL")
    ap.add_argument("--drl_mode", choices=["static", "online"], default="online",
                    help="static = frozen one-shot discriminator; online = update it during GRPO")
    ap.add_argument("--drl_kind", choices=["rkl", "js", "nonsat", "chi2"], default=None,
                    help="logit -> reward transform; default: nonsat for online DRL, rkl for static")
    ap.add_argument("--drl_clip", type=float, default=None,
                    help="optional symmetric clamp of the discriminator logit before the reward transform")
    ap.add_argument("--disc_lr", type=float, default=1e-4, help="online discriminator learning rate")
    ap.add_argument("--disc_steps", type=int, default=1, help="BCE updates per GRPO iteration (online)")
    ap.add_argument("--disc_bs", type=int, default=256, help="real/fake batch per discriminator update (online)")
    ap.add_argument("--disc_replay", type=int, default=4, help="replay buffer size in rollout batches (online)")
    ap.add_argument("--disc_wd", type=float, default=1e-4)
    ap.add_argument("--disc_hidden", type=int, default=512)
    ap.add_argument("--disc_depth", type=int, default=3)
    ap.add_argument("--disc_dropout", type=float, default=0.1)
    ap.add_argument("--cache_dir", default="cache")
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
    ap.add_argument("--save_every", type=int, default=100, help="keep an ema_<iter>.pt snapshot every N iterations")
    ap.add_argument("--last_every", type=int, default=None,
                    help="refresh last.pt (with optimizer state) every N iterations; default = save_every")
    ap.add_argument("--resume", action="store_true",
                    help="continue from out_dir/last.pt (policy, EMA, optimizer, iteration) if it exists")
    ap.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=True,
                    help="save policy/discriminator checkpoints; --no-save_weights keeps only train.jsonl")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--out_dir", type=Path, default=Path("runs/cifar_grpo"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.reward == "drl" and args.drl_kind is None:
        args.drl_kind = "nonsat" if args.drl_mode == "online" else "rkl"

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
    # GRPO needs a deterministic policy: dropout must stay off, otherwise the rollout log-prob
    # and the PPO recomputation use different masks (see drlft.grpo). GRPOTrainer enforces this too.
    net.eval()
    net_ref = copy.deepcopy(net).eval().requires_grad_(False) if args.beta > 0 else None
    del base

    if args.reward == "drl":
        if args.drl_mode == "static" and args.disc_path is None:
            raise SystemExit("--disc_path is required for --drl_mode static")
        reward_fn = make_cifar_reward(
            "drl", device=device, cache_dir=args.cache_dir,
            disc_path=str(args.disc_path) if args.disc_path is not None else None,
            online=args.drl_mode == "online", drl_kind=args.drl_kind, clip=args.drl_clip,
            disc_lr=args.disc_lr, disc_steps=args.disc_steps, disc_bs=args.disc_bs,
            disc_replay=args.disc_replay, disc_weight_decay=args.disc_wd,
            disc_hidden=args.disc_hidden, disc_depth=args.disc_depth, disc_dropout=args.disc_dropout,
            seed=args.seed,
        )
    elif args.reward == "mmd":
        reward_fn = make_cifar_reward(
            "mmd", device=device, cache_dir=args.cache_dir,
            n_ref=args.mmd_n_ref, bandwidth=args.mmd_bandwidth, scales=tuple(args.mmd_scales),
            kernel=args.mmd_kernel, kernel_beta=args.mmd_beta, kernel_alpha=args.mmd_alpha,
            kernel_p=args.mmd_p,
        )
    else:
        reward_fn = make_cifar_reward(args.reward, device=device, cache_dir=args.cache_dir)
    online_drl = args.reward == "drl" and args.drl_mode == "online"

    cfg = GRPOConfig(n_steps=args.n_steps, sigma_a=args.sigma_a, ppo_epochs=args.ppo_epochs,
                     clip_eps=args.clip_eps, lr=args.lr, weight_decay=args.weight_decay,
                     beta=args.beta, logp_normalize=args.logp_normalize,
                     per_step_backward=args.per_step_backward, device=device)
    trainer = GRPOTrainer(net, reward_fn=reward_fn, shape=(3, 32, 32), net_ref=net_ref, config=cfg)

    ema = make_ema(net)
    start = 1
    last_path = out_dir / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        net.load_state_dict(st["model"])
        ema = {k: v.to(device) for k, v in st["ema"].items()}
        if "opt" in st:
            trainer.opt.load_state_dict(st["opt"])
        else:
            print("warning: last.pt has no optimizer state, AdamW moments restart from zero", flush=True)
        start = st["step"] + 1
        torch.manual_seed(args.seed + start)  # fresh rollout noise, not a replay of iterations 1..
        print(f"resumed from {last_path} at iteration {st['step']}", flush=True)
        log_file = out_dir / "train.jsonl"
        if log_file.exists():  # drop rows logged after the checkpoint, they are recomputed
            rows = [r for r in log_file.read_text().splitlines() if r and json.loads(r)["iter"] <= st["step"]]
            log_file.write_text("".join(r + "\n" for r in rows))
        del st
    last_every = args.last_every or args.save_every
    log_path = out_dir / "train.jsonl"
    t0 = time.time()
    for it in range(start, args.iters + 1):
        m = trainer.train_step(args.batch)
        if online_drl:
            m.update(reward_fn.reward.last_stats)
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
        if args.save_weights and (it % args.save_every == 0 or it == args.iters):
            save_ckpt(out_dir / f"ema_{it:07d}.pt", ema, net, it, config)
        if args.save_weights and (it % last_every == 0 or it % args.save_every == 0 or it == args.iters):
            save_ckpt(last_path, ema, net, it, config, opt=trainer.opt)
            if online_drl:
                save_disc(out_dir / "disc_last.pt", reward_fn)

    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
