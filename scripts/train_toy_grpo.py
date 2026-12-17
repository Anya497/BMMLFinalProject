"""Train Flow-GRPO on 2D toy datasets (notes/GRPO.md item 3).

Rewards: mmd | energy | drl, with phi=id (2D points). Modes: beta0 | beta_static | beta_iterative.
Reports MMD^2 and W2 against reference data.

Checkpoints (--ckpt_dir) store {"model", "net_ref", "step", "net_kwargs", "config", "eval"};
reconstruct with ToyVelocityNet(**net_kwargs) and load_state_dict(ck["model"]).

Example:
  uv run python scripts/train_toy_grpo.py --dataset gmm8 --reward mmd --mode beta0 \
      --base_step 1000 --iters 2000 --ckpt_dir runs/toy_grpo/checkpoints/gmm8_mmd_beta0
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from drlft.grpo import GRPOConfig, GRPOTrainer, refresh_anchor
from drlft.rewards import DiscriminatorReward, EnergyReward, MMDReward, train_discriminator
from drlft.sde import FlowGRPOSigma, sde_rollout
from drlft.toy import DATASETS, ToyVelocityNet, mmd2, sample_ode, w2


def load_toy_base(dataset: str, base_step: int, device: str = "cpu") -> tuple[ToyVelocityNet, dict]:
    ck = torch.load(Path("checkpoints/toy") / f"{dataset}.pt", map_location=device, weights_only=False)
    snaps = ck["snapshots"]
    if base_step not in snaps:
        raise ValueError(f"base_step {base_step} not in {sorted(snaps)}")
    net_kwargs = ck.get("net_kwargs", {})
    net = ToyVelocityNet(**net_kwargs).to(device)
    net.load_state_dict(snaps[base_step])
    return net, net_kwargs


def make_reward(kind: str, ref: torch.Tensor, net: torch.Tensor | None = None, device: str = "cpu",
                n_ref: int = 2048, disc_samples: int = 4096, seed: int = 0):
    if kind == "mmd":
        return MMDReward(ref.to(device), n_ref=min(n_ref, ref.shape[0]), seed=seed)
    if kind == "energy":
        return EnergyReward(ref.to(device), n_ref=min(n_ref, ref.shape[0]), seed=seed)
    if kind == "drl":
        assert net is not None
        gen = torch.Generator(device="cpu").manual_seed(seed)
        neg = sample_ode(net, disc_samples, device="cpu", generator=gen).to(device)
        pos = ref[: max(disc_samples, 2000)].to(device)
        disc, info = train_discriminator(pos.cpu(), neg.cpu(), epochs=30, device="cpu", hidden=64, depth=3)
        disc = disc.to(device)
        return DiscriminatorReward(disc), info
    raise ValueError(kind)


@torch.no_grad()
def evaluate(net: ToyVelocityNet, ref: torch.Tensor, n: int = 2000, device: str = "cpu", seed: int = 1234) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = sample_ode(net, n, device=device, generator=g).cpu()
    ref = ref[:n].cpu()
    return {"w2": w2(x, ref), "mmd2": mmd2(x, ref)}


def save_checkpoint(path: Path, net: ToyVelocityNet, net_ref: ToyVelocityNet | None, step: int,
                    net_kwargs: dict, args, eval_row: dict | None = None) -> None:
    """Save a toy GRPO checkpoint reconstructable with ToyVelocityNet(**net_kwargs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    payload = {
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "net_ref": None if net_ref is None else {k: v.detach().cpu() for k, v in net_ref.state_dict().items()},
        "step": step,
        "net_kwargs": net_kwargs,
        "config": cfg,
        "eval": eval_row,
    }
    torch.save(payload, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="gmm8")
    ap.add_argument("--reward", choices=["mmd", "energy", "drl"], default="mmd")
    ap.add_argument("--mode", choices=["beta0", "beta_static", "beta_iterative"], default="beta0")
    ap.add_argument("--base_step", type=int, default=1000)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--n_steps", type=int, default=10)
    ap.add_argument("--sigma_a", type=float, default=0.3)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.01, help="KL coefficient for beta_* modes")
    ap.add_argument("--anchor_refresh", type=int, default=200, help="iterations between iterative anchor refresh")
    ap.add_argument("--logp_normalize", choices=["sum", "mean"], default="sum")
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--n_ref", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ckpt_dir", type=Path, default=None,
                    help="save model checkpoints here (last.pt plus periodic step files)")
    ap.add_argument("--save_every", type=int, default=0,
                    help="save an intermediate checkpoint every N iterations (0 = only final)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device
    data_sampler = DATASETS[args.dataset]
    ref = data_sampler(args.n_ref, generator=torch.Generator().manual_seed(123))
    base, net_kwargs = load_toy_base(args.dataset, args.base_step, device=device)
    net = copy.deepcopy(base).to(device)

    reward_obj = make_reward(args.reward, ref, net=base, device=device, seed=args.seed)
    disc_info = None
    if isinstance(reward_obj, tuple):
        reward_obj, disc_info = reward_obj

    beta = 0.0 if args.mode == "beta0" else args.beta
    net_ref = copy.deepcopy(base).to(device).eval().requires_grad_(False) if beta > 0 else None
    cfg = GRPOConfig(n_steps=args.n_steps, sigma_a=args.sigma_a, ppo_epochs=args.ppo_epochs,
                     clip_eps=args.clip_eps, lr=args.lr, beta=beta, logp_normalize=args.logp_normalize,
                     device=device)
    trainer = GRPOTrainer(net, reward_fn=reward_obj, shape=(2,), net_ref=net_ref, config=cfg)

    out = args.out or Path("runs") / f"toy_grpo_{args.dataset}_{args.reward}_{args.mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    history = []
    t0 = time.time()
    eval0 = evaluate(net, ref, n=args.n_eval, device=device)
    history.append({"iter": 0, **eval0, "reward_mean": None})
    print(json.dumps({"iter": 0, **eval0}), flush=True)
    last_row = history[0]
    for it in range(1, args.iters + 1):
        m = trainer.train_step(args.batch)
        if args.mode == "beta_iterative" and net_ref is not None and it % args.anchor_refresh == 0:
            refresh_anchor(net_ref, net)
            net_ref.eval().requires_grad_(False)
        if it % args.eval_every == 0 or it == args.iters:
            ev = evaluate(net, ref, n=args.n_eval, device=device)
            row = {"iter": it, **ev, **{k: float(v) for k, v in m.items()}}
            history.append(row)
            last_row = row
            print(json.dumps({"iter": it, "w2": ev["w2"], "mmd2": ev["mmd2"], "reward_mean": m["reward_mean"]}), flush=True)
            out.write_text(json.dumps({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "history": history, "seconds": time.time() - t0}, indent=2))
        if args.ckpt_dir is not None and (it == args.iters or (args.save_every > 0 and it % args.save_every == 0)):
            save_checkpoint(args.ckpt_dir / f"ckpt_{it:05d}.pt", net, net_ref, it, net_kwargs, args, last_row)
            save_checkpoint(args.ckpt_dir / "last.pt", net, net_ref, it, net_kwargs, args, last_row)

    result = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "disc_info_best": disc_info["best"] if disc_info else None,
        "eval_initial": history[0],
        "eval_final": history[-1],
        "history": history,
        "seconds": time.time() - t0,
    }
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
