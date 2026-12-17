"""How much PPO-ratio noise does dropout alone create? Rollout vs recomputed log pi with unchanged weights.

Run: python scripts/dropout_ratio.py --out results/dropout_ratio.json
"""

import argparse
import json
from pathlib import Path

import torch

from drlft.models import load_cifar_ema
from drlft.sde import FlowGRPOSigma, gaussian_logprob, sde_rollout, sde_step_mean_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/fm_cifar/ema_0200000.pt")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n_steps", type=int, default=10)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--out", type=Path, default=Path("results/dropout_ratio.json"))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    net = load_cifar_ema(args.ckpt)
    sigma = FlowGRPOSigma(a=0.3, t_min=1 / args.n_steps)
    res = {}
    for mode in ("eval", "train"):
        getattr(net, mode)()
        torch.manual_seed(0)
        g = torch.Generator(device="cuda").manual_seed(0)
        rows = []
        with torch.no_grad():
            tr = sde_rollout(net, args.batch, (3, 32, 32), n_steps=args.n_steps, sigma_fn=sigma, generator=g, amp=False)
            for k in range(args.n_steps - 1):
                mean, std, _ = sde_step_mean_std(net, tr.xs[k], tr.ts[k], tr.ts[k + 1] - tr.ts[k], sigma)
                lr = gaussian_logprob(tr.xs[k + 1], mean, std) - tr.logp[k]
                rows.append(dict(k=k, abs_log_ratio=lr.abs().mean().item(),
                                 clip_frac=((lr.exp() - 1).abs() > args.clip_eps).float().mean().item()))
        res[mode] = rows
        print(mode, " ".join(f"k{r['k']}:{r['abs_log_ratio']:.2f}/{r['clip_frac']:.2f}" for r in rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
