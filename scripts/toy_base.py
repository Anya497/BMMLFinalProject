"""Train toy 2D FM bases and measure how far each training snapshot is from the data.

Saves checkpoints/toy/<dataset>.pt with {step: state_dict} snapshots (candidate undertrained p_ref),
runs/toy_base.json with W2 / MMD^2 per snapshot and runs/toy_base.png with samples.
The data-vs-data row gives the finite-sample noise floor of each metric.

Run: uv run python scripts/toy_base.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from drlft.toy import DATASETS, ToyVelocityNet, mmd2, sample_ode, train_toy_fm, w2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="gmm8,checkerboard,moons")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--save_at", default="200,500,1000,2000,5000,20000")
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    save_at = tuple(int(s) for s in args.save_at.split(","))
    Path("checkpoints/toy").mkdir(parents=True, exist_ok=True)
    Path("runs").mkdir(exist_ok=True)

    results = {}
    fig, axes = plt.subplots(len(args.datasets.split(",")), len(save_at) + 1, figsize=(2.2 * (len(save_at) + 1), 2.2 * 3))
    for row, name in enumerate(args.datasets.split(",")):
        sampler = DATASETS[name]
        g = torch.Generator().manual_seed(123)
        ref = sampler(args.n_eval, generator=g)
        ref2 = sampler(args.n_eval, generator=g)
        _, snaps, losses = train_toy_fm(sampler, args.steps, device=args.device, save_at=save_at)
        torch.save(dict(snapshots=snaps, net_kwargs={}), f"checkpoints/toy/{name}.pt")
        res = {"data_vs_data": dict(w2=w2(ref, ref2), mmd2=mmd2(ref, ref2))}
        axes[row, 0].scatter(*ref.T, s=1)
        axes[row, 0].set_title(f"{name}: data", fontsize=8)
        for col, s in enumerate(save_at, 1):
            net = ToyVelocityNet().to(args.device)
            net.load_state_dict(snaps[s])
            x = sample_ode(net, args.n_eval, device=args.device, generator=torch.Generator().manual_seed(0)).cpu()
            res[s] = dict(w2=w2(x, ref), mmd2=mmd2(x, ref))
            axes[row, col].scatter(*x.T, s=1)
            axes[row, col].set_title(f"{s} it, W2={res[s]['w2']:.3f}", fontsize=8)
        for ax in axes[row]:
            ax.set_xlim(-3, 3), ax.set_ylim(-3, 3), ax.set_xticks([]), ax.set_yticks([]), ax.set_aspect("equal")
        results[name] = res
        print(name, json.dumps({k: {m: round(v, 4) for m, v in d.items()} for k, d in res.items()}))
    fig.tight_layout()
    fig.savefig("runs/toy_base.png", dpi=120)
    Path("runs/toy_base.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
