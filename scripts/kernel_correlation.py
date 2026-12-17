"""Rank correlation of per-sample rewards under different MMD kernels on rollouts of the base policy.

GRPO normalises the advantage over the batch, so at beta=0 only the within-batch ordering (and relative
spacing) of rewards matters. Two kernels with Spearman rho close to 1 therefore give nearly the same update.
Also reported: rho with the linear projection z . (mu_data - mu_batch), i.e. with pure mean matching, and
rho between two independent reference subsamples (noise floor of the reward).

Run: python scripts/kernel_correlation.py --out results/kernel_correlation.json
"""

import argparse
import json
from pathlib import Path

import torch

from drlft.data import to_uint8
from drlft.features import DinoFeatures
from drlft.models import load_cifar_ema
from drlft.rewards import RadialKernel, median_pairwise_distance
from drlft.sde import sde_rollout


def reward(k, z, y):
    kzz = k(z, z)
    return k(z, y).mean(1) - (kzz.sum(1) - kzz.diagonal()) / (z.shape[0] - 1)


def spearman(a, b):
    ra, rb = (v.argsort().argsort().double() for v in (a, b))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return (ra @ rb / (ra.norm() * rb.norm())).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/fm_cifar/ema_0200000.pt")
    ap.add_argument("--ref", default="cache/cifar10_train_dino.pt")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n_steps", type=int, default=20)
    ap.add_argument("--n_ref", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=Path("results/kernel_correlation.json"))
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)

    net = load_cifar_ema(args.ckpt, device=dev).eval()
    dino = DinoFeatures().to(dev)
    g = torch.Generator(device=dev).manual_seed(1)
    feats = [dino(to_uint8(sde_rollout(net, args.batch, (3, 32, 32), n_steps=args.n_steps, device=dev, generator=g).xs[-1])).float()
             for _ in range(args.batches)]
    del net

    ref = torch.load(args.ref)
    ref = (ref["feats"] if isinstance(ref, dict) else ref).float()
    h, d = median_pairwise_distance(ref), ref.shape[1]
    ms = (0.5, 1.0, 2.0)
    kernels = {
        "energy": lambda a, b: -torch.cdist(a, b),
        "rbf": RadialKernel("rbf", h, ms),
        "imq": RadialKernel("imq", h, ms),
        "rq": RadialKernel("rq", h, ms),
        "matern12": RadialKernel("matern12", h, ms),
        "matern32": RadialKernel("matern32", h, ms),
        "matern52": RadialKernel("matern52", h, ms),
        "sq_dist": lambda a, b: -torch.cdist(a, b).pow(2),
        "poly3_kid": lambda a, b: (a @ b.T / d + 1) ** 3,
        "rbf_0.25h": RadialKernel("rbf", h, (0.25,)),
        "rbf_0.1h": RadialKernel("rbf", h, (0.1,)),
    }
    gref = torch.Generator().manual_seed(0)
    sub = lambda: ref[torch.randperm(ref.shape[0], generator=gref)[: args.n_ref]].to(dev)
    mu = ref.mean(0).to(dev)
    acc = {n: {"energy": [], "mean_shift": [], "ref_noise": []} for n in kernels}
    for z in feats:
        y1, y2 = sub(), sub()
        e = reward(kernels["energy"], z, y1).cpu()
        shift = ((z - z.mean(0)) @ (mu - z.mean(0))).cpu()
        for n, k in kernels.items():
            r = reward(k, z, y1).cpu()
            acc[n]["energy"].append(spearman(r, e))
            acc[n]["mean_shift"].append(spearman(r, shift))
            acc[n]["ref_noise"].append(spearman(r, reward(k, z, y2).cpu()))
    res = {n: {c: sum(v) / len(v) for c, v in row.items()} for n, row in acc.items()}
    nn = torch.cat([torch.cdist(z, ref.to(dev)).min(1).values for z in feats])
    iu = torch.triu_indices(args.batch, args.batch, 1)
    pw = torch.cat([torch.cdist(z, z)[iu[0], iu[1]] for z in feats])
    out = dict(median_h=h, nn_dist_median=nn.median().item(), batch_dist_median=pw.median().item(),
               config={k: str(v) for k, v in vars(args).items()}, spearman=res)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"h={h:.1f} nn={out['nn_dist_median']:.1f} batch={out['batch_dist_median']:.1f}")
    for n, r in res.items():
        print(f"{n:12s}" + "".join(f"{c}={v:7.3f}  " for c, v in r.items()))


if __name__ == "__main__":
    main()
