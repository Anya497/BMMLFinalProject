"""Evaluate FM checkpoints: FID (Inception, vs train 50k), Precision/Recall (Inception, k=3, vs n random train
images), FD_DINO (DINOv2-S, vs train 50k). Samples come from the deterministic Dormand-Prince ODE sampler by
default (`--sampler dopri5`); `--sampler ode` selects fixed-step Euler and `--sampler sde` the Flow-GRPO policy.

Needs cache/ from scripts/cache_features.py. Appends one JSON line per checkpoint to --out.

Run: uv run python scripts/eval_fm.py --ckpt checkpoints/fm_cifar/ema_0050000.pt [...] --n 10000
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import torch

from drlft.data import to_uint8
from drlft.features import DinoFeatures, InceptionFeatures
from drlft.fm import sample_dopri5, sample_euler
from drlft.metrics import frechet_distance, gaussian_stats, precision_recall
from drlft.models import load_cifar_ema
from drlft.sde import FlowGRPOSigma, sde_rollout

warnings.filterwarnings("ignore")


def make_inception_reference(real_feats: torch.Tensor, n_pr: int = 10000, seed: int = 0) -> dict:
    """FID statistics of the full train set plus a fixed random subset of features for precision/recall."""
    mu, sigma = gaussian_stats(real_feats)
    g = torch.Generator().manual_seed(seed)
    return dict(mu=mu, sigma=sigma, pr_feats=real_feats[torch.randperm(real_feats.shape[0], generator=g)[:n_pr]],
                n_pr=n_pr, seed=seed)


def load_inception_reference(cache: Path, n_pr: int = 10000, seed: int = 0) -> dict:
    """Use the compact reference file if present (shipped in the data archive), else build it from full features."""
    compact = cache / "cifar10_train_inception_ref.pt"
    if compact.exists():
        ref = torch.load(compact, weights_only=False)
        if ref["n_pr"] >= n_pr and ref["seed"] == seed:
            ref["pr_feats"] = ref["pr_feats"][:n_pr]
            return ref
    return make_inception_reference(torch.load(cache / "cifar10_train_inception.pt"), n_pr, seed)


class Evaluator:
    """Holds extractors and real reference statistics; evaluates a set of generated uint8 images."""

    def __init__(self, cache: Path = Path("cache"), n_pr: int = 10000, seed: int = 0):
        self.incep = InceptionFeatures().cuda()
        self.dino = DinoFeatures().cuda()
        ref = load_inception_reference(cache, n_pr, seed)
        self.stats_i, self.real_pr = (ref["mu"], ref["sigma"]), ref["pr_feats"]
        self.stats_d = gaussian_stats(torch.load(cache / "cifar10_train_dino.pt"))

    @torch.no_grad()
    def features(self, imgs_uint8: torch.Tensor, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        fi, fd = [], []
        for i in range(0, imgs_uint8.shape[0], bs):
            x = imgs_uint8[i : i + bs].cuda()
            fi.append(self.incep(x).cpu())
            fd.append(self.dino(x).cpu())
        return torch.cat(fi), torch.cat(fd)

    @torch.no_grad()
    def __call__(self, imgs_uint8: torch.Tensor, bs: int = 500) -> dict:
        # On a GPU shared with a training run the 299/224 px feature passes can run out of memory
        # after a long generation; halve the batch and retry instead of losing the samples.
        while True:
            try:
                fi, fd = self.features(imgs_uint8, bs)
                break
            except torch.OutOfMemoryError:
                if bs <= 5:
                    raise
                torch.cuda.empty_cache()
                bs //= 2
                print(f"OOM in feature extraction, retrying with batch {bs}", flush=True)
        prec, rec = precision_recall(self.real_pr[: fi.shape[0]], fi)
        return dict(
            fid=frechet_distance(*gaussian_stats(fi), *self.stats_i),
            fd_dino=frechet_distance(*gaussian_stats(fd), *self.stats_d),
            precision=prec,
            recall=rec,
        )


@torch.no_grad()
def generate(net, n: int, steps: int, seed: int, bs: int = 500, sampler: str = "dopri5", sde_a: float = 0.7) -> torch.Tensor:
    """sampler='ode': deterministic Euler; 'dopri5': adaptive fp32 ODE (steps ignored, as in torchcfm's FID eval);
    'sde': the Flow-GRPO policy sampler (sde.sde_rollout), i.e. what GRPO trains."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for i in range(0, n, bs):
        m = min(bs, n - i)
        if sampler == "ode":
            x = sample_euler(net, m, (3, 32, 32), steps=steps, generator=g)
        elif sampler == "dopri5":
            x, _ = sample_dopri5(net, m, (3, 32, 32), generator=g)
        else:
            sig = FlowGRPOSigma(a=sde_a, t_min=1 / steps)
            x = sde_rollout(net, m, (3, 32, 32), n_steps=steps, sigma_fn=sig, generator=g, amp=True).xs[-1]
        out.append(to_uint8(x).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--steps", type=int, default=100, help="Euler steps (used only by --sampler ode; dopri5 is adaptive)")
    ap.add_argument("--sampler", choices=["ode", "dopri5", "sde"], default="dopri5")
    ap.add_argument("--sde_a", type=float, default=0.7, help="noise level a of sigma_t = a sqrt((1-t)/t)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--feat_bs", type=int, default=500, help="batch of the Inception/DINO feature passes")
    ap.add_argument("--out", type=Path, default=Path("runs/eval_fm.jsonl"))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    args.out.parent.mkdir(parents=True, exist_ok=True)

    ev = Evaluator()
    for ck in args.ckpt:
        t0 = time.time()
        net = load_cifar_ema(ck)
        fwd = torch.compile(net) if args.compile else net
        imgs = generate(fwd, args.n, args.steps, args.seed, sampler=args.sampler, sde_a=args.sde_a)
        t_gen = time.time() - t0
        rec = dict(ckpt=str(ck), step=torch.load(ck, map_location="cpu", weights_only=False)["step"],
                   n=args.n, sampler=args.sampler, sde_a=args.sde_a if args.sampler == "sde" else None,
                   steps=None if args.sampler == "dopri5" else args.steps, seed=args.seed, **ev(imgs, bs=args.feat_bs), t_gen=t_gen, t_total=time.time() - t0)
        print(json.dumps(rec), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
