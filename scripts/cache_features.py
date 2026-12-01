"""Precompute features of real CIFAR-10 images once.

Output: cache/cifar10_{split}_{extractor}.pt, float32 (N, D), same order as data/cifar10/{split}_x.npy.
Inception train features give the FID reference statistics, DINOv2 train features are the
reward reference set (MMD attraction term, DRL discriminator positives) and the FD_DINO reference.
"""

import argparse
import warnings
from pathlib import Path

import torch

from drlft.data import load_cifar10
from drlft.features import extract, make_extractor

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--extractors", default="inception,dino")
    ap.add_argument("--out", type=Path, default=Path("cache"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.extractors.split(","):
        ext = make_extractor(name).cuda()
        for split in args.splits.split(","):
            x = load_cifar10(split)
            f = extract(ext, x)
            torch.save(f, args.out / f"cifar10_{split}_{name}.pt")
            print(name, split, tuple(f.shape), f"mean|f|={f.abs().mean():.3f}")
            if name == "inception" and split == "train":
                import sys

                sys.path.insert(0, str(Path(__file__).parent))
                from eval_fm import make_inception_reference

                torch.save(make_inception_reference(f), args.out / "cifar10_train_inception_ref.pt")


if __name__ == "__main__":
    main()
