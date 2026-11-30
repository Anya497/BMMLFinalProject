"""Download CIFAR-10 from the HuggingFace mirror and store it as uint8 .npy arrays.

The official Toronto server is very slow from some networks, HF is fast.
Output: data/cifar10/{train,test}_{x,y}.npy, x is (N, 32, 32, 3) uint8 HWC, y is (N,) int64.
"""

import argparse
import io
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HF_URL = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{split}-00000-of-00001.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    args = ap.parse_args()

    raw, out = args.root / "raw", args.root / "cifar10"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        pq_path = raw / f"{split}.parquet"
        if not pq_path.exists():
            print(f"downloading {split} ...")
            urllib.request.urlretrieve(HF_URL.format(split=split), pq_path)
        table = pq.read_table(pq_path).to_pydict()
        x = np.stack([np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB")) for im in table["img"]])
        y = np.asarray(table["label"], dtype=np.int64)
        assert x.shape[1:] == (32, 32, 3) and x.dtype == np.uint8
        np.save(out / f"{split}_x.npy", x)
        np.save(out / f"{split}_y.npy", y)
        print(split, x.shape, np.bincount(y))


if __name__ == "__main__":
    main()
