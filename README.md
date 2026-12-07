# BMMLFinalProject
RL Fine-Tuning with Distributional Rewards for Diffusion &amp; Flow Generative Models

Track 1 (data fidelity, $q = p_{\text{data}}$), Flow-GRPO solver, CIFAR-10 + 2D toy.

## Setup
```bash
uv sync                                  # Python 3.12, torch cu128
uv run python scripts/prepare_cifar10.py # CIFAR-10 from the HF mirror -> data/cifar10/*.npy
```
Without uv: `pip install -e .` (torch/torchvision with CUDA installed separately).

DINOv2 weights are fetched by `torch.hub` from `dl.fbaipublicfiles.com`. If that host is blocked or slow, download
`https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth` through a proxy into
`~/.cache/torch/hub/checkpoints/`.

## Layout
- `src/drlft/` — library code (data, models, flow matching)
- `scripts/prepare_cifar10.py` — dataset download/conversion
- `scripts/train_fm.py` — base FM training on CIFAR-10 (resumable, EMA milestones every 5k steps)
- `scripts/benchmark.py` — timing of training / sampling / GRPO-like step / feature extractors
- `scripts/train_toy_grpo.py`, `scripts/run_toy_matrix.py` — 2D toy GRPO runs and the full 3×3×3 matrix
- `scripts/train_cifar_grpo.py` — CIFAR-10 Flow-GRPO training (writes `eval_fm.py`-compatible checkpoints)
- `scripts/run_cifar_grpo.py` — chains CIFAR β=0/β>0 GRPO runs for one reward and evaluates them (GPU overnight)

## GRPO fine-tuning

`scripts/run_cifar_grpo.py` needs a CUDA box and the pretrained artifacts in the repo root:
`checkpoints/fm_cifar/ema_0020000.pt`, `checkpoints/disc/base20k.pt`, and the `cache/` feature files.
It refuses to start on CPU unless `--allow_cpu`; `--dry_run` prints the commands, `--resume` skips modes
that already have `last.pt`. Results land in `--out_dir` (`runs/cifar_grpo_20k` by default), one subdir
per β mode with `train.jsonl`, checkpoints, and `eval.jsonl`. Toy runs write `results.md` next to their metrics.

For MMD/Energy (batch-dependent rewards), use a larger batch and separate output dirs per reward, e.g.:

```bash
uv run python scripts/run_cifar_grpo.py --reward mmd --batch 64 --out_dir runs/cifar_grpo_mmd_energy_20k/mmd
uv run python scripts/run_cifar_grpo.py --reward energy --batch 64 --out_dir runs/cifar_grpo_mmd_energy_20k/energy
```

The default `--per_step_backward` keeps one UNet activation graph alive instead of one per SDE step; the update is
unchanged, but a batch of 64 fits on a normal GPU. The actual peak is `gpu_peak_reserved_gb` in the first rows of
each `train.jsonl`.

Conventions: time $t=0$ is noise, $t=1$ is data; velocity nets are called as `net(t, x)`; images are in $[-1, 1]$.

## Presentation artifacts

`uv run python scripts/make_plots.py` reads the saved toy/CIFAR logs (read-only) and writes
`runs/presentation/README.md` plus seven PNG figures under `runs/presentation/figures/`. The report
contains W₂/MMD² before→after tables for all 27 toy runs, CIFAR reward/KL dynamics, before/after
FID/FD-DINO/P/R bars, a sampler comparison, and the explicit `n=5000` (base) vs `n=10000`
(fine-tuned) caveat. Generated artifacts stay under the symlinked `runs/` data directory and are not
committed.
