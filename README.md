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

Conventions: time $t=0$ is noise, $t=1$ is data; velocity nets are called as `net(t, x)`; images are in $[-1, 1]$.
