# Fine-tuning a flow matching model with distributional rewards

Final project of the BMML course. Anna Chistyakova, Igor Dubinkin. Supervisor: Sergei Kholkin.

We fine-tune an unconditional flow matching model on CIFAR-10 with Flow-GRPO. The reward is the first variation of a
divergence between generated and real images in DINOv2 feature space (MMD, energy distance, or a discriminator), so no
human preferences or external reward model are needed.

## Results

FID on 50 000 images, `dopri5`, seed 0. All GRPO runs start from the 200k-step base and cost as much wall-clock time as
49k steps of flow matching.

| Model | FID ↓ | Precision ↑ | Recall ↑ |
|---|---|---|---|
| base, 200k steps (start of RL) | 4.17 | .679 | .578 |
| base, 250k steps (equal compute) | 3.92 | .677 | .594 |
| GRPO, energy distance | 3.77 | .691 | .579 |
| GRPO, MMD with wide RBF kernels | 3.77 | .689 | .580 |
| GRPO, MMD with RBF kernel 0.25h | **3.73** | .683 | .581 |
| base, 350k steps | 3.71 | .681 | .599 |

What made it work:
- **20 SDE steps in training rollouts.** With 10 steps the policy fits the error of its own sampler, and FID under an
  accurate ODE solver gets worse than the base.
- **Dropout off in the policy.** Otherwise the PPO ratio differs from 1 before any update.

The discriminator reward did not improve FID in our settings. Raw numbers are in [`results/`](results/).

## Setup

```bash
uv sync                                   # Python 3.12, torch cu128
uv run python scripts/prepare_cifar10.py  # CIFAR-10 from the Hugging Face mirror -> data/cifar10/*.npy
uv run pytest                             # tests that need local logs are skipped
```

Without uv: `pip install -e .` (install torch and torchvision with CUDA separately). DINOv2 weights are fetched by
`torch.hub`; if `dl.fbaipublicfiles.com` is blocked, put `dinov2_vits14_pretrain.pth` into `~/.cache/torch/hub/checkpoints/`.

## Reproducing the main result

Times are for one RTX 4070 (12 GB).

```bash
# 1. Base model, about 10 h for 200k steps; resumable
uv run python scripts/train_fm.py --out checkpoints/fm_cifar --max_steps 200000

# 2. Features of the training set: reference for the reward and for the metrics
uv run python scripts/cache_features.py

# 3. GRPO with the energy reward, about 2.5 h; --resume continues after an interruption
uv run python scripts/train_cifar_grpo.py --base checkpoints/fm_cifar/ema_0200000.pt \
    --reward energy --iters 600 --batch 64 --n_steps 20 --sigma_a 0.3 --lr 2e-6 --beta 0 \
    --save_every 200 --last_every 25 --resume --out_dir runs/energy_s20
#    MMD: --reward mmd; narrow kernel: --reward mmd --mmd_scales 0.25

# 4. Evaluation, 1.5-3.5 h for 50k images
uv run python scripts/eval_fm.py --ckpt runs/energy_s20/last.pt --n 50000 --sampler dopri5 --out runs/eval.jsonl
```

Grids over rewards, kernels and β, and checkpoint curves are described in [`notes/RUNNING_GRPO.md`](notes/RUNNING_GRPO.md).

## Layout

| Path | Contents |
|---|---|
| `src/drlft/grpo.py` | Flow-GRPO: rollouts, batch advantages, clipped PPO loss, KL to a static or iterative anchor |
| `src/drlft/rewards.py` | MMD (RBF, IMQ, RQ, Laplacian, Matérn kernels), energy distance, static and online discriminator |
| `src/drlft/sde.py` | marginal-preserving SDE sampler with Gaussian log-probabilities |
| `src/drlft/fm.py`, `models.py`, `data.py` | flow matching loss, ODE samplers, UNet, CIFAR-10 |
| `src/drlft/features.py`, `metrics.py` | Inception and DINOv2 features, FID, precision and recall |
| `src/drlft/toy.py` | 2D datasets, small velocity network, W₂ and MMD² |
| `scripts/train_*.py`, `scripts/launch_*.sh`, `scripts/run_*.py` | training and experiment grids (CIFAR-10 and 2D) |
| `scripts/eval_fm.py`, `scripts/eval_cifar_curve.sh` | evaluation of one or all checkpoints |
| `scripts/kernel_correlation.py`, `scripts/dropout_ratio.py` | analysis of kernels and of the dropout error |
| `results/` | metrics and training logs behind the tables and figures |
| `report/` | scripts and figures of the report |
| `notes/` | project description, handoff notes, frozen run parameters |

Conventions: `t=0` is noise and `t=1` is data; velocity networks are called as `net(t, x)`; images are in `[-1, 1]`.
Checkpoints, feature caches and the dataset are not in the repository.
