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
- `scripts/launch_cifar_rerun.sh` — full CIFAR grid on `ema_0200000.pt`: 3 rewards × 3 β modes
- `scripts/launch_cifar_kernels.sh` — MMD kernel comparison preset (RBF/IMQ/RQ/Laplacian/Matérn)
- `scripts/launch_cifar_drl_test.sh` — DRL-only fix check on `ema_0200000.pt`; logs metrics, saves no weights
- `scripts/eval_cifar_curve.sh` — FID-vs-iteration curve over all EMA checkpoints of one GRPO run
- `scripts/make_eval_curve_report.py` — table/plot for that curve (optionally vs the base eval)
- `GRPO_RUN_PARAMS.md` — frozen manifest of every model, reward, hyperparameter and eval setting for that re-run

## GRPO fine-tuning

`scripts/run_cifar_grpo.py` needs a CUDA box and the pretrained artifacts in the repo root:
`checkpoints/fm_cifar/ema_0200000.pt` and the `cache/` feature files. DRL also uses a discriminator
warm start, normally `checkpoints/disc/base200k.pt` (train it with `scripts/train_discriminator.py`).
It refuses to start on CPU unless `--allow_cpu`; `--dry_run` prints the commands without touching the
filesystem, and `--resume` skips modes that already have `last.pt`. Results land in `--out_dir`
(`runs/cifar_grpo_200k_rerun` by default), one subdir per β mode with `train.jsonl`, checkpoints, and
`eval.jsonl`. Toy runs write `results.md` next to their metrics.

By default the launcher evaluates every saved checkpoint (`--eval_all_checkpoints`): after each mode
trains, all `ema_*.pt` files are scored in one `eval_fm.py` call per sampler, appending an
FID/FD-DINO/P-R row per checkpoint to `<mode>/eval_curve.jsonl`. The final-step rows are then copied
into `<mode>/eval.jsonl` so existing report tooling is unchanged. Set `EVAL_ALL_CHECKPOINTS=0` to
evaluate only `last.pt`, as before.

DRL has two modes. `--drl_mode online` (default) updates the small discriminator MLP during GRPO on
real DINOv2 features vs the current policy's rollout features (plus a small replay buffer), and uses
the non-saturating GAN reward `r = log D = -softplus(-s)`. The reward is computed before that
iteration's discriminator update, so the next rollout sees the improved discriminator. `--drl_mode
static` keeps the old frozen one-shot discriminator (then `--disc` is required). DINOv2 itself stays
frozen in both modes. Online runs save the current discriminator to `disc_last.pt` and log
`disc_loss`/`disc_acc`.

The full re-run on the 200k base for all rewards and β modes is one command:

```bash
bash scripts/launch_cifar_rerun.sh
DRY_RUN=1 bash scripts/launch_cifar_rerun.sh   # print the 9 training commands, write nothing
RESUME=1 bash scripts/launch_cifar_rerun.sh    # continue after an interruption
```

It first evaluates the base with the same protocol (SDE-10, `a=0.3`, and `dopri5`) into
`$OUT/base_eval.jsonl` (set `BASE_EVAL=0` to skip), trains the `base200k` warm-start discriminator
if missing, then runs `drl`, `mmd` (MMD; RBF kernel by default) and `energy` (MMD with `k=-||z-z'||`, reported as
MMD+MSE) for `beta0`, `beta_static` and `beta_iterative`, writing to
`runs/cifar_grpo_200k_rerun/<reward>/<mode>/`. The equivalent per-reward commands are:

```bash
uv run python scripts/run_cifar_grpo.py --reward drl --drl_mode online \
    --disc checkpoints/disc/base200k.pt --modes beta0 beta_static beta_iterative \
    --batch 64 --out_dir runs/cifar_grpo_200k_rerun/drl
uv run python scripts/run_cifar_grpo.py --reward mmd --modes beta0 beta_static beta_iterative \
    --batch 64 --out_dir runs/cifar_grpo_200k_rerun/mmd
uv run python scripts/run_cifar_grpo.py --reward energy --modes beta0 beta_static beta_iterative \
    --batch 64 --out_dir runs/cifar_grpo_200k_rerun/energy
```

Batch 64 is used for all rewards: it gives each online discriminator update enough fake samples and
still fits because of `--per_step_backward`, which keeps one UNet activation graph alive instead of
one per SDE step. The update is unchanged; the actual peak is `gpu_peak_reserved_gb` in the first rows
of each `train.jsonl`.

### MMD kernels

The MMD reward uses the kernels from the kernel notes. All are multi-scale (`L = s·h`, default
scales `0.5 1.0 2.0`, `h` = median pairwise reference distance) and normalized to `k(x,x)=1`:

| `--mmd_kernel` | Kernel | Tail |
|---|---|---|
| `rbf` (default) | `exp(-d²/(2L²))` | Gaussian, light |
| `imq` | `(1 + d²/(2L²))^(-β)` | polynomial; `--mmd_beta` (default 0.5) |
| `rq` | `(1 + d²/(2αL²))^(-α)` | polynomial; `--mmd_alpha` (default 1.0) |
| `laplacian` | `exp(-‖d‖_p/L)` | exponential; `--mmd_p` 1 or 2 (default 2 = Matérn ν=1/2) |
| `matern12` | `exp(-r)` | exponential |
| `matern32` | `(1+√3 r)exp(-√3 r)` | slower exponential |
| `matern52` | `(1+√5 r+5r²/3)exp(-√5 r)` | slower exponential |

Here `d = ‖z-z'‖`, `r = d/L`. Heavier tails keep the per-sample reward (and therefore the GRPO
advantage) from collapsing to zero when generated and real DINO features are far apart, which helps
outliers and early rollouts. To run the full kernel comparison:

```bash
bash scripts/launch_cifar_kernels.sh
DRY_RUN=1 bash scripts/launch_cifar_kernels.sh   # print the 14 commands, write nothing
```

It runs `rbf`, `imq`, `rq`, `laplacian` (p=1), `matern12`, `matern32`, `matern52` for `beta0` and
`beta_static` into `runs/cifar_grpo_200k_kernels/mmd_<kernel>/` (RBF stays in `mmd/`). Every launcher
override still applies, e.g. `MMD_KERNELS="imq rq" MODES=beta0 bash scripts/launch_cifar_kernels.sh`;
`scripts/launch_cifar_rerun.sh` itself accepts `MMD_KERNELS` and the `MMD_SCALES`, `MMD_BANDWIDTH`,
`MMD_N_REF`, `MMD_BETA`, `MMD_ALPHA` and `MMD_P` overrides. For a single kernel on one reward use
`scripts/run_cifar_grpo.py --reward mmd --mmd_kernel imq --mmd_beta 0.5 ...`.

For a quick DRL-only check of the eval-mode dropout fix, use
`bash scripts/launch_cifar_drl_test.sh` (e.g. `ITERS=200 bash scripts/launch_cifar_drl_test.sh`).
It is a preset over the same launcher with `REWARDS=drl MODES="beta0 beta_static" SAVE_WEIGHTS=0`:
`train.jsonl` is written, but no policy/discriminator checkpoints are produced and FID evaluation
is skipped. Iteration 1 should now show `mean_abs_log_ratio ≈ 0` and `clip_frac ≈ 0` because the
policy stays in eval mode.

FID can improve early and then degrade (reward hacking / distribution shift), so compare
checkpoints, not only the final one. `scripts/eval_cifar_curve.sh` evaluates every `ema_*.pt` in a
run directory with the same SDE/`dopri5` protocol; `scripts/make_eval_curve_report.py` turns the
result into a best-checkpoint table and plot:

```bash
bash scripts/eval_cifar_curve.sh runs/cifar_drl_fix_test_eval/drl/beta0
uv run python scripts/make_eval_curve_report.py \
    --curve runs/cifar_drl_fix_test_eval/drl/beta0/eval_curve.jsonl \
    --base runs/cifar_drl_fix_test_eval/base_eval.jsonl
```

Conventions: time $t=0$ is noise, $t=1$ is data; velocity nets are called as `net(t, x)`; images are in $[-1, 1]$.

## Presentation artifacts

`uv run python scripts/make_plots.py` reads the saved toy/CIFAR logs (read-only) and writes
`runs/presentation/README.md` plus seven PNG figures under `runs/presentation/figures/`. The report
contains W₂/MMD² before→after tables for all 27 toy runs, CIFAR reward/KL dynamics, before/after
FID/FD-DINO/P/R bars, a sampler comparison, and the explicit `n=5000` (base) vs `n=10000`
(fine-tuned) caveat. Generated artifacts stay under the symlinked `runs/` data directory and are not
committed.

`uv run python scripts/make_cifar_rerun_report.py` does the same for the finished
`runs/cifar_grpo_200k_rerun` logs and writes `runs/presentation_200k/`: Markdown plus CSV/LaTeX
tables and eight PNG figures. The analysis is `dopri5`-only and compares every GRPO run against the
same-protocol base 200k evaluation in `runs/eval_base200k_n10000.jsonl` (`n=10000`, `seed=0`); it
covers β=0 vs β static, training/KL/discriminator curves, precision/recall, timing and the legacy
base-FM context. Figures are embedded in the Markdown as base64 so the report opens without relative
paths (`--no-embed-images` writes plain links instead). It reports the unfinished β iterative mode
explicitly instead of inventing data.
