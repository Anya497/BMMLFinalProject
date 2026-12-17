# CIFAR-10 Flow-GRPO run parameters (T7 re-run, `ema_0200000`)

Frozen snapshot of **every** parameter used by the T7 CIFAR-10 GRPO re-run:
3 rewards × 3 β modes on the 200k-step base. Written 2026-12-07 from code commit
`641495c`; the evaluation sampler was later switched to Dormand-Prince (T9). The launch entry
point is:

```bash
bash scripts/launch_cifar_rerun.sh
```

The authoritative source is always the code (`scripts/launch_cifar_rerun.sh`,
`scripts/run_cifar_grpo.py`, `scripts/train_cifar_grpo.py`, `src/drlft/`). This file is the
point-in-time manifest for the experiment; each run also writes the resolved `args` to
`night_summary.json` and the resolved `config` into every checkpoint.

---

## 1. Models and artifacts

| Role | Path / object | Details |
|---|---|---|
| Base policy | `checkpoints/fm_cifar/ema_0200000.pt` | EMA weights, step 200000. Loaded as the trainable policy `net`. |
| Velocity net | `torchcfm` CIFAR UNet (`torchcfm.models.unet.unet.UNetModelWrapper`) | ~35.7M params. `dim=(3,32,32)`, `num_res_blocks=2`, `num_channels=128`, `channel_mult=[1,2,2,2]`, `num_heads=4`, `num_head_channels=64`, `attention_resolutions="16"`, `dropout=0.1`. Called as `net(t, x)`, `t=0` noise → `t=1` data. |
| KL anchor `net_ref` | frozen `deepcopy(net)` | Created only when `beta > 0`; `eval()`, `requires_grad_(False)`. |
| Reward features `φ` | DINOv2-S/14 (`torch.hub facebookresearch/dinov2`, `dinov2_vits14`) | CLS token, 384-d. Input resized to 224×224 (bicubic), ImageNet mean/std. Frozen and `eval()`; only used under `no_grad`. |
| FID / P-R features | Inception-v3 (`torch_fidelity` `inception-v3-compat`, pool3) | 2048-d, frozen, `eval()`. Used only by evaluation. |
| DRL discriminator | `checkpoints/disc/base200k.pt` | MLP logit on 384-d DINO features: `(Linear→SiLU→Dropout)^(depth-1) → Linear(…,1)`, `hidden=512`, `depth=3`, `dropout=0.1`. Input standardized by stored `mu`/`sd`. Optional warm start in online mode; required for static mode. |
| Train DINO cache | `cache/cifar10_train_dino.pt` | 50000×384 real train features. Reference set for MMD/Energy; positives for DRL. |
| Inception reference | `cache/cifar10_train_inception_ref.pt` | FID mean/σ of train set + fixed 10000-feature P/R subset (`seed=0`). |
| Inception fallback | `cache/cifar10_train_inception.pt` | Used only if the compact reference is absent. |
| Discriminator negatives cache | `checkpoints/disc/base200k_neg_dino.pt` | 50000 DINO features of base-model SDE samples, reused across warm-start runs. |
| Dataset | CIFAR-10, 50000 train images | Model space `[-1, 1]`; extractors receive `to_uint8(x)` (`round((x.clamp(-1,1)+1)*127.5)`). |

---

## 2. Data splits, training and validation

There is **no custom split file**: the project uses the official CIFAR-10 split written by
`scripts/prepare_cifar10.py`.

| Split | Files | Size | Used for |
|---|---|---|---|
| train | `data/cifar10/train_x.npy`, `train_y.npy` | 50000 | base FM training; DINO/Inception reference features; DRL positives; MMD/Energy reference; FID / FD-DINO / P-R reference |
| test | `data/cifar10/test_x.npy`, `test_y.npy` | 10000 | only optional sanity stats in the offline discriminator; **not** used for reported metrics |

Feature caches mirror the split and keep the image order: `cache/cifar10_{split}_{extractor}.pt`.

Per stage:

- **Base FM** (`scripts/train_fm.py`): samples only `train`, with replacement, plus a random
  horizontal flip. There is no validation split, no validation loss and no early stopping. Model
  selection is simply choosing an EMA milestone (`ema_0050000`, `ema_0100000`, `ema_0200000`).
- **Offline discriminator** (`scripts/train_discriminator.py`): positives = cached train DINO
  features; negatives = 50000 base-policy SDE samples (no real images). Internally the balanced
  pos/neg set is split 90/10 (`val_frac=0.1`, `seed=0`) to restore the best-validation-BCE epoch;
  this random split is reproducible by seed but is not stored as index lists. Test DINO features are
  optional sanity statistics only.
- **GRPO** (`scripts/train_cifar_grpo.py`): loads no real images. DRL positives and the
  MMD/Energy reference come from `cache/cifar10_train_dino.pt`. There is no validation split and no
  early stopping; training is a fixed `iters=1000`. The only progress signal is `train.jsonl`
  (reward/KL/disc metrics) plus the final evaluation.
- **Evaluation** (`scripts/eval_fm.py`): generated images are compared to **train** references:
  FID mean/σ from all 50000 train Inception features; FD-DINO from all 50000 train DINO features;
  Precision/Recall against a fixed 10000-feature train subset (`n_pr=10000`, `seed=0`, stored inside
  `cifar10_train_inception_ref.pt`). The test split is not used.

Consequence: the reported metrics measure fit/quality against the **train** reference, not a
held-out test score. Fixed generator seed (0) and reference seeds make checkpoint comparisons
reproducible.

Toy runs use analytic synthetic distributions (no split); their reference sample is drawn once with
`seed=123`, and evaluation uses fresh samples from the same analytic distribution.

## 3. Run grid and output layout

| Reward | Meaning | β modes |
|---|---|---|
| `drl` | online discriminator, non-saturating `log D` | `beta0`, `beta_static`, `beta_iterative` |
| `mmd` | RBF multi-kernel MMD vs real DINO features | `beta0`, `beta_static`, `beta_iterative` |
| `energy` | Energy distance / MMD with kernel `k(z,z')=-‖z−z'‖` (shown as **MMD+MSE**) | `beta0`, `beta_static`, `beta_iterative` |

Output root: `runs/cifar_grpo_200k_rerun/<reward>/<mode>/`
- `train.jsonl` — per-logged-iteration metrics (GRPO + `gpu_peak_*`; DRL adds `disc_loss`, `disc_acc`).
- `ema_XXXXXXX.pt`, `last.pt` — policy checkpoints (`{"ema","model","step","config"}`), compatible with `scripts/eval_fm.py`.
- `disc_last.pt` — online-DRL discriminator (`{"state","config"}`), DRL runs only.
- `train.log`, `eval.log`, `eval.jsonl`.
- `runs/cifar_grpo_200k_rerun/<reward>/night_summary.json` — resolved `args` + per-run timings/return codes.

Old results (`runs/cifar_grpo_20k/`, `runs/cifar_grpo_mmd_energy_20k/`) are never touched.

---

## 4. Shared GRPO / optimization parameters (all 9 runs)

| Parameter | Value | Source |
|---|---|---|
| `iters` | 1000 | runner default / launcher |
| `batch` | 64 | runner default / launcher |
| `n_steps` (SDE rollout) | 10 | `GRPOConfig` / runner |
| `sigma_a` | 0.3 | `GRPOConfig` / runner |
| `sigma_t` | `a·sqrt((1−t)/t)`, evaluated at `max(t, t_min)` with `t_min=0.1` | `FlowGRPOSigma` |
| Time grid | `linspace(0, 1, 11)` (11 points, 10 steps) | `time_grid` |
| `ode_last_step` | `True` (last step into `t=1` is deterministic, logp excluded) | `GRPOConfig` |
| `amp_policy` | `False` (fp32/TF32 forward for log-prob stability) | `GRPOConfig` |
| `ppo_epochs` | 4 | `GRPOConfig` / runner |
| `clip_eps` | 0.2 | `GRPOConfig` / train |
| `lr` (policy) | `1e-6` | runner |
| `weight_decay` (policy) | 0.0 | runner |
| `max_grad_norm` (policy) | 1.0 | `GRPOConfig` |
| `adv_eps` | `1e-8` | `GRPOConfig` |
| `logp_normalize` | `sum` (sum over all 3072 pixel dims) | runner |
| `train_steps` | `None` → all eligible steps (`0..8` with `ode_last_step=True`) | `GRPOConfig` |
| `per_step_backward` | `True` (one activation graph alive; same update, lower peak memory) | runner |
| `ema_decay` | 0.999 | train |
| `save_every` | 200 | runner |
| `log_every` | 10 (iteration 1 always logged) | runner |
| `seed` | 0 | train |
| `device` | `cuda` | train |
| TF32 / cuDNN | `allow_tf32=True`, `cudnn.benchmark=True` on CUDA | train |
| Autocast dtype | bf16 on compute capability ≥ 8, else fp16 | `amp_dtype` |

The rollout is the marginal-preserving Flow-GRPO SDE:
`score=(t·v−x)/(1−t)`, `drift=v+½σ²·score`, `X_{k+1}~N(X_k+drift·dt, σ²dt)`.
Advantages are group-normalized over the rollout batch (group = batch for unconditional CIFAR).

---

## 5. β / KL modes

| Mode | `--beta` | `--mode` | Anchor |
|---|---|---|---|
| `beta0` | 0.0 | static (unused, no anchor) | none |
| `beta_static` | 0.01 | `static` | frozen copy of the 200k base, never updated |
| `beta_iterative` | 0.01 | `iterative` | refreshed to the current policy every `anchor_refresh=200` iterations |

KL is the per-step Gaussian KL penalty against `net_ref` on the SDE transition, added as `beta·KL`
to the PPO loss.

---

## 6. Reward settings

### 5.1 DRL (online, non-saturating)

| Parameter | Value |
|---|---|
| `drl_mode` | `online` |
| `drl_kind` | `nonsat` → `r = log D = −softplus(−s)` |
| `drl_clip` | `None` (no logit clamp) |
| Warm start | `checkpoints/disc/base200k.pt` (`--disc`) |
| Discriminator update | once per GRPO iteration (inside rollout collection), `disc_steps` optimizer steps |
| `disc_lr` | `1e-4` (AdamW) |
| `disc_steps` | 1 |
| `disc_bs` | 256 |
| `disc_replay` | 4 rollout batches (up to 4×64 = 256 older fakes) |
| `disc_wd` | `1e-4` |
| `disc_hidden` / `disc_depth` / `disc_dropout` | 512 / 3 / 0.1 |
| Discriminator grad clip | 1.0 |
| Positives | random 256 cached real train DINO features |
| Negatives | 256 from pool `{current rollout (64)} ∪ {replay (≤256)}` |

Ordering: the rollout is scored with the **pre-update** discriminator, then the discriminator takes a
BCE step on that same batch; the next rollout sees the update (one-step lag / simultaneous GAN).
DINOv2 stays frozen; only the small MLP updates. `disc_loss`/`disc_acc` are logged.

### 5.2 MMD (selectable multi-kernel; `rbf` in this run)

| Parameter | Value |
|---|---|
| `kernel` | `rbf` for this rerun; also `imq`, `rq`, `laplacian`, `matern12`, `matern32`, `matern52` |
| `n_ref` | 5000 (random reference subsample per call) |
| `bandwidth` | `None` → median pairwise distance on a 4000-sample subsample of the 50k reference |
| `scales` | `(0.5, 1.0, 2.0)` |
| `kernel_beta` | 0.5 (IMQ tail exponent β > 0) |
| `kernel_alpha` | 1.0 (RQ scale-mixture shape α > 0) |
| `kernel_p` | 2 (Laplacian norm p ∈ {1,2}; p=2 equals `matern12`) |
| `seed` | 0 |
| Reward | attraction to reference − within-batch repulsion |

All kernels share the multi-scale rule `L = s·h` for `s` in `scales` and are normalized to
`k(x,x)=1`; the table below uses `d = ‖z−z'‖` and `r = d/L`.

| Kernel | Formula | Tail |
|---|---|---|
| `rbf` | `exp(−d²/(2L²))` | Gaussian, light |
| `imq` | `(1 + d²/(2L²))^(−β)` | polynomial |
| `rq` | `(1 + d²/(2αL²))^(−α)` | polynomial (scale mixture of RBFs) |
| `laplacian` | `exp(−‖d‖_p/L)` | exponential |
| `matern12` | `exp(−r)` | exponential (Matérn ν=1/2) |
| `matern32` | `(1+√3 r)exp(−√3 r)` | slower exponential (ν=3/2) |
| `matern52` | `(1+√5 r+5r²/3)exp(−√5 r)` | slower exponential (ν=5/2) |

The kernels keep a usable reward/advantage signal for far samples where the Gaussian RBF tail
vanishes. GRPO still uses the reward as a zeroth-order signal (the feature map stays frozen and
under `no_grad`), so this changes the advantage, not `grad_x r`. The preset
`scripts/launch_cifar_kernels.sh` runs the full comparison; see `README.md` for the command.

### 5.3 Energy (MMD+MSE)

| Parameter | Value |
|---|---|
| `n_ref` | 5000 (random reference subsample per call) |
| `seed` | 0 |
| Kernel / reward | `k(z,z') = −‖z−z'‖`; `r_i = mean_{j≠i}‖z_i−z_j‖ − mean_j‖z_i−y_j‖` |

Both MMD and Energy are batch rewards on DINO features and use the same 5000-sample reference draw.

---

## 7. Offline discriminator warm start (`scripts/train_discriminator.py`)

Run only if `checkpoints/disc/base200k.pt` is missing (the launcher does it automatically).

| Parameter | Value |
|---|---|
| `--ckpt` | `checkpoints/fm_cifar/ema_0200000.pt` |
| `--name` / `--out` | `base200k` / `checkpoints/disc/base200k.pt` |
| `--n_neg` | 50000 SDE samples of the base policy |
| Negatives sampler | `sde_steps=10`, `sde_a=0.3`, `amp=True`, batch 500 |
| `--epochs` | 50 (best validation BCE restored) |
| `--hidden` / `--depth` / `--dropout` | 512 / 3 / 0.1 |
| `--seed` | 12345 (negative generation) |
| Inner training (`train_discriminator`) | balanced classes, `val_frac=0.1`, `bs=512`, `lr=1e-3`, `wd=1e-4`, `seed=0` |
| Feature normalization | `mu`/`sd` from the balanced training split |

---

## 8. Evaluation protocol

Run by `run_cifar_grpo.py` after training each mode. By default (`--eval_all_checkpoints`, the
launcher's `EVAL_ALL_CHECKPOINTS=1`) every saved `ema_XXXXXXX.pt` is evaluated, producing the
FID-vs-iteration curve; with `EVAL_ALL_CHECKPOINTS=0` only `last.pt` is evaluated.

| Parameter | Value |
|---|---|
| Checkpoint | every `<mode>/ema_*.pt` (default), or just `<mode>/last.pt` |
| `n` | 10000 generated images |
| SDE sampler | `--sampler sde --steps 10 --sde_a 0.3` (the GRPO policy sampler) |
| ODE sampler | `--sampler dopri5 --sde_a 0.3` (adaptive Dormand-Prince; `sde_a` unused; `--steps` ignored, NFE is adaptive) |
| ODE solver settings | `torchdiffeq` `dopri5`, fp32, `atol=rtol=1e-5` |
| `seed` | 0 |
| Sampling batch | 500 |
| Metrics | FID (Inception vs train 50k), FD-DINO (DINOv2-S vs train 50k), Precision/Recall (k=3, vs 10000 fixed train features, seed 0) |
| Output | one row per checkpoint appended to `<mode>/eval_curve.jsonl`; the final-step rows are mirrored to `<mode>/eval.jsonl` |

`--eval_sampler_ode {dopri5,ode}` selects the deterministic sampler; the default is `dopri5`.
Euler (`--eval_sampler_ode ode --eval_steps_ode 100`) remains available but is not the reported
protocol. Dormand-Prince is **evaluation-only**: GRPO training still rolls out the analytic-log-prob
Euler–Maruyama SDE, because an adaptive ODE solver has no per-step transition log-prob to optimise.

Fair comparison requires the same `n`, `seed`, samplers, checkpoint protocol and reference features
across base and fine-tuned models. Any base number produced with the Euler sampler must be re-evaluated
with `dopri5` (`n=10000`, `seed=0`) before comparing it with these runs. The same-protocol base 200k
eval is now stored in `runs/eval_base200k_n10000.jsonl`; regenerate it with:

```bash
python scripts/eval_fm.py --ckpt checkpoints/fm_cifar/ema_0200000.pt --n 10000 --sampler dopri5 \
  --out runs/eval_base200k_n10000.jsonl
```

The report generator consumes this file by default; the older `runs/fid_curve.jsonl` is used only as
legacy context (Euler-100, `n=5000`).

---

## 8b. Post-run correction: eval-mode policy (dropout bug)

The 200k rerun above was trained with `GRPOTrainer` calling `net.train()`. The CIFAR UNet has 22
`nn.Dropout(0.1)` modules, so `sde_rollout` (which produces `old_logp`) and the PPO recomputation of
`log pi_theta` used **different dropout masks**. At iteration 1, with the weights still identical to
the base, the logs already show this for every reward:

| run (`iter=1`) | `mean|log rho|` | `clip_frac` | `KL` |
|---|---:|---:|---:|
| mmd / beta0 | 2.3265 | 0.7422 | 0.0000 |
| mmd / beta_static | 2.3268 | 0.7422 | 1.1973 |
| energy / beta0 | 2.3265 | 0.7426 | 0.0000 |
| energy / beta_static | 2.3265 | 0.7422 | 1.1973 |
| drl / beta0 | 2.3420 | 0.7378 | 0.0000 |
| drl / beta_static | 2.3424 | 0.7391 | 1.2206 |

`net_ref` was already in `eval()`, so the KL was nonzero before the first update as well. The policy
being trained was also not the deterministic policy that `scripts/eval_fm.py` evaluates.

**Fix:** `GRPOTrainer` now forces `net` and `net_ref` into `eval()` (constructor and `train_step`),
and `scripts/train_cifar_grpo.py` loads the policy in `eval()`. A regression test with a dropout net
asserts `ratio = 1`, `KL = 0` and `clip_frac = 0` before the first update.

**Interpretation:** `runs/presentation_200k` and the tables below are diagnostics of the buggy run,
not a fair test of Flow-GRPO. Re-run the grid after this fix before drawing conclusions.

### Logp normalization

`logp_normalize` stays `sum` (the true path log-prob, matching the 200k runs). `mean` is available
(`LOGP_NORMALIZE=mean`, or `--logp_normalize mean`) but is **not** a drop-in fix: at fixed
`clip_eps=0.2` and `beta=0.01`, dividing the log-prob by `3072` rescales the effective trust region
by `1/3072` and makes `beta*KL` `3072x` stronger relative to the surrogate. Treat it as a new
hyperparameter regime and re-tune `clip_eps`/`lr`/`beta` while watching `clip_frac`.

### Base SDE eval

The report protocol needs the base evaluated with the same sampler as the fine-tuned models. The
launcher now writes `$OUT/base_eval.jsonl` (SDE-10 `a=0.3` and the configured ODE sampler) before
the grid, unless `BASE_EVAL=0` or the file already exists. The standalone command is:

```bash
uv run python scripts/eval_fm.py --ckpt checkpoints/fm_cifar/ema_0200000.pt \
  --n 10000 --steps 10 --sampler sde --sde_a 0.3 --seed 0 \
  --out runs/eval_base200k_sde10.jsonl
```

The existing `runs/eval_base200k_n10000.jsonl` only has the `dopri5` row, so SDE numbers for the base
were previously not comparable to the per-mode `eval.jsonl` SDE rows.

### DRL-only fix check without weights

`scripts/launch_cifar_drl_test.sh` is a preset over the launcher (`REWARDS=drl`,
`MODES="beta0 beta_static"`, `SAVE_WEIGHTS=0`). It writes `train.jsonl` and `night_summary.json`
only: no policy or discriminator checkpoints, and no evaluation (there is nothing for `eval_fm.py`
to load). Use it to verify the dropout fix before committing GPU time to a full weighted grid.
Iteration 1 should have `mean_abs_log_ratio ~= 0` and `clip_frac ~= 0`; the pre-fix values were
~2.33 and ~0.74. `SAVE_WEIGHTS=0` is also available directly on the main launcher for any reward
subset.

### Early-stopping and learning-rate checks

FID can peak before the final iteration (the reported Energy step-600 result is an example). Use
the EMA checkpoints that `--save_every` writes:

```bash
bash scripts/eval_cifar_curve.sh runs/cifar_drl_fix_test_eval/drl/beta0
uv run python scripts/make_eval_curve_report.py \
  --curve runs/cifar_drl_fix_test_eval/drl/beta0/eval_curve.jsonl \
  --base runs/cifar_drl_fix_test_eval/base_eval.jsonl
```

The script evaluates every `ema_*.pt` with SDE-10/`a=0.3` and `dopri5`, refuses obviously truncated
checkpoints, and writes `eval_curve.jsonl` next to them. Compare **best-checkpoint** FID, not only
the step-1000 row, when comparing learning rates. At `lr=1e-6` the fixed DRL run had iter-1
`mean|log rho| ~= 0.03` and `clip_frac ~= 0.036`; the per-iteration drift grows roughly linearly
with `lr`, while KL grows roughly quadratically, so `2e-6`/`5e-6` mainly move the FID peak earlier
and make `beta_static`'s KL term stronger.

---

## 9. Launch interface and overrides

```bash
bash scripts/launch_cifar_rerun.sh
DRY_RUN=1 bash scripts/launch_cifar_rerun.sh    # print commands, write nothing
RESUME=1 bash scripts/launch_cifar_rerun.sh     # skip modes whose last.pt exists
```

| Env var | Default |
|---|---|
| `BASE` | `checkpoints/fm_cifar/ema_0200000.pt` |
| `OUT` | `runs/cifar_grpo_200k_rerun` |
| `DISC` | `checkpoints/disc/base200k.pt` |
| `MODES` | `beta0 beta_static beta_iterative` |
| `REWARDS` | `drl mmd energy` |
| `MMD_KERNELS` | `rbf` (space-separated list; each non-RBF kernel writes `$OUT/mmd_<kernel>`) |
| `MMD_SCALES` | empty → `0.5 1.0 2.0` in code |
| `MMD_BANDWIDTH` / `MMD_N_REF` | empty → median pairwise distance / 5000 in code |
| `MMD_BETA` / `MMD_ALPHA` / `MMD_P` | empty → 0.5 / 1.0 / 2 in code |
| `BATCH` | 64 |
| `ITERS` | 1000 |
| `EVAL_N` | 10000 |
| `EVAL_SAMPLER_ODE` | `dopri5` (`ode` for the legacy Euler sampler) |
| `EVAL_ALL_CHECKPOINTS` | 1 (evaluate every `ema_*.pt`; 0 evaluates only `last.pt`) |
| `SIGMA_A` | 0.3 |
| `EVAL_STEPS_SDE` | 10 |
| `LOGP_NORMALIZE` | `sum` (`mean` is opt-in, see §8b) |
| `BASE_EVAL` | 1 (write `$OUT/base_eval.jsonl`) |
| `SAVE_WEIGHTS` | 1 (0 = metrics-only: no checkpoints, evaluation skipped, see §8b) |
| `DRL_CLIP` | empty (`None`) |
| `DRY_RUN` / `RESUME` / `SKIP_DISC` / `SKIP_EVAL` / `FORCE` | 0 |
| `PYTHON_CMD` | `uv run python` |

---

## 10. Exact resolved commands

Launcher-level commands (as printed by `DRY_RUN=1`):

```bash
uv run python scripts/run_cifar_grpo.py \
  --base checkpoints/fm_cifar/ema_0200000.pt --out_dir runs/cifar_grpo_200k_rerun/drl \
  --reward drl --modes beta0 beta_static beta_iterative --batch 64 --iters 1000 --eval_n 10000 \
  --sigma_a 0.3 --logp_normalize sum --eval_sampler_ode dopri5 --eval_steps_sde 10 --eval_all_checkpoints \
  --drl_mode online --drl_kind nonsat --disc checkpoints/disc/base200k.pt

uv run python scripts/run_cifar_grpo.py \
  --base checkpoints/fm_cifar/ema_0200000.pt --out_dir runs/cifar_grpo_200k_rerun/mmd \
  --reward mmd --modes beta0 beta_static beta_iterative --batch 64 --iters 1000 --eval_n 10000 \
  --sigma_a 0.3 --logp_normalize sum --eval_sampler_ode dopri5 --eval_steps_sde 10 --eval_all_checkpoints

uv run python scripts/run_cifar_grpo.py \
  --base checkpoints/fm_cifar/ema_0200000.pt --out_dir runs/cifar_grpo_200k_rerun/energy \
  --reward energy --modes beta0 beta_static beta_iterative --batch 64 --iters 1000 --eval_n 10000 \
  --sigma_a 0.3 --logp_normalize sum --eval_sampler_ode dopri5 --eval_steps_sde 10 --eval_all_checkpoints
```

Fully expanded training command for the representative DRL / `beta_static` run:

```bash
python scripts/train_cifar_grpo.py \
  --base checkpoints/fm_cifar/ema_0200000.pt --reward drl \
  --iters 1000 --batch 64 --n_steps 10 --sigma_a 0.3 --ppo_epochs 4 --lr 1e-6 \
  --beta 0.01 --logp_normalize sum --per_step_backward --save_every 200 --log_every 10 \
  --out_dir runs/cifar_grpo_200k_rerun/drl/beta_static \
  --disc_path checkpoints/disc/base200k.pt --drl_mode online --drl_kind nonsat \
  --disc_lr 1e-4 --disc_steps 1 --disc_bs 256 --disc_replay 4 --disc_wd 1e-4 \
  --disc_hidden 512 --disc_depth 3 --disc_dropout 0.1 \
  --mode static --anchor_refresh 200
```

Differences from that command:
- `beta0`: `--beta 0.0`, no `--mode`/`--anchor_refresh`.
- `beta_iterative`: `--beta 0.01 --mode iterative --anchor_refresh 200`.
- `mmd`/`energy`: drop `--disc_path`, `--drl_mode`, `--drl_kind`, `--drl_*` and `--disc_*`.
- `mmd` only: add `--mmd_kernel <kernel>` (default `rbf`) and any of `--mmd_scales`,
  `--mmd_bandwidth`, `--mmd_n_ref`, `--mmd_beta`, `--mmd_alpha`, `--mmd_p`. The commands above keep
  the RBF default, matching this rerun.
- `--disc_path` is added only because `--disc` was provided; online DRL can start from scratch.

Evaluation commands per mode: the runner passes every `ema_*.pt` to one `eval_fm.py` call per
sampler into `<mode>/eval_curve.jsonl` (shown here schematically as `<mode>/ema_*.pt`), then mirrors
the final-step rows into `<mode>/eval.jsonl`. With `--eval_all_checkpoints` omitted only `last.pt`
is evaluated and written straight to `eval.jsonl`.

```bash
python scripts/eval_fm.py --ckpt <mode>/ema_*.pt --n 10000 --steps 10 \
  --sampler sde --sde_a 0.3 --out <mode>/eval_curve.jsonl
python scripts/eval_fm.py --ckpt <mode>/ema_*.pt --n 10000 \
  --sampler dopri5 --sde_a 0.3 --out <mode>/eval_curve.jsonl
```
