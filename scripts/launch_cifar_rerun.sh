#!/usr/bin/env bash
# Launch the full CIFAR-10 Flow-GRPO re-run on ema_0200000.pt.
#
# Grid: 3 rewards x 3 beta modes = 9 training runs.
#   drl    : online/updatable discriminator + non-saturating log D reward
#   mmd    : MMD with a selectable radial kernel (RBF by default)
#   energy : MMD with the -||z-z'|| kernel (reported as MMD+MSE)
#   modes  : beta0, beta_static, beta_iterative
#
# MMD kernels: set MMD_KERNELS to run several kernels as separate experiments, e.g.
#   MMD_KERNELS="rbf imq rq laplacian matern32 matern52" bash scripts/launch_cifar_rerun.sh
# The RBF run stays at $OUT/mmd; other kernels go to $OUT/mmd_<kernel>.
# Kernel shape overrides: MMD_SCALES ("0.5 1.0 2.0"), MMD_BANDWIDTH, MMD_N_REF, MMD_BETA (IMQ),
# MMD_ALPHA (RQ), MMD_P (Laplacian norm 1 or 2). The defaults reproduce the old RBF reward.
# scripts/launch_cifar_kernels.sh is a preset that runs the full kernel comparison.
#
# The discriminator is warmed up offline on the new base (same code as before), then keeps
# updating during GRPO. DINOv2 stays frozen throughout.
#
# By default every mode is evaluated at every saved checkpoint (EVAL_ALL_CHECKPOINTS=1): the
# FID/FD-DINO/P-R curve is appended to <mode>/eval_curve.jsonl, and the final-checkpoint rows are
# mirrored into <mode>/eval.jsonl for the report. Set EVAL_ALL_CHECKPOINTS=0 for final-only eval.
#
# Usage:
#   bash scripts/launch_cifar_rerun.sh
#   DRY_RUN=1 bash scripts/launch_cifar_rerun.sh          # print commands, write nothing
#   RESUME=1 bash scripts/launch_cifar_rerun.sh           # skip modes whose last.pt exists
#   MODES="beta0 beta_static" bash scripts/launch_cifar_rerun.sh
#   OUT=runs/other bash scripts/launch_cifar_rerun.sh
#   SAVE_WEIGHTS=0 bash scripts/launch_cifar_rerun.sh     # metrics only: no weights, no eval
#
# Env overrides: BASE, OUT, DISC, MODES, REWARDS, MMD_KERNELS, MMD_SCALES, MMD_BANDWIDTH,
#                MMD_N_REF, MMD_BETA, MMD_ALPHA, MMD_P, BATCH, ITERS, EVAL_N, EVAL_SAMPLER_ODE,
#                EVAL_ALL_CHECKPOINTS, SIGMA_A, EVAL_STEPS_SDE, LOGP_NORMALIZE, BASE_EVAL,
#                SAVE_WEIGHTS, DRL_CLIP, DRY_RUN, RESUME, SKIP_DISC, SKIP_EVAL, FORCE,
#                PYTHON_CMD.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASE="${BASE:-checkpoints/fm_cifar/ema_0200000.pt}"
OUT="${OUT:-runs/cifar_grpo_200k_rerun}"
DISC="${DISC:-checkpoints/disc/base200k.pt}"
MODES="${MODES:-beta0 beta_static beta_iterative}"
REWARDS="${REWARDS:-drl mmd energy}"
MMD_KERNELS="${MMD_KERNELS:-rbf}"
MMD_SCALES="${MMD_SCALES:-}"
MMD_BANDWIDTH="${MMD_BANDWIDTH:-}"
MMD_N_REF="${MMD_N_REF:-}"
MMD_BETA="${MMD_BETA:-}"
MMD_ALPHA="${MMD_ALPHA:-}"
MMD_P="${MMD_P:-}"
BATCH="${BATCH:-64}"
ITERS="${ITERS:-1000}"
EVAL_N="${EVAL_N:-10000}"
EVAL_SAMPLER_ODE="${EVAL_SAMPLER_ODE:-dopri5}"
EVAL_ALL_CHECKPOINTS="${EVAL_ALL_CHECKPOINTS:-1}"
SIGMA_A="${SIGMA_A:-0.3}"
EVAL_STEPS_SDE="${EVAL_STEPS_SDE:-10}"
# "sum" matches the 200k runs. "mean" rescales the effective clip and KL by prod(shape),
# so it is a separate hyperparameter regime and must be re-tuned (see notes/GRPO_RUN_PARAMS.md).
LOGP_NORMALIZE="${LOGP_NORMALIZE:-sum}"
# Evaluate the base with the same SDE-10/a protocol as the runs (writes $OUT/base_eval.jsonl).
BASE_EVAL="${BASE_EVAL:-1}"
# 0 = metrics-only run: forward --no-save_weights (no policy/disc checkpoints) and skip evaluation.
SAVE_WEIGHTS="${SAVE_WEIGHTS:-1}"
DRL_CLIP="${DRL_CLIP:-}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-0}"
SKIP_DISC="${SKIP_DISC:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
FORCE="${FORCE:-0}"
PYTHON_CMD="${PYTHON_CMD:-uv run python}"

read -r -a PY <<< "$PYTHON_CMD"

if [[ "$SAVE_WEIGHTS" == "0" && "$SKIP_EVAL" != "1" ]]; then
  echo "[run] SAVE_WEIGHTS=0: skipping evaluation (no checkpoints to load)"
  SKIP_EVAL=1
fi

run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '$'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

echo "== CIFAR-10 Flow-GRPO re-run =="
echo "base:     $BASE"
echo "disc:     $DISC"
echo "out:      $OUT"
echo "rewards:  $REWARDS"
echo "kernels:  $MMD_KERNELS"
echo "modes:    $MODES"
echo "batch:    $BATCH"
echo "iters:    $ITERS"
echo "eval_n:   $EVAL_N"
echo "eval_ode: $EVAL_SAMPLER_ODE"
echo "eval_all: $EVAL_ALL_CHECKPOINTS"
echo "sde:      steps=$EVAL_STEPS_SDE a=$SIGMA_A"
echo "logp:     $LOGP_NORMALIZE"
if [[ "$SKIP_EVAL" == "1" ]]; then
  echo "base_eval: 0 (evaluation skipped)"
else
  echo "base_eval: $BASE_EVAL"
fi
echo "save_wts: $SAVE_WEIGHTS"
echo "resume:   $RESUME"
echo "dry_run:  $DRY_RUN"
echo

check_file() {
  if [[ -f "$1" ]]; then
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "warning: missing artifact: $1" >&2
    return 0
  fi
  echo "ERROR: missing artifact: $1" >&2
  return 1
}

check_file "$BASE" || exit 1
check_file cache/cifar10_train_dino.pt || exit 1
if [[ "$SKIP_EVAL" != "1" ]]; then
  check_file cache/cifar10_train_inception_ref.pt || exit 1
fi

if [[ "$DRY_RUN" != "1" && "$RESUME" != "1" && "$FORCE" != "1" \
      && -d "$OUT" && -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
  echo "ERROR: output dir is not empty: $OUT" >&2
  echo "       choose another OUT, set RESUME=1 to continue, or FORCE=1 to append/overwrite." >&2
  exit 1
fi

if [[ "$BASE_EVAL" == "1" && "$SKIP_EVAL" != "1" && ! -f "$OUT/base_eval.jsonl" ]]; then
  echo "[base] evaluating $BASE (sde-$EVAL_STEPS_SDE a=$SIGMA_A, $EVAL_SAMPLER_ODE) -> $OUT/base_eval.jsonl"
  run "${PY[@]}" scripts/eval_fm.py --ckpt "$BASE" --n "$EVAL_N" --steps "$EVAL_STEPS_SDE" \
      --sampler sde --sde_a "$SIGMA_A" --out "$OUT/base_eval.jsonl"
  run "${PY[@]}" scripts/eval_fm.py --ckpt "$BASE" --n "$EVAL_N" --steps 100 \
      --sampler "$EVAL_SAMPLER_ODE" --out "$OUT/base_eval.jsonl"
fi

if [[ "$SKIP_DISC" != "1" && " $REWARDS " == *" drl "* ]]; then
  if [[ -f "$DISC" ]]; then
    echo "[drl] reusing warm-start discriminator: $DISC"
  elif [[ "$SAVE_WEIGHTS" == "0" ]]; then
    echo "[drl] no warm-start discriminator at $DISC; running online DRL from scratch (weights are not saved)"
    SKIP_DISC=1
  else
    name="$(basename "$DISC" .pt)"
    echo "[drl] training warm-start discriminator -> $DISC"
    run "${PY[@]}" scripts/train_discriminator.py --ckpt "$BASE" --name "$name" --out "$DISC"
  fi
fi

run_reward() {
  local reward="$1" kernel="$2" out_dir="$3"
  local cmd=("${PY[@]}" scripts/run_cifar_grpo.py
       --base "$BASE" --out_dir "$out_dir"
       --reward "$reward" --modes $MODES
       --batch "$BATCH" --iters "$ITERS" --eval_n "$EVAL_N"
       --sigma_a "$SIGMA_A" --logp_normalize "$LOGP_NORMALIZE"
       --eval_sampler_ode "$EVAL_SAMPLER_ODE" --eval_steps_sde "$EVAL_STEPS_SDE")
  if [[ "$reward" == "drl" ]]; then
    cmd+=(--drl_mode online --drl_kind nonsat)
    if [[ -n "$DRL_CLIP" ]]; then
      cmd+=(--drl_clip "$DRL_CLIP")
    fi
    if [[ "$SKIP_DISC" != "1" ]]; then
      cmd+=(--disc "$DISC")
    fi
  fi
  if [[ "$reward" == "mmd" ]]; then
    cmd+=(--mmd_kernel "$kernel")
    if [[ -n "$MMD_SCALES" ]]; then
      # Deliberate word splitting: MMD_SCALES is a space-separated list for --mmd_scales.
      # shellcheck disable=SC2206
      cmd+=(--mmd_scales $MMD_SCALES)
    fi
    if [[ -n "$MMD_BANDWIDTH" ]]; then cmd+=(--mmd_bandwidth "$MMD_BANDWIDTH"); fi
    if [[ -n "$MMD_N_REF" ]]; then cmd+=(--mmd_n_ref "$MMD_N_REF"); fi
    if [[ -n "$MMD_BETA" ]]; then cmd+=(--mmd_beta "$MMD_BETA"); fi
    if [[ -n "$MMD_ALPHA" ]]; then cmd+=(--mmd_alpha "$MMD_ALPHA"); fi
    if [[ -n "$MMD_P" ]]; then cmd+=(--mmd_p "$MMD_P"); fi
  fi
  if [[ "$RESUME" == "1" ]]; then
    cmd+=(--resume)
  fi
  if [[ "$SKIP_EVAL" == "1" ]]; then
    cmd+=(--skip_eval)
  elif [[ "$EVAL_ALL_CHECKPOINTS" == "1" ]]; then
    cmd+=(--eval_all_checkpoints)
  fi
  if [[ "$SAVE_WEIGHTS" == "0" ]]; then
    cmd+=(--no-save_weights)
  fi
  run "${cmd[@]}"
}

for reward in $REWARDS; do
  if [[ "$reward" == "mmd" ]]; then
    for kernel in $MMD_KERNELS; do
      if [[ "$kernel" == "rbf" ]]; then
        run_reward mmd "$kernel" "$OUT/mmd"
      else
        run_reward mmd "$kernel" "$OUT/mmd_$kernel"
      fi
    done
  else
    run_reward "$reward" "" "$OUT/$reward"
  fi
done

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT"
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT/LAUNCH_DONE"
  echo
  echo "done -> $OUT"
fi
