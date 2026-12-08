#!/usr/bin/env bash
# Launch the full CIFAR-10 Flow-GRPO re-run on ema_0200000.pt.
#
# Grid: 3 rewards x 3 beta modes = 9 training runs.
#   drl    : online/updatable discriminator + non-saturating log D reward
#   mmd    : RBF-kernel MMD
#   energy : MMD with the -||z-z'|| kernel (reported as MMD+MSE)
#   modes  : beta0, beta_static, beta_iterative
#
# The discriminator is warmed up offline on the new base (same code as before), then keeps
# updating during GRPO. DINOv2 stays frozen throughout.
#
# Usage:
#   bash scripts/launch_cifar_rerun.sh
#   DRY_RUN=1 bash scripts/launch_cifar_rerun.sh          # print commands, write nothing
#   RESUME=1 bash scripts/launch_cifar_rerun.sh           # skip modes whose last.pt exists
#   MODES="beta0 beta_static" bash scripts/launch_cifar_rerun.sh
#   OUT=runs/other bash scripts/launch_cifar_rerun.sh
#   SAVE_WEIGHTS=0 bash scripts/launch_cifar_rerun.sh     # metrics only: no weights, no eval
#
# Env overrides: BASE, OUT, DISC, MODES, REWARDS, BATCH, ITERS, EVAL_N, EVAL_SAMPLER_ODE,
#                SIGMA_A, EVAL_STEPS_SDE, LOGP_NORMALIZE, BASE_EVAL, SAVE_WEIGHTS, DRL_CLIP,
#                DRY_RUN, RESUME, SKIP_DISC, SKIP_EVAL, FORCE, PYTHON_CMD.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASE="${BASE:-checkpoints/fm_cifar/ema_0200000.pt}"
OUT="${OUT:-runs/cifar_grpo_200k_rerun}"
DISC="${DISC:-checkpoints/disc/base200k.pt}"
MODES="${MODES:-beta0 beta_static beta_iterative}"
REWARDS="${REWARDS:-drl mmd energy}"
BATCH="${BATCH:-64}"
ITERS="${ITERS:-1000}"
EVAL_N="${EVAL_N:-10000}"
EVAL_SAMPLER_ODE="${EVAL_SAMPLER_ODE:-dopri5}"
SIGMA_A="${SIGMA_A:-0.3}"
EVAL_STEPS_SDE="${EVAL_STEPS_SDE:-10}"
# "sum" matches the 200k runs. "mean" rescales the effective clip and KL by prod(shape),
# so it is a separate hyperparameter regime and must be re-tuned (see GRPO_RUN_PARAMS.md).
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
echo "modes:    $MODES"
echo "batch:    $BATCH"
echo "iters:    $ITERS"
echo "eval_n:   $EVAL_N"
echo "eval_ode: $EVAL_SAMPLER_ODE"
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

for reward in $REWARDS; do
  cmd=("${PY[@]}" scripts/run_cifar_grpo.py
       --base "$BASE" --out_dir "$OUT/$reward"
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
  if [[ "$RESUME" == "1" ]]; then
    cmd+=(--resume)
  fi
  if [[ "$SKIP_EVAL" == "1" ]]; then
    cmd+=(--skip_eval)
  fi
  if [[ "$SAVE_WEIGHTS" == "0" ]]; then
    cmd+=(--no-save_weights)
  fi
  run "${cmd[@]}"
done

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT"
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT/LAUNCH_DONE"
  echo
  echo "done -> $OUT"
fi
