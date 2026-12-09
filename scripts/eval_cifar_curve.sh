#!/usr/bin/env bash
# Evaluate every EMA checkpoint in one GRPO run directory to get an FID-vs-iteration curve.
#
# This answers "does the reward improve early and then degrade?" without re-running training.
# It uses the same evaluation protocol as the run's final eval: SDE-10 a=0.3 (the policy sampler
# GRPO trains) and/or adaptive Dormand-Prince (the main FID metric).
#
# Usage:
#   bash scripts/eval_cifar_curve.sh runs/cifar_drl_fix_test_eval/drl/beta0
#   DRY_RUN=1 bash scripts/eval_cifar_curve.sh <run_dir>
#   N=2000 SAMPLERS="dopri5" bash scripts/eval_cifar_curve.sh <run_dir>
#
# Env overrides: N, SEED, SIGMA_A, EVAL_STEPS_SDE, EVAL_STEPS_ODE, SAMPLERS, OUT, FORCE,
#                ALLOW_SMALL, PYTHON_CMD, DRY_RUN.
#
# The output is <run_dir>/eval_curve.jsonl. Build the table/plot with:
#   uv run python scripts/make_eval_curve_report.py --curve <run_dir>/eval_curve.jsonl \
#       --base <base_eval.jsonl>

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

N="${N:-10000}"
SEED="${SEED:-0}"
SIGMA_A="${SIGMA_A:-0.3}"
EVAL_STEPS_SDE="${EVAL_STEPS_SDE:-10}"
EVAL_STEPS_ODE="${EVAL_STEPS_ODE:-100}"
SAMPLERS="${SAMPLERS:-sde dopri5}"
FORCE="${FORCE:-0}"
ALLOW_SMALL="${ALLOW_SMALL:-0}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_CMD="${PYTHON_CMD:-uv run python}"
read -r -a PY <<< "$PYTHON_CMD"

RUN_DIR="${1:-}"
if [[ -z "$RUN_DIR" ]]; then
  echo "usage: bash scripts/eval_cifar_curve.sh <run_dir> [OUT=...]" >&2
  exit 2
fi
RUN_DIR="${RUN_DIR%/}"
if [[ ! -d "$RUN_DIR" ]]; then
  echo "ERROR: not a directory: $RUN_DIR" >&2
  exit 1
fi
OUT="${OUT:-$RUN_DIR/eval_curve.jsonl}"

shopt -s nullglob
CKPTS=("$RUN_DIR"/ema_*.pt)
if (( ${#CKPTS[@]} == 0 )); then
  if [[ -f "$RUN_DIR/last.pt" ]]; then
    CKPTS=("$RUN_DIR/last.pt")
  else
    echo "ERROR: no ema_*.pt (or last.pt) checkpoints in $RUN_DIR" >&2
    exit 1
  fi
fi
IFS=$'\n' CKPTS=($(printf '%s\n' "${CKPTS[@]}" | sort)); unset IFS

# A full CIFAR UNet checkpoint (ema + model, fp32) is ~286 MB. Truncated sync copies are a
# frequent local failure; fail before spending GPU time on a broken file.
for ck in "${CKPTS[@]}"; do
  size="$(stat -c%s "$ck")"
  if (( size < 50 * 1024 * 1024 )); then
    msg="checkpoint looks truncated: $ck ($size bytes; a CIFAR UNet checkpoint is ~286 MB)"
    if [[ "$DRY_RUN" != "1" && "$ALLOW_SMALL" != "1" ]]; then
      echo "ERROR: $msg" >&2
      echo "       re-sync the checkpoint or set ALLOW_SMALL=1 if it is genuinely small." >&2
      exit 1
    fi
    echo "warning: $msg" >&2
  fi
done

if [[ -e "$OUT" && "$FORCE" != "1" ]]; then
  echo "ERROR: output already exists: $OUT (set FORCE=1 to append)" >&2
  exit 1
fi

for sampler in $SAMPLERS; do
  case "$sampler" in
    sde) sampler_args=(--sampler sde --sde_a "$SIGMA_A" --steps "$EVAL_STEPS_SDE") ;;
    dopri5) sampler_args=(--sampler dopri5 --steps "$EVAL_STEPS_ODE") ;;
    ode) sampler_args=(--sampler ode --steps "$EVAL_STEPS_ODE") ;;
    *)
      echo "ERROR: unknown sampler: $sampler (choose sde, dopri5, ode)" >&2
      exit 2
      ;;
  esac
  # shellcheck disable=SC2206
  cmd=("${PY[@]}" scripts/eval_fm.py --ckpt "${CKPTS[@]}" --n "$N" --seed "$SEED"
       "${sampler_args[@]}" --out "$OUT")
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '$'
    printf ' %q' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
done

if [[ "$DRY_RUN" != "1" ]]; then
  echo "wrote $OUT"
  echo "next: uv run python scripts/make_eval_curve_report.py --curve $OUT --base <base_eval.jsonl>"
fi
