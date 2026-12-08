#!/usr/bin/env bash
# DRL-only fix check on the 200k base: train the online DRL reward, save no weights, skip eval.
#
# Thin preset over scripts/launch_cifar_rerun.sh (rewards=drl, SAVE_WEIGHTS=0), so the command
# grid stays in one place. Use it to answer "did the eval-mode dropout fix help?" from
# train.jsonl: iteration 1 should now have mean_abs_log_ratio ~= 0 and clip_frac ~= 0. No policy
# or discriminator checkpoints are written, and evaluation is skipped because eval_fm.py needs
# a checkpoint to load.
#
# Usage:
#   bash scripts/launch_cifar_drl_test.sh
#   DRY_RUN=1 bash scripts/launch_cifar_drl_test.sh
#   ITERS=200 MODES="beta0 beta_static" bash scripts/launch_cifar_drl_test.sh
#   OUT=runs/other bash scripts/launch_cifar_drl_test.sh
#
# Every overridable env var of launch_cifar_rerun.sh still applies (BASE, ITERS, BATCH, ...).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export REWARDS="${REWARDS:-drl}"
export MODES="${MODES:-beta0 beta_static beta_iterative}"
export OUT="${OUT:-runs/cifar_drl_fix_test}"
export SAVE_WEIGHTS=0

exec bash scripts/launch_cifar_rerun.sh
