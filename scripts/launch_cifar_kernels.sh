#!/usr/bin/env bash
# Kernel-comparison preset over scripts/launch_cifar_rerun.sh.
#
# Runs the MMD GRPO reward for each kernel from the kernel notes on the 200k base:
#   rbf        exp(-d^2 / (2 L^2))                  (reference, light Gaussian tails)
#   imq        (1 + d^2 / (2 L^2))^-beta            (polynomial tails; canonical WAE-MMD)
#   rq         (1 + d^2 / (2 alpha L^2))^-alpha     (scale mixture of Gaussians)
#   laplacian  exp(-||d||_p / L), p=1 here          (L1 Laplacian; p=2 equals Matern nu=1/2)
#   matern12   exp(-d / L)                          (Matern nu=1/2)
#   matern32   (1 + sqrt(3) r) exp(-sqrt(3) r)      (Matern nu=3/2)
#   matern52   (1 + sqrt(5) r + 5 r^2/3) exp(-sqrt(5) r)  (Matern nu=5/2)
#
# Output: runs/cifar_grpo_200k_kernels/mmd_<kernel>/<mode>/ (RBF stays in mmd/).
# Usage:
#   bash scripts/launch_cifar_kernels.sh
#   DRY_RUN=1 bash scripts/launch_cifar_kernels.sh
#   MMD_KERNELS="imq rq" MODES=beta0 bash scripts/launch_cifar_kernels.sh
# Any launcher env var (BASE, OUT, BATCH, ITERS, ...) still applies.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REWARDS="${REWARDS:-mmd}"
export MODES="${MODES:-beta0 beta_static}"
export MMD_KERNELS="${MMD_KERNELS:-rbf imq rq laplacian matern12 matern32 matern52}"
export MMD_P="${MMD_P:-1}"
export OUT="${OUT:-runs/cifar_grpo_200k_kernels}"
exec bash "$HERE/launch_cifar_rerun.sh" "$@"
