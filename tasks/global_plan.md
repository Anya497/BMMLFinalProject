# Global plan

Integration branch: `anya` (from `git config --get agent.integrationBranch`; falls back to `main`).

## Batch: make the 200k Flow-GRPO pipeline a valid PPO experiment

Context: the 200k rerun (`runs/cifar_grpo_200k_rerun`) used the policy in `train()` mode
with `dropout=0.1`, so the rollout log-prob and the PPO log-prob used different dropout
masks. At iteration 1, with identical weights, `mean|log rho| ~= 2.33` and `clip_frac ~= 0.74`
for every reward. This makes the reported 200k deltas a diagnostic, not a fair GRPO test.

| ID | Task | Depends on | Status |
|---|---|---|---|
| T1 | Fix the eval-mode dropout bug in GRPO, expose logp normalization, add the base-200k SDE eval, a DRL-only no-weights check and checkpoint FID curves | — | [in progress] |

Potential overlap: none (single task). Shared infrastructure reused: `GRPOConfig` /
`normalize_logp` in `src/drlft/grpo.py`, `scripts/eval_fm.py`, `scripts/launch_cifar_rerun.sh`.
