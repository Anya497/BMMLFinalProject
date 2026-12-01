# Global Plan

## Batch: Flow-GRPO implementation (GRPO.md)

- Integration branch: `main`
- Goal: implement Flow-GRPO for toy and CIFAR as specified in `GRPO.md`, using existing infrastructure in `src/drlft/` and artifacts in `../pretrain` (symlinked as `checkpoints/`, `cache/`, `runs/`).

| ID | Description | Dependencies | Status |
|---|---|---|---|
| T1 | Implement `src/drlft/grpo.py`: Flow-GRPO training loop parameterized by `net`, `net_ref`, `reward_fn`, `shape`; rollout, group advantage, PPO clipped surrogate over steps, optional KL (`beta > 0`) per GRPO.md section 2 / formulas in `project3_distributional_rl.md`; tests. | - | [done] (`453b9ca (T1-S1)`) — core Flow-GRPO module with PPO/KL, logp normalization, step subset, and CPU tests. |
| T2 | Toy GRPO control point: script(s) to run GRPO on 2D toy datasets (gmm8/checkerboard/moons) with MMD/ED/DRL rewards, `phi=id`, modes `beta=0`, `beta>0` static anchor, `beta>0` iterative anchor; verify convergence toward data by MMD²/W₂. | T1 | [done] (`4b41109 (T2-S1)`) — toy GRPO script supports mmd/energy/drl and beta0/static/iterative modes; smoke-tested on CPU. |
| T3 | CIFAR GRPO control point: script(s) for DRL reward on base 20k, `beta=0` then `beta>0`; save checkpoints compatible with `scripts/eval_fm.py`; smoke validation on available hardware. | T1 | [done] (`682a487 (T3-S1)`) — CIFAR GRPO training script with DRL/MMD/Energy, beta modes, EMA checkpoints compatible with eval_fm. |

Notes:
- GRPO.md is the primary spec; `project3_distributional_rl.md` sections 2-3 provide formulas.
- Toy runs on CPU; CIFAR requires GPU for practical training. Implementation must be runnable on both (device-agnostic where possible).
- Open design choices from GRPO.md (logp sum vs mean, lr, epsilon, PPO epochs, step subset, LoRA/full) should be exposed as config/CLI args with sensible defaults.
