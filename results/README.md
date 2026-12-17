# Raw results

One JSON object per evaluation in `*.jsonl`: checkpoint, number of images `n`, sampler, seed, FID, FD_DINO, precision, recall.

| File | Contents |
|---|---|
| `final_50k.jsonl`, `base_200k_50k.jsonl`, `base_100k_50k.jsonl` | final protocol: 50k images, `dopri5` |
| `grpo_200k_eval_10k.jsonl`, `mmd_kernels_10k.jsonl` | GRPO runs on the 200k base after the dropout fix, 10k images |
| `base_rlcmp_10k.jsonl` | bases at 200k, 220k, 250k steps, 10k images |
| `fid_curve.jsonl`, `base_curve_10k.jsonl` | base checkpoints over training (Euler-100; `n` differs, see the rows) |
| `sampler_cmp.jsonl` | ODE and SDE samplers with different noise levels, 5k images |
| `grid_20k_base.csv` | reward × β grid on the 20k base, 10k images, before the dropout fix |
| `grid_200k_base_before_dropout_fix.csv` | the same grid on the 200k base |
| `drl_online_beta_200k.csv` | online discriminator at three values of β on the 200k base, 10k images, after the dropout fix, discriminator lr 1e-5 (1e-4 in the grid above) |
| `toy_matrix.md` | 27 runs on 2D data |
| `kernel_correlation.json`, `dropout_ratio.json` | output of the scripts with the same names |
| `train_logs/` | reward, clipping fraction, log-ratio and timing per iteration of the GRPO runs on the 200k base |

The three CSV files were transcribed from the run reports, the other files are written by the scripts. FID depends on `n`:
compare only rows with the same number of images and the same sampler.
