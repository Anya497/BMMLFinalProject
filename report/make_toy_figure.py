"""Toy scatter figure of the report: data / base (1000 FM steps) / Energy-GRPO / DRL-GRPO (β=0) for 3 datasets.
Re-runs the matrix configs (seed 0, 500 iters, batch 256) with checkpoints, then samples 2000 points each."""
import subprocess, sys, torch, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scripts")
from drlft.toy import ToyVelocityNet, sample_ode, DATASETS, w2, mmd2
from train_toy_grpo import load_toy_base
OUT = Path("runs/toy_fig"); OUT.mkdir(parents=True, exist_ok=True)
DS = ["gmm8", "checkerboard", "moons"]; RW = ["energy", "drl"]
for ds in DS:
    for rw in RW:
        ck = OUT / f"{ds}_{rw}" / "last.pt"
        if ck.exists(): continue
        subprocess.run([sys.executable, "scripts/train_toy_grpo.py", "--dataset", ds, "--reward", rw, "--mode", "beta0",
                        "--base_step", "1000", "--iters", "500", "--batch", "256", "--n_steps", "10", "--sigma_a", "0.3",
                        "--ppo_epochs", "4", "--lr", "1e-5", "--beta", "0.01", "--anchor_refresh", "100", "--eval_every", "100",
                        "--n_eval", "1000", "--n_ref", "4096", "--seed", "0", "--out", str(OUT / f"{ds}_{rw}.json"),
                        "--ckpt_dir", str(OUT / f"{ds}_{rw}")], check=True, stdout=subprocess.DEVNULL)
        print(ds, rw, "trained", flush=True)
plt.rcParams["font.family"] = "Liberation Sans"
fig, axes = plt.subplots(3, 4, figsize=(4.3, 3.3))
cols = ["data", "base (1000 FM steps)", "Energy-GRPO, β = 0", "DRL-GRPO, β = 0"]
for i, ds in enumerate(DS):
    g = torch.Generator().manual_seed(1)
    data = DATASETS[ds](2000, generator=g)
    base, kw = load_toy_base(ds, 1000)
    pts = [data, sample_ode(base, 2000, generator=torch.Generator().manual_seed(2))]
    for rw in RW:
        st = torch.load(OUT / f"{ds}_{rw}" / "last.pt", weights_only=False)
        net = ToyVelocityNet(**st["net_kwargs"]); net.load_state_dict(st["model"]); net.eval()
        pts.append(sample_ode(net, 2000, generator=torch.Generator().manual_seed(2)))
    lim = 1.15 * data.abs().max().item()
    for j, p in enumerate(pts):
        ax = axes[i, j]
        ax.scatter(p[:, 0], p[:, 1], s=0.5, linewidths=0, rasterized=True, color="#257de0" if j < 2 else "#f47230")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        ax.set_title(cols[j].replace(" (1000 FM steps)", "") if i == 0 else "", fontsize=7.5)
        inside = ((p.abs() <= lim).all(1)).float().mean().item()
        if inside < 0.5:
            ax.text(0.5, 0.5, f"{100 * inside:.0f}% of samples\ninside the plot area", ha="center", va="center",
                    transform=ax.transAxes, fontsize=6.5, color="#666666")
    axes[i, 0].set_ylabel({"gmm8": "GMM-8"}.get(ds, ds), fontsize=7.5)
plt.tight_layout()
plt.savefig("report/figures/toy_scatter.pdf", dpi=300, bbox_inches="tight", pad_inches=0.03)
print("saved")
