"""Build the report figures from the raw numbers in results/ (no GPU, no checkpoints).

Run from the repository root: python report/make_figures.py
The toy scatter and the sample grids need checkpoints: see make_toy_figure.py and make_samples.py.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = Path("results"), Path("report/figures")
BASE, RL, ALT = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8.5, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 8.5,
})
FM_STEP_S = 0.175  # seconds per base FM step on the RTX 4070


def rows(name):
    return [json.loads(line) for line in open(R / name) if line.strip()]


def save(fig, name):
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fid_vs_compute():
    r50 = rows("final_50k.jsonl") + rows("base_200k_50k.jsonl") + rows("base_100k_50k.jsonl")
    base = sorted((r["step"] / 1e3, r["fid"]) for r in r50 if "fm_cifar" in r["ckpt"] and r["sampler"] == "dopri5")
    log = rows("train_logs/energy_s20_lr2e-6.jsonl")[-1]
    x_rl = 200 + log["seconds"] / FM_STEP_S / 1e3
    rl = [("Energy", "energy_s20", "o"), ("MMD, wide RBF", "mmd_s20_lr2e-6/", "s"), ("MMD, RBF 0.25h", "k0.25", "^")]
    fig, ax = plt.subplots(figsize=(4.9, 2.9))
    ax.plot(*zip(*base), color=BASE, lw=1.8, marker="o", ms=5.5, mec="white", mew=1, label="flow matching, continued", zorder=3)
    for x, y in base:
        dx, dy, ha = (6, 4, "left") if x < 300 else (0, 7, "center")
        ax.annotate(f"{y:.2f}", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8)
    y0 = dict(base)[200.0]
    for i, (lab, key, mk) in enumerate(rl):
        y = next(r["fid"] for r in r50 if key in r["ckpt"])
        ax.plot([200, x_rl], [y0, y], color=RL, lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax.plot(x_rl, y, color=RL, marker=mk, ms=6, mec="white", mew=0.8, ls="none", zorder=4, label=f"GRPO, {lab}: {y:.2f}")
    ax.annotate("3.73–3.77", (x_rl, 3.75), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlabel("training compute, thousand FM-step equivalents (wall clock)")
    ax.set_ylabel("FID-50k (dopri5)")
    ax.set_xlim(90, 365); ax.set_ylim(3.4, 6)
    ax.legend(loc="upper right", fontsize=8, handlelength=1.8)
    save(fig, "fid_vs_compute")
    print("RL compute position:", round(x_rl, 1), "k")


def sampler_transfer():
    ev = rows("grpo_200k_eval_10k.jsonl") + rows("base_rlcmp_10k.jsonl")
    get = lambda run, s: next(r["fid"] for r in ev if r.get("run") == run and r["sampler"] == s and r["seed"] == 0)
    b_sde = next(r["fid"] for r in ev if r.get("run") is None and r["step"] == 200000 and r["sampler"] == "sde")
    left = [("base\n200k", b_sde, BASE), ("GRPO, N=10\nlr 1e-6", get("energy", "sde"), RL),
            ("GRPO, N=10\nlr 5e-6", get("energy_lr5e-6", "sde"), RL)]
    right = [("base\n200k", 6.21, BASE), ("GRPO, N=10\nlr 1e-6", get("energy", "dopri5"), RL),
             ("GRPO, N=10\nlr 5e-6", get("energy_lr5e-6", "dopri5"), RL),
             ("GRPO, N=20\nlr 2e-6", get("energy_s20_lr2e-6", "dopri5"), RL)]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), gridspec_kw=dict(width_ratios=[3, 4], wspace=0.22))
    for ax, data, t, ym in zip(axes, (left, right), ("(a) sampled with the 10-step SDE", "(b) sampled with dopri5"), (12.5, 8)):
        ax.bar(range(len(data)), [d[1] for d in data], width=0.55, color=[d[2] for d in data])
        for i, d in enumerate(data):
            ax.text(i, d[1] + ym * 0.015, f"{d[1]:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(range(len(data)), [d[0] for d in data], fontsize=7.5)
        ax.set_ylim(0, ym); ax.set_title(t); ax.grid(axis="x", visible=False); ax.tick_params(length=0)
    axes[0].set_ylabel("FID-10k")
    save(fig, "sampler_transfer")


def training():
    d = json.load(open(R / "dropout_ratio.json"))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), gridspec_kw=dict(wspace=0.28))
    ax = axes[0]
    k = [r["k"] for r in d["train"]]
    ax.plot(k, [r["abs_log_ratio"] for r in d["train"]], color=RL, lw=1.8, marker="o", ms=5, mec="white", mew=0.8, label="dropout on (bug)")
    ax.plot(k, [r["abs_log_ratio"] for r in d["eval"]], color=BASE, lw=1.8, marker="o", ms=5, mec="white", mew=0.8, label="dropout off (fixed)")
    ax.axhline(0.182, color=MUTED, lw=0.8, ls=(0, (4, 2)), label=r"clipping threshold, $\log(1+\varepsilon)$")
    ax.set_xlabel("SDE step k"); ax.set_ylabel(r"mean $|\log\rho|$, nats")
    ax.legend(fontsize=7.5, loc="upper left"); ax.set_title("(a) likelihood-ratio noise")
    ax = axes[1]
    for name, lab, c in (("energy", "10 steps, lr 1e-6", ALT), ("energy_lr5e-6", "10 steps, lr 5e-6", "#6a4ce2"), ("energy_s20_lr2e-6", "20 steps, lr 2e-6", RL)):
        r = rows(f"train_logs/{name}.jsonl")
        y = [q["reward_mean"] for q in r]
        sm = [sum(y[max(0, i - 4):i + 1]) / len(y[max(0, i - 4):i + 1]) for i in range(len(y))]
        ax.plot([q["iter"] for q in r], sm, color=c, lw=1.6, label=lab)
    ax.set_xlabel("GRPO iteration"); ax.set_ylabel("mean Energy reward"); ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("(b) reward during training")
    save(fig, "training")


def samples():
    """Same initial noise in every column; cut from the 5x8 grids written by make_samples.py."""
    from PIL import Image

    src = [("base, 200k steps", "base200k"), ("base, 250k steps", "base250k"), ("GRPO, Energy", "energy_s20"), ("GRPO, MMD (wide RBF)", "mmd_s20")]
    n, step = 12, 136
    fig, axes = plt.subplots(len(src), 1, figsize=(6.3, 2.35), gridspec_kw=dict(hspace=0.06))
    for ax, (lab, key) in zip(axes, src):
        g = Image.open(F / "samples" / f"samples_{key}.png").convert("RGB")
        strip = Image.new("RGB", (n * step - 8, 128), "white")
        for i in range(n):
            r, c = divmod(i, 8)
            strip.paste(g.crop((8 + c * step, 8 + r * step, 136 + c * step, 136 + r * step)), (i * step, 0))
        ax.imshow(strip, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=8, labelpad=6)
    save(fig, "samples")


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    fid_vs_compute(); sampler_transfer(); training(); samples()
