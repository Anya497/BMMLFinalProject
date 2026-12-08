"""Build a reproducible report bundle from the CIFAR-10 Flow-GRPO 200k rerun.

The script reads only the experiment logs under a runs root (``train.jsonl``,
``eval.jsonl`` and an optional ``night_summary.json`` per run) and writes a
self-contained presentation bundle: Markdown, CSV/LaTeX tables and PNG figures.
Raw logs are never modified.

The finished rerun only contains ``beta0`` and ``beta_static`` for the three
rewards; ``beta_iterative`` is unfinished or absent and is reported as such
instead of being silently skipped.

Example:
    uv run python scripts/make_cifar_rerun_report.py
    uv run python scripts/make_cifar_rerun_report.py \
        --runs-root runs/cifar_grpo_200k_rerun --out-dir runs/presentation_200k
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REWARDS = ("mmd", "energy", "drl")
MODES = ("beta0", "beta_static", "beta_iterative")
SAMPLERS = ("sde", "dopri5")

REWARD_LABELS = {"mmd": "MMD", "energy": "Energy", "drl": "DRL"}
MODE_LABELS = {"beta0": "β=0", "beta_static": "β static", "beta_iterative": "β iterative"}
REWARD_COLORS = {"mmd": "#1f77b4", "energy": "#2ca02c", "drl": "#d62728"}
MODE_COLORS = {"beta0": "#d62728", "beta_static": "#1f77b4", "beta_iterative": "#2ca02c"}
MODE_MARKERS = {"beta0": "o", "beta_static": "s", "beta_iterative": "^"}
SAMPLER_LABELS = {"sde": "SDE-10 a=0.3", "dopri5": "Dormand-Prince (dopri5)"}
SAMPLER_MARKERS = {"sde": "o", "dopri5": "s"}

METRICS = (
    ("fid", "FID", "lower"),
    ("fd_dino", "FD-DINO", "lower"),
    ("precision", "Precision", "higher"),
    ("recall", "Recall", "higher"),
)

FIG_EVAL_DOPRI5 = "eval_dopri5_bars.png"
FIG_EVAL_SDE = "eval_sde_bars.png"
FIG_SDE_VS_DOPRI5 = "sde_vs_dopri5.png"
FIG_FID_HEATMAP = "fid_heatmap.png"
FIG_TRAINING_REWARDS = "training_rewards.png"
FIG_TRAINING_KL = "training_kl.png"
FIG_DRL_DISCRIMINATOR = "drl_discriminator.png"
FIG_PRECISION_RECALL = "precision_recall.png"
FIG_TRAINING_TIME = "training_time.png"
FIG_BASE_CONTEXT = "base_fm_context.png"


# --------------------------------------------------------------------------- loading


@dataclass
class Run:
    """One ``<reward>/<mode>`` run loaded from logs."""

    reward: str
    mode: str
    train: list[dict[str, Any]] = field(default_factory=list)
    evals: dict[str, dict[str, Any]] = field(default_factory=dict)
    night: dict[str, Any] | None = None
    has_train_log: bool = False

    @property
    def complete(self) -> bool:
        """True when training and both sampler evaluations are present."""
        return bool(self.train) and all(sampler in self.evals for sampler in SAMPLERS)

    @property
    def status(self) -> str:
        if self.complete:
            return "complete"
        if self.train or self.evals or self.has_train_log:
            return "partial"
        return "empty"

    def _night_entries(self) -> list[dict[str, Any]]:
        if not self.night:
            return []
        entries = self.night.get("runs", [])
        return entries if isinstance(entries, list) else []

    def train_seconds(self) -> float | None:
        if self.train:
            return float(self.train[-1].get("seconds", 0.0)) or None
        for entry in self._night_entries():
            if entry.get("mode") == self.mode and "train_seconds" in entry:
                return float(entry["train_seconds"]) or None
        return None

    def eval_seconds(self, sampler: str) -> float | None:
        row = self.evals.get(sampler)
        if row is not None:
            return float(row.get("t_total", 0.0)) or None
        for entry in self._night_entries():
            if entry.get("mode") == self.mode and entry.get("sampler") == sampler:
                return float(entry.get("eval_seconds", 0.0)) or None
        return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL artifact; return an empty list when the file is absent."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(runs_root: Path) -> tuple[dict[tuple[str, str], Run], dict[str, dict[str, str]]]:
    """Load every available run and a per-reward coverage map (mode -> status)."""
    runs: dict[tuple[str, str], Run] = {}
    coverage: dict[str, dict[str, str]] = {}
    for reward in REWARDS:
        reward_dir = runs_root / reward
        if not reward_dir.is_dir():
            continue
        coverage[reward] = {}
        for mode in MODES:
            mode_dir = reward_dir / mode
            if not mode_dir.is_dir():
                coverage[reward][mode] = "absent"
                continue
            run = Run(
                reward=reward,
                mode=mode,
                train=load_jsonl(mode_dir / "train.jsonl"),
                night=load_json(mode_dir / "night_summary.json") or load_json(
                    reward_dir / "night_summary.json"
                ),
                has_train_log=(mode_dir / "train.log").exists(),
            )
            for row in load_jsonl(mode_dir / "eval.jsonl"):
                sampler = str(row.get("sampler"))
                run.evals[sampler] = row
            coverage[reward][mode] = run.status
            if run.train or run.evals:
                runs[(reward, mode)] = run
    return runs, coverage


def present_rewards(runs: dict[tuple[str, str], Run]) -> list[str]:
    return [reward for reward in REWARDS if any(key[0] == reward for key in runs)]


def present_modes(runs: dict[tuple[str, str], Run]) -> list[str]:
    return [mode for mode in MODES if any(key[1] == mode for key in runs)]


def completed_runs(runs: dict[tuple[str, str], Run]) -> list[Run]:
    order = {reward: i for i, reward in enumerate(REWARDS)}
    modes = {mode: i for i, mode in enumerate(MODES)}
    return sorted(
        (run for run in runs.values() if run.complete),
        key=lambda run: (order.get(run.reward, 99), modes.get(run.mode, 99)),
    )


# --------------------------------------------------------------------------- formatting


def fmt_fid(value: float) -> str:
    return f"{value:.2f}"


def fmt_rate(value: float) -> str:
    return f"{value:.3f}"


def fmt_hours(value: float | None) -> str:
    return "—" if value is None else f"{value / 3600.0:.2f}"


def metric(run: Run, sampler: str, key: str) -> float | None:
    row = run.evals.get(sampler)
    if row is None or key not in row:
        return None
    return float(row[key])


# --------------------------------------------------------------------------- tables


SUMMARY_LONG_COLUMNS = (
    "reward", "mode", "sampler", "n", "step", "seed",
    "fid", "fd_dino", "precision", "recall", "t_gen_s", "t_total_s",
)
SUMMARY_WIDE_COLUMNS = (
    "reward", "mode",
    "sde_fid", "sde_fd_dino", "sde_precision", "sde_recall", "sde_t_total_s",
    "dopri5_fid", "dopri5_fd_dino", "dopri5_precision", "dopri5_recall", "dopri5_t_total_s",
)
DELTA_COLUMNS = ("reward", "sampler", "metric", "beta0", "beta_static", "delta", "delta_pct")
TIMING_COLUMNS = ("reward", "mode", "train_s", "sde_eval_s", "dopri5_eval_s", "total_s")


def build_summary_long(runs: list[Run]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        for sampler in SAMPLERS:
            row = run.evals.get(sampler)
            if row is None:
                continue
            rows.append(
                {
                    "reward": run.reward,
                    "mode": run.mode,
                    "sampler": sampler,
                    "n": row.get("n"),
                    "step": row.get("step"),
                    "seed": row.get("seed"),
                    "fid": row.get("fid"),
                    "fd_dino": row.get("fd_dino"),
                    "precision": row.get("precision"),
                    "recall": row.get("recall"),
                    "t_gen_s": row.get("t_gen"),
                    "t_total_s": row.get("t_total"),
                }
            )
    return rows


def build_summary_wide(runs: list[Run]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        row: dict[str, Any] = {"reward": run.reward, "mode": run.mode}
        for sampler in SAMPLERS:
            for key in ("fid", "fd_dino", "precision", "recall", "t_total"):
                value = metric(run, sampler, key)
                row[f"{sampler}_{key}_s" if key == "t_total" else f"{sampler}_{key}"] = value
        rows.append(row)
    return rows


def build_deltas(runs: list[Run]) -> list[dict[str, Any]]:
    by_key = {(run.reward, run.mode): run for run in runs}
    rows: list[dict[str, Any]] = []
    for reward in present_rewards({(run.reward, run.mode): run for run in runs}):
        beta0 = by_key.get((reward, "beta0"))
        static = by_key.get((reward, "beta_static"))
        if beta0 is None or static is None:
            continue
        for sampler in SAMPLERS:
            for key, _label, _direction in METRICS:
                start = metric(beta0, sampler, key)
                end = metric(static, sampler, key)
                if start is None or end is None:
                    continue
                delta = end - start
                rows.append(
                    {
                        "reward": reward,
                        "sampler": sampler,
                        "metric": key,
                        "beta0": start,
                        "beta_static": end,
                        "delta": delta,
                        "delta_pct": (delta / start * 100.0) if start else None,
                    }
                )
    return rows


def build_timing(runs: list[Run]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        train_s = run.train_seconds()
        sde_s = run.eval_seconds("sde")
        dopri_s = run.eval_seconds("dopri5")
        total = sum(value for value in (train_s, sde_s, dopri_s) if value is not None)
        rows.append(
            {
                "reward": run.reward,
                "mode": run.mode,
                "train_s": train_s,
                "sde_eval_s": sde_s,
                "dopri5_eval_s": dopri_s,
                "total_s": total or None,
            }
        )
    return rows


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_latex(path: Path, runs: list[Run]) -> None:
    """Write a booktabs table for the final report."""
    lines = [
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Reward & Mode & Sampler & FID $\downarrow$ & FD-DINO $\downarrow$ & Precision $\uparrow$ & Recall $\uparrow$ \\",
        r"\midrule",
    ]
    for run in runs:
        for sampler in SAMPLERS:
            fid = metric(run, sampler, "fid")
            fd = metric(run, sampler, "fd_dino")
            precision = metric(run, sampler, "precision")
            recall = metric(run, sampler, "recall")
            if fid is None:
                continue
            mode = r"$\beta{=}0$" if run.mode == "beta0" else r"$\beta$ static"
            sampler_label = "SDE" if sampler == "sde" else "dopri5"
            lines.append(
                f"{REWARD_LABELS[run.reward]} & {mode} & {sampler_label} & "
                f"{fmt_fid(fid)} & {fmt_fid(fd)} & {fmt_rate(precision)} & {fmt_rate(recall)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- figures


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 120,
            "savefig.dpi": 160,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_eval_bars(runs: list[Run], sampler: str, figures_dir: Path, filename: str) -> None:
    """Grouped bars: one panel per metric, β=0 vs β static per reward."""
    rewards = sorted(
        {run.reward for run in runs if sampler in run.evals},
        key=lambda reward: REWARDS.index(reward),
    )
    if not rewards:
        return
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (key, title, _direction) in zip(axes, METRICS):
        x = list(range(len(rewards)))
        width = 0.36
        offsets = (-width / 2, width / 2)
        for offset, mode in zip(offsets, ("beta0", "beta_static")):
            values = []
            for reward in rewards:
                run = next(
                    (candidate for candidate in runs
                     if candidate.reward == reward and candidate.mode == mode and sampler in candidate.evals),
                    None,
                )
                value = metric(run, sampler, key) if run else None
                values.append(float("nan") if value is None else value)
            bars = ax.bar([v + offset for v in x], values, width, color=MODE_COLORS[mode], label=MODE_LABELS[mode])
            for bar, value in zip(bars, values):
                if not math.isnan(value):
                    ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}" if key in ("fid", "fd_dino") else f"{value:.3f}",
                            ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [REWARD_LABELS[reward] for reward in rewards])
        ax.set_title(title)
        ax.margins(y=0.14)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"CIFAR-10 200k rerun — final quality, {SAMPLER_LABELS[sampler]} (n=10000, seed=0)")
    fig.subplots_adjust(top=0.84, wspace=0.28)
    save_figure(fig, figures_dir / filename)


def plot_sde_vs_dopri5(runs: list[Run], figures_dir: Path) -> None:
    """Paired scatter: every run under both samplers, with the y=x diagonal."""
    pairs = [run for run in runs if run.complete]
    if not pairs:
        return
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (key, title, _direction) in zip(axes, METRICS):
        xs, ys = [], []
        for run in pairs:
            x = metric(run, "sde", key)
            y = metric(run, "dopri5", key)
            if x is None or y is None:
                continue
            xs.append(x)
            ys.append(y)
            ax.scatter(x, y, color=REWARD_COLORS[run.reward], marker=MODE_MARKERS[run.mode], s=55, zorder=3)
        if not xs:
            ax.set_visible(False)
            continue
        low = min(min(xs), min(ys))
        high = max(max(xs), max(ys))
        pad = (high - low) * 0.08 or 0.5
        ax.plot([low - pad, high + pad], [low - pad, high + pad], color="black", linestyle="--", linewidth=1.0, zorder=1)
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlabel(f"{title} — SDE")
        ax.set_ylabel(f"{title} — dopri5")
        ax.set_title(title)
    reward_handles = [Line2D([], [], marker="o", color=REWARD_COLORS[r], linestyle="None", label=REWARD_LABELS[r])
                      for r in present_rewards({(run.reward, run.mode): run for run in pairs})]
    mode_handles = [Line2D([], [], marker=MODE_MARKERS[m], color="black", linestyle="None", label=MODE_LABELS[m])
                    for m in present_modes({(run.reward, run.mode): run for run in pairs})]
    fig.legend(handles=reward_handles + mode_handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=len(reward_handles) + len(mode_handles), frameon=False)
    fig.suptitle("SDE policy sampler vs Dormand-Prince (dopri5 better below the diagonal for FID/FD-DINO, above for P/R)")
    fig.subplots_adjust(top=0.80, wspace=0.30)
    save_figure(fig, figures_dir / FIG_SDE_VS_DOPRI5)


def plot_fid_heatmap(runs: list[Run], figures_dir: Path) -> None:
    rewards = sorted({run.reward for run in runs}, key=lambda reward: REWARDS.index(reward))
    modes = [mode for mode in ("beta0", "beta_static") if any(run.mode == mode for run in runs)]
    if not rewards or not modes:
        return
    lookup = {(run.reward, run.mode): run for run in runs}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, sampler in zip(axes, SAMPLERS):
        matrix = [
            [math.nan if (value := metric(lookup.get((reward, mode)), sampler, "fid")) is None else value
             for mode in modes]
            for reward in rewards
        ]
        flat = [value for row in matrix for value in row if not math.isnan(value)]
        if not flat:
            ax.set_visible(False)
            continue
        image = ax.imshow(matrix, cmap="viridis_r", aspect="auto")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if not math.isnan(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white", fontsize=10)
        ax.set_xticks(range(len(modes)), [MODE_LABELS[mode] for mode in modes])
        ax.set_yticks(range(len(rewards)), [REWARD_LABELS[reward] for reward in rewards])
        ax.set_title(SAMPLER_LABELS[sampler])
        ax.grid(False)
        fig.colorbar(image, ax=ax, label="FID ↓")
    fig.suptitle("FID heatmap: reward × β mode (lower is better)")
    fig.subplots_adjust(top=0.82, wspace=0.28)
    save_figure(fig, figures_dir / FIG_FID_HEATMAP)


def plot_training_rewards(runs: list[Run], figures_dir: Path) -> None:
    rewards = [reward for reward in REWARDS if any(run.reward == reward and run.train for run in runs)]
    if not rewards:
        return
    modes = [mode for mode in MODES if any(run.train and run.mode == mode for run in runs)]
    fig, axes = plt.subplots(1, len(rewards), figsize=(5.2 * len(rewards), 4.2), squeeze=False)
    for ax, reward in zip(axes[0], rewards):
        for mode in modes:
            run = next((candidate for candidate in runs if candidate.reward == reward and candidate.mode == mode), None)
            if run is None or not run.train:
                continue
            xs = [int(row["iter"]) for row in run.train]
            ys = [float(row["reward_mean"]) for row in run.train]
            ax.plot(xs, ys, color=MODE_COLORS[mode], linestyle="-" if mode == "beta0" else "--",
                    linewidth=1.5, label=MODE_LABELS[mode])
        ax.set_title(REWARD_LABELS[reward])
        ax.set_xlabel("GRPO iteration")
    axes[0][0].set_ylabel("reward mean")
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle("Training reward traces (per-reward scales; compare shapes, not absolute levels)")
    fig.subplots_adjust(top=0.84, wspace=0.22)
    save_figure(fig, figures_dir / FIG_TRAINING_REWARDS)


def plot_training_kl(runs: list[Run], figures_dir: Path) -> None:
    rewards = [
        reward for reward in REWARDS
        if any(run.reward == reward and run.mode == "beta_static" and run.train for run in runs)
    ]
    if not rewards:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for reward in rewards:
        run = next((candidate for candidate in runs
                    if candidate.reward == reward and candidate.mode == "beta_static"), None)
        if run is None or not run.train:
            continue
        xs = [int(row["iter"]) for row in run.train]
        ys = [float(row.get("kl", 0.0)) for row in run.train]
        ax.plot(xs, ys, color=REWARD_COLORS[reward], linewidth=1.6, label=REWARD_LABELS[reward])
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("KL to anchor")
    ax.set_title("KL regularizer under β static (β = 0.01); β=0 has no anchor term")
    ax.legend(frameon=False)
    fig.subplots_adjust(top=0.86)
    save_figure(fig, figures_dir / FIG_TRAINING_KL)


def plot_drl_discriminator(runs: list[Run], figures_dir: Path) -> None:
    drl_runs = [run for run in runs if run.reward == "drl" and run.train and "disc_loss" in run.train[0]]
    if not drl_runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (key, title) in zip(axes, (("disc_loss", "Discriminator BCE loss"), ("disc_acc", "Discriminator accuracy"))):
        for run in drl_runs:
            xs = [int(row["iter"]) for row in run.train]
            ys = [float(row[key]) for row in run.train]
            ax.plot(xs, ys, color=MODE_COLORS[run.mode], linewidth=1.4, label=MODE_LABELS[run.mode])
        ax.set_title(title)
        ax.set_xlabel("GRPO iteration")
    axes[0].set_ylabel("value")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Online DRL: discriminator updates between policy rollouts")
    fig.subplots_adjust(top=0.84, wspace=0.24)
    save_figure(fig, figures_dir / FIG_DRL_DISCRIMINATOR)


def plot_precision_recall(runs: list[Run], figures_dir: Path) -> None:
    completed = [run for run in runs if run.complete]
    if not completed:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for run in completed:
        for sampler in SAMPLERS:
            precision = metric(run, sampler, "precision")
            recall = metric(run, sampler, "recall")
            if precision is None or recall is None:
                continue
            ax.scatter(precision, recall, color=REWARD_COLORS[run.reward],
                       marker=SAMPLER_MARKERS[sampler], s=70, zorder=3)
    reward_handles = [Line2D([], [], marker="o", color=REWARD_COLORS[r], linestyle="None", label=REWARD_LABELS[r])
                      for r in present_rewards({(run.reward, run.mode): run for run in completed})]
    sampler_handles = [Line2D([], [], marker=SAMPLER_MARKERS[s], color="black", linestyle="None", label=s)
                       for s in SAMPLERS]
    ax.legend(handles=reward_handles + sampler_handles, frameon=False, fontsize=9, loc="lower right")
    ax.set_xlabel("Precision ↑")
    ax.set_ylabel("Recall ↑")
    ax.set_title("Precision / recall trade-off (color = reward, marker = sampler)")
    fig.subplots_adjust(top=0.88)
    save_figure(fig, figures_dir / FIG_PRECISION_RECALL)


def plot_training_time(timing: list[dict[str, Any]], figures_dir: Path) -> None:
    if not timing:
        return
    labels = [f"{REWARD_LABELS[row['reward']]}\n{MODE_LABELS[row['mode']]}" for row in timing]
    x = list(range(len(timing)))
    train = [(row["train_s"] or 0.0) / 3600.0 for row in timing]
    sde = [(row["sde_eval_s"] or 0.0) / 3600.0 for row in timing]
    dopri = [(row["dopri5_eval_s"] or 0.0) / 3600.0 for row in timing]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x, train, color="#4c72b0", label="GRPO training")
    ax.bar(x, sde, bottom=train, color="#55a868", label="SDE-10 eval")
    ax.bar(x, dopri, bottom=[a + b for a, b in zip(train, sde)], color="#c44e52", label="dopri5 eval")
    for xi, row in zip(x, timing):
        total = (row["total_s"] or 0.0) / 3600.0
        ax.text(xi, total, f"{total:.2f} h", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("wall clock, hours")
    ax.set_title("Wall-clock cost per run: training dominates; dopri5 eval is the expensive sampler")
    ax.legend(frameon=False, fontsize=9)
    ax.margins(y=0.12)
    fig.subplots_adjust(bottom=0.20, top=0.88)
    save_figure(fig, figures_dir / FIG_TRAINING_TIME)


def plot_base_context(curve: list[dict[str, Any]], figures_dir: Path) -> bool:
    if not curve:
        return False
    curve = sorted(curve, key=lambda row: row["step"])
    steps = [int(row["step"]) for row in curve]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (key, title) in zip(axes, (("fid", "FID ↓"), ("fd_dino", "FD-DINO ↓"))):
        ax.plot(steps, [float(row[key]) for row in curve], "o-", color="#1f77b4", linewidth=1.6)
        ax.axvline(200000, color="#d62728", linestyle="--", linewidth=1.4, label="200k base used for the rerun")
        ax.set_xlabel("base FM training steps")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Context only: base flow-matching quality vs pretraining steps (legacy Euler-100, n=5000)")
    fig.subplots_adjust(top=0.83, wspace=0.24)
    save_figure(fig, figures_dir / FIG_BASE_CONTEXT)
    return True


# --------------------------------------------------------------------------- report


def _coverage_rows(coverage: dict[str, dict[str, str]]) -> list[str]:
    rows = ["| reward | β=0 | β static | β iterative |", "|---|---|---|---|"]
    for reward in REWARDS:
        if reward not in coverage:
            rows.append(f"| {REWARD_LABELS[reward]} | no run | no run | no run |")
            continue
        cells = []
        for mode in MODES:
            status = coverage[reward].get(mode, "absent")
            if status == "complete":
                cells.append("✅ completed")
            elif status == "partial":
                cells.append("⚠️ partial logs")
            elif status == "empty":
                cells.append("⚠️ empty dir")
            else:
                cells.append("— not run")
        rows.append(f"| {REWARD_LABELS[reward]} | " + " | ".join(cells) + " |")
    return rows


def _quality_table(runs: list[Run], sampler: str) -> list[str]:
    subset = [run for run in runs if sampler in run.evals]
    if not subset:
        return ["No completed runs for this sampler."]
    rows = [
        "| reward | mode | n | FID ↓ | FD-DINO ↓ | Precision ↑ | Recall ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for run in subset:
        row = run.evals[sampler]
        rows.append(
            f"| {REWARD_LABELS[run.reward]} | {MODE_LABELS[run.mode]} | {row.get('n', '—')} | "
            f"{fmt_fid(metric(run, sampler, 'fid'))} | {fmt_fid(metric(run, sampler, 'fd_dino'))} | "
            f"{fmt_rate(metric(run, sampler, 'precision'))} | {fmt_rate(metric(run, sampler, 'recall'))} |"
        )
    return rows


def _delta_table(deltas: list[dict[str, Any]], sampler: str) -> list[str]:
    rows = [
        "| reward | metric | β=0 | β static | Δ | Δ, % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    selected = [row for row in deltas if row["sampler"] == sampler]
    if not selected:
        return ["No Δ data for this sampler."]
    for row in selected:
        pct = "—" if row["delta_pct"] is None else f"{row['delta_pct']:+.1f}%"
        rows.append(
            f"| {REWARD_LABELS[row['reward']]} | {row['metric']} | {row['beta0']:.4g} | "
            f"{row['beta_static']:.4g} | {row['delta']:+.4g} | {pct} |"
        )
    return rows


def _timing_table(timing: list[dict[str, Any]]) -> list[str]:
    rows = [
        "| reward | mode | train, h | SDE eval, h | dopri5 eval, h | total, h |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in timing:
        rows.append(
            f"| {REWARD_LABELS[row['reward']]} | {MODE_LABELS[row['mode']]} | "
            f"{fmt_hours(row['train_s'])} | {fmt_hours(row['sde_eval_s'])} | "
            f"{fmt_hours(row['dopri5_eval_s'])} | {fmt_hours(row['total_s'])} |"
        )
    return rows


def _best(runs: list[Run], sampler: str, key: str, lower: bool) -> Run | None:
    candidates = [run for run in runs if metric(run, sampler, key) is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda run: metric(run, sampler, key)) if lower else max(
        candidates, key=lambda run: metric(run, sampler, key)
    )


def _dopri5_dominates(runs: list[Run]) -> bool:
    """True when dopri5 beats SDE on every metric of every completed run."""
    for run in runs:
        if not run.complete:
            continue
        for key, _label, direction in METRICS:
            sde = metric(run, "sde", key)
            dopri = metric(run, "dopri5", key)
            if sde is None or dopri is None:
                return False
            if direction == "lower" and not dopri < sde:
                return False
            if direction == "higher" and not dopri > sde:
                return False
    return True


def _beta_static_helps_drl(runs: list[Run]) -> bool:
    """True when DRL β static improves FID over β=0 for both samplers."""
    by_key = {(run.reward, run.mode): run for run in runs}
    for sampler in SAMPLERS:
        beta0 = by_key.get(("drl", "beta0"))
        static = by_key.get(("drl", "beta_static"))
        if beta0 is None or static is None:
            return False
        start = metric(beta0, sampler, "fid")
        end = metric(static, sampler, "fid")
        if start is None or end is None or not end < start:
            return False
    return True


def build_report(
    runs: list[Run],
    coverage: dict[str, dict[str, str]],
    long_rows: list[dict[str, Any]],
    deltas: list[dict[str, Any]],
    timing: list[dict[str, Any]],
    figures: list[str],
    base_curve_present: bool,
) -> str:
    out: list[str] = []
    out.append("# CIFAR-10 Flow-GRPO 200k rerun: tables and figures")
    out.append("")
    out.append("Отчёт собран только из логов `runs/cifar_grpo_200k_rerun`; сырые логи не "
               "изменялись. Все оценки сделаны на `n=10000`, `seed=0`, "
               "SDE-10 с `a=0.3` и адаптивном Dormand-Prince (`dopri5`).")
    out.append("")
    out.append("## Коротко")
    out.append("")
    if runs:
        dopri_best = _best(runs, "dopri5", "fid", lower=True)
        sde_best = _best(runs, "sde", "fid", lower=True)
        if dopri_best is not None:
            out.append(
                f"- Лучший FID среди завершённых прогонов: **{fmt_fid(metric(dopri_best, 'dopri5', 'fid'))}** "
                f"({REWARD_LABELS[dopri_best.reward]}, {MODE_LABELS[dopri_best.mode]}, dopri5)."
            )
        if sde_best is not None:
            out.append(
                f"- Лучший FID на SDE-сэмплере: **{fmt_fid(metric(sde_best, 'sde', 'fid'))}** "
                f"({REWARD_LABELS[sde_best.reward]}, {MODE_LABELS[sde_best.mode]})."
            )
        if _dopri5_dominates(runs):
            out.append(
                "- **`dopri5` доминирует по всем метрикам**: FID и FD-DINO ниже, precision и recall "
                "выше, чем у SDE-10, на каждом завершённом прогоне."
            )
        else:
            out.append(
                "- **`dopri5` лучше по FID и FD-DINO** на завершённых прогонах; precision/recall "
                "смотрите в таблицах ниже."
            )
        if _beta_static_helps_drl(runs):
            out.append(
                "- **β static помогает DRL по FID** на обоих сэмплерах, но немного ухудшает "
                "FID/FD-DINO у MMD и Energy (подробности в таблицах Δ)."
            )
        else:
            out.append(
                "- **β static по-разному влияет на rewards:** сравнение — в таблицах Δ ниже."
            )
    out.append("- **β iterative не завершён:** для DRL есть только начало `train.log`, у MMD/Energy "
               "каталогов нет. В таблицы он не включён.")
    out.append("- **Честного eval базы 200k в том же протоколе нет.** Контекст на графике "
               "`base_fm_context.png` — это старый Euler-100, `n=5000`.")
    out.append("")
    out.append("## Покрытие прогонов")
    out.append("")
    out.extend(_coverage_rows(coverage))
    out.append("")
    out.append("## Протокол и оговорки")
    out.append("")
    out.append("- Обучение: GRPO, 1000 итераций, `batch=64`, `n_steps=10`, `sigma_a=0.3`, "
               "`lr=1e-6`, `ppo_epochs=4`; база — `checkpoints/fm_cifar/ema_0200000.pt`.")
    out.append("- KL-режимы: `beta0` — `beta=0`; `beta_static` — `beta=0.01` со статическим "
               "якорем. `beta_iterative` должен был обновлять якорь, но не был завершён.")
    out.append("- Валидация: `dopri5` (`atol=rtol=1e-5`, адаптивное число шагов, ≈122 NFE) и "
               "SDE-10 (`a=0.3`). GRPO во время обучения по-прежнему использует "
               "аналитический log-prob Euler–Maruyama SDE; `ode_last_step` — не ODE-солвер.")
    out.append("- FID/FD-DINO/P/R считаются относительно train-референсов CIFAR-10, "
               "поэтому сравнение с базой из `fid_curve.jsonl` приблизительное: другая `n` и "
               "другой сэмплер.")
    out.append("")
    out.append("## Качество: dopri5")
    out.append("")
    out.extend(_quality_table(runs, "dopri5"))
    out.append("")
    out.append("![dopri5 quality](figures/" + FIG_EVAL_DOPRI5 + ")")
    out.append("")
    out.append("## Качество: SDE-10")
    out.append("")
    out.extend(_quality_table(runs, "sde"))
    out.append("")
    out.append("![SDE quality](figures/" + FIG_EVAL_SDE + ")")
    out.append("")
    out.append("## Δ β static − β=0")
    out.append("")
    out.append("### dopri5")
    out.append("")
    out.extend(_delta_table(deltas, "dopri5"))
    out.append("")
    out.append("### SDE-10")
    out.append("")
    out.extend(_delta_table(deltas, "sde"))
    out.append("")
    out.append("## Время")
    out.append("")
    out.extend(_timing_table(timing))
    out.append("")
    out.append("Время взято из логов: `train.jsonl` (последняя итерация) и `eval.jsonl` "
               "(`t_total`). `dopri5`-eval занимает ~15–16 минут, SDE-10 — ~2 минуты; "
               "обучение с β static дольше из-за дополнительного forward якоря.")
    out.append("")
    if FIG_SDE_VS_DOPRI5 in figures:
        out.append("## SDE против dopri5")
        out.append("")
        out.append("![SDE vs dopri5](figures/" + FIG_SDE_VS_DOPRI5 + ")")
        out.append("")
    if FIG_FID_HEATMAP in figures:
        out.append("![FID heatmap](figures/" + FIG_FID_HEATMAP + ")")
        out.append("")
    if FIG_TRAINING_REWARDS in figures:
        out.append("## Динамика обучения")
        out.append("")
        out.append("![Training rewards](figures/" + FIG_TRAINING_REWARDS + ")")
        out.append("")
    if FIG_TRAINING_KL in figures:
        out.append("![KL traces](figures/" + FIG_TRAINING_KL + ")")
        out.append("")
    if FIG_DRL_DISCRIMINATOR in figures:
        out.append("## DRL-дискриминатор")
        out.append("")
        out.append("DRL использует online-дискриминатор: награда `r = log D = -softplus(-s)` "
                   "входит в GRPO через нормированный advantage, а дискриминатор отдельно "
                   "обновляется BCE-лоссом (`AdamW`, `disc_lr=1e-4`). Отдельного взвешенного "
                   "GAN-слагаемого в лоссе политики нет.")
        out.append("")
        out.append("![DRL discriminator](figures/" + FIG_DRL_DISCRIMINATOR + ")")
        out.append("")
    if FIG_PRECISION_RECALL in figures:
        out.append("## Precision / recall")
        out.append("")
        out.append("![Precision-recall](figures/" + FIG_PRECISION_RECALL + ")")
        out.append("")
    if FIG_TRAINING_TIME in figures:
        out.append("![Training time](figures/" + FIG_TRAINING_TIME + ")")
        out.append("")
    if base_curve_present and FIG_BASE_CONTEXT in figures:
        out.append("## Контекст: базовая FM-модель")
        out.append("")
        out.append("Кривая ниже — единственная доступная оценка базы, но это **старый протокол**: "
                   "Euler-100, `n=5000`, другой сэмплер. Она показывает лишь общий тренд "
                   "`ema_0200000.pt`, а не сравнение с GRPO в одинаковых условиях.")
        out.append("")
        out.append("![Base FM context](figures/" + FIG_BASE_CONTEXT + ")")
        out.append("")
    out.append("## Файлы")
    out.append("")
    out.append("- `tables/summary_long.csv` — по одной строке на прогон × сэмплер.")
    out.append("- `tables/summary_wide.csv` — SDE и dopri5 рядом.")
    out.append("- `tables/deltas.csv` — β static минус β=0, абсолютно и в процентах.")
    out.append("- `tables/timing.csv` — train/SDE-eval/dopri5-eval секунды.")
    out.append("- `tables/summary.tex` — `booktabs`-таблица для финального отчёта.")
    out.append("")
    out.append("Воспроизведение:")
    out.append("")
    out.append("```bash")
    out.append("uv run python scripts/make_cifar_rerun_report.py \\")
    out.append("    --runs-root runs/cifar_grpo_200k_rerun \\")
    out.append("    --out-dir runs/presentation_200k")
    out.append("```")
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- entry point


def generate(runs_root: Path, out_dir: Path, base_curve: Path | None = None) -> list[Path]:
    """Generate every figure, table and the Markdown report; return written paths."""
    runs_map, coverage = load_runs(runs_root)
    runs = completed_runs(runs_map)
    figures_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    long_rows = build_summary_long(runs)
    wide_rows = build_summary_wide(runs)
    deltas = build_deltas(runs)
    timing = build_timing(runs)

    write_csv(tables_dir / "summary_long.csv", SUMMARY_LONG_COLUMNS, long_rows)
    write_csv(tables_dir / "summary_wide.csv", SUMMARY_WIDE_COLUMNS, wide_rows)
    write_csv(tables_dir / "deltas.csv", DELTA_COLUMNS, deltas)
    write_csv(tables_dir / "timing.csv", TIMING_COLUMNS, timing)
    write_latex(tables_dir / "summary.tex", runs)

    configure_style()
    figures: list[str] = []
    if any("dopri5" in run.evals for run in runs):
        plot_eval_bars(runs, "dopri5", figures_dir, FIG_EVAL_DOPRI5)
        figures.append(FIG_EVAL_DOPRI5)
    if any("sde" in run.evals for run in runs):
        plot_eval_bars(runs, "sde", figures_dir, FIG_EVAL_SDE)
        figures.append(FIG_EVAL_SDE)
    if any(run.complete for run in runs):
        plot_sde_vs_dopri5(runs, figures_dir)
        figures.append(FIG_SDE_VS_DOPRI5)
        plot_fid_heatmap(runs, figures_dir)
        figures.append(FIG_FID_HEATMAP)
        plot_precision_recall(runs, figures_dir)
        figures.append(FIG_PRECISION_RECALL)
    if any(run.train for run in runs):
        plot_training_rewards(runs, figures_dir)
        figures.append(FIG_TRAINING_REWARDS)
        plot_training_kl(runs, figures_dir)
        if any(run.mode == "beta_static" and run.train for run in runs):
            figures.append(FIG_TRAINING_KL)
        plot_drl_discriminator(runs, figures_dir)
        if any(run.reward == "drl" and run.train and "disc_loss" in run.train[0] for run in runs):
            figures.append(FIG_DRL_DISCRIMINATOR)
    if timing:
        plot_training_time(timing, figures_dir)
        figures.append(FIG_TRAINING_TIME)

    base_curve_present = False
    if base_curve is not None:
        base_curve_present = plot_base_context(load_jsonl(base_curve), figures_dir)
        if base_curve_present:
            figures.append(FIG_BASE_CONTEXT)

    report = out_dir / "README.md"
    report.write_text(
        build_report(runs, coverage, long_rows, deltas, timing, figures, base_curve_present),
        encoding="utf-8",
    )
    written = [report]
    written += [tables_dir / name for name in
                ("summary_long.csv", "summary_wide.csv", "deltas.csv", "timing.csv", "summary.tex")]
    written += [figures_dir / name for name in figures]
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root containing runs/ (default: parent of scripts/)",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="rerun root (default: <repo-root>/runs/cifar_grpo_200k_rerun)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: <repo-root>/runs/presentation_200k)",
    )
    parser.add_argument(
        "--base-curve",
        type=Path,
        default=None,
        help="optional base-FM curve JSONL (default: <repo-root>/runs/fid_curve.jsonl)",
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    runs_root = (args.runs_root or repo_root / "runs" / "cifar_grpo_200k_rerun").resolve()
    out_dir = (args.out_dir or repo_root / "runs" / "presentation_200k").resolve()
    base_curve = args.base_curve or repo_root / "runs" / "fid_curve.jsonl"
    if not base_curve.exists():
        base_curve = None
    paths = generate(runs_root, out_dir, base_curve)
    for path in paths:
        try:
            shown = path.relative_to(out_dir)
        except ValueError:
            shown = path
        print(f"wrote {shown}")


if __name__ == "__main__":
    main()
