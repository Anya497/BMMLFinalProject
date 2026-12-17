"""Build a reproducible report bundle from the CIFAR-10 Flow-GRPO 200k rerun.

The script reads only the experiment logs under a runs root (``train.jsonl``,
``eval.jsonl`` and an optional ``night_summary.json`` per run), an optional
same-protocol base evaluation, and an optional legacy base-FM curve. It writes a
self-contained presentation bundle: Markdown, CSV/LaTeX tables and PNG figures.
Raw logs are never modified.

The analysis is deliberately restricted to the deterministic ``dopri5``
sampler. SDE rows may still exist in the raw logs but are ignored here. The
finished rerun only contains ``beta0`` and ``beta_static`` for the three
rewards; ``beta_iterative`` is unfinished or absent and is reported as such
instead of being silently skipped.

Figures are embedded in ``README.md`` as base64 data URIs so the report renders
without relying on relative paths; pass ``--no-embed-images`` for plain links.

Example:
    uv run python scripts/make_cifar_rerun_report.py
    uv run python scripts/make_cifar_rerun_report.py \
        --runs-root runs/cifar_grpo_200k_rerun --out-dir runs/presentation_200k
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from drlft.reporting import configure_style, load_jsonl, save_figure  # noqa: E402

REWARDS = ("mmd", "energy", "drl")
MODES = ("beta0", "beta_static", "beta_iterative")
SAMPLER = "dopri5"

REWARD_LABELS = {"mmd": "MMD", "energy": "Energy", "drl": "DRL"}
MODE_LABELS = {"beta0": "β=0", "beta_static": "β static", "beta_iterative": "β iterative"}
REWARD_COLORS = {"mmd": "#1f77b4", "energy": "#2ca02c", "drl": "#d62728"}
MODE_COLORS = {"beta0": "#d62728", "beta_static": "#1f77b4", "beta_iterative": "#2ca02c"}
MODE_MARKERS = {"beta0": "o", "beta_static": "s", "beta_iterative": "^"}

METRICS = (
    ("fid", "FID", "lower"),
    ("fd_dino", "FD-DINO", "lower"),
    ("precision", "Precision", "higher"),
    ("recall", "Recall", "higher"),
)
METRIC_LABELS = {key: label for key, label, _direction in METRICS}

FIG_EVAL_DOPRI5 = "eval_dopri5_bars.png"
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
        """True when training and the ``dopri5`` evaluation are both present."""
        return bool(self.train) and SAMPLER in self.evals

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

    def eval_seconds(self) -> float | None:
        row = self.evals.get(SAMPLER)
        if row is not None:
            return float(row.get("t_total", 0.0)) or None
        for entry in self._night_entries():
            if entry.get("mode") == self.mode and entry.get("sampler") == SAMPLER:
                return float(entry.get("eval_seconds", 0.0)) or None
        return None


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(runs_root: Path) -> tuple[dict[tuple[str, str], Run], dict[str, dict[str, str]]]:
    """Load every available run and a per-reward coverage map (mode -> status).

    Only ``dopri5`` evaluation rows are kept; any SDE rows in the raw logs are
    ignored so the whole bundle is a single-protocol analysis.
    """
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
                if str(row.get("sampler")) == SAMPLER:
                    run.evals[SAMPLER] = row
            coverage[reward][mode] = run.status
            if run.train or run.evals:
                runs[(reward, mode)] = run
    return runs, coverage


def load_base_eval(path: Path | None) -> dict[str, Any] | None:
    """Load the same-protocol base evaluation, keeping only the ``dopri5`` row."""
    if path is None:
        return None
    rows = [row for row in load_jsonl(path) if str(row.get("sampler")) == SAMPLER]
    return rows[-1] if rows else None


def present_rewards(runs: dict[tuple[str, str], Run]) -> list[str]:
    return [reward for reward in REWARDS if any(key[0] == reward for key in runs)]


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


def row_reward_label(reward: str) -> str:
    return "Base FM 200k" if reward == "base" else REWARD_LABELS[reward]


def row_mode_label(mode: str) -> str:
    return "—" if mode == "base_200k" else MODE_LABELS[mode]


def fmt_metric(key: str, value: float) -> str:
    return fmt_rate(value) if key in ("precision", "recall") else fmt_fid(value)


def fmt_delta(key: str, value: float) -> str:
    if key in ("precision", "recall"):
        return f"{value:+.4f}"
    if key == "fid":
        return f"{value:+.3f}"
    return f"{value:+.2f}"


def metric(run: Run | None, key: str) -> float | None:
    if run is None:
        return None
    row = run.evals.get(SAMPLER)
    if row is None or key not in row:
        return None
    return float(row[key])


def base_metric(base: dict[str, Any] | None, key: str) -> float | None:
    if base is None or key not in base:
        return None
    return float(base[key])


# --------------------------------------------------------------------------- tables


SUMMARY_COLUMNS = (
    "reward", "mode", "n", "step", "seed",
    "fid", "fd_dino", "precision", "recall", "t_gen_s", "t_total_s",
)
DELTA_COLUMNS = ("reward", "metric", "beta0", "beta_static", "delta", "delta_pct")
TIMING_COLUMNS = ("reward", "mode", "train_s", "dopri5_eval_s", "total_s")
BASE_COLUMNS = ("n", "step", "seed", "fid", "fd_dino", "precision", "recall", "t_gen_s", "t_total_s")
BASE_COMPARISON_COLUMNS = (
    "metric", "direction", "base", "best_grpo", "best_reward", "best_mode", "delta", "delta_pct",
)


def build_summary(runs: list[Run], base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        row = run.evals.get(SAMPLER)
        if row is None:
            continue
        rows.append(
            {
                "reward": run.reward,
                "mode": run.mode,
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
    if base is not None:
        rows.append(
            {
                "reward": "base",
                "mode": "base_200k",
                "n": base.get("n"),
                "step": base.get("step"),
                "seed": base.get("seed"),
                "fid": base.get("fid"),
                "fd_dino": base.get("fd_dino"),
                "precision": base.get("precision"),
                "recall": base.get("recall"),
                "t_gen_s": base.get("t_gen"),
                "t_total_s": base.get("t_total"),
            }
        )
    return rows


def build_base_row(base: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": base.get("n"),
        "step": base.get("step"),
        "seed": base.get("seed"),
        "fid": base.get("fid"),
        "fd_dino": base.get("fd_dino"),
        "precision": base.get("precision"),
        "recall": base.get("recall"),
        "t_gen_s": base.get("t_gen"),
        "t_total_s": base.get("t_total"),
    }


def build_deltas(runs: list[Run]) -> list[dict[str, Any]]:
    by_key = {(run.reward, run.mode): run for run in runs}
    rows: list[dict[str, Any]] = []
    for reward in present_rewards({(run.reward, run.mode): run for run in runs}):
        beta0 = by_key.get((reward, "beta0"))
        static = by_key.get((reward, "beta_static"))
        if beta0 is None or static is None:
            continue
        for key, _label, _direction in METRICS:
            start = metric(beta0, key)
            end = metric(static, key)
            if start is None or end is None:
                continue
            delta = end - start
            rows.append(
                {
                    "reward": reward,
                    "metric": key,
                    "beta0": start,
                    "beta_static": end,
                    "delta": delta,
                    "delta_pct": (delta / start * 100.0) if start else None,
                }
            )
    return rows


def build_timing(runs: list[Run], base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        train_s = run.train_seconds()
        dopri_s = run.eval_seconds()
        total = sum(value for value in (train_s, dopri_s) if value is not None)
        rows.append(
            {
                "reward": run.reward,
                "mode": run.mode,
                "train_s": train_s,
                "dopri5_eval_s": dopri_s,
                "total_s": total or None,
            }
        )
    if base is not None:
        eval_s = float(base["t_total"]) if "t_total" in base else None
        rows.append(
            {
                "reward": "base",
                "mode": "base_200k",
                "train_s": None,
                "dopri5_eval_s": eval_s,
                "total_s": eval_s,
            }
        )
    return rows


def _best(runs: list[Run], key: str, lower: bool) -> Run | None:
    candidates = [run for run in runs if metric(run, key) is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda run: metric(run, key)) if lower else max(
        candidates, key=lambda run: metric(run, key)
    )


def build_base_comparison(base: dict[str, Any] | None, runs: list[Run]) -> list[dict[str, Any]]:
    """Best GRPO run per metric next to the same-protocol base evaluation."""
    if base is None:
        return []
    rows: list[dict[str, Any]] = []
    for key, _label, direction in METRICS:
        reference = base_metric(base, key)
        best = _best(runs, key, lower=(direction == "lower"))
        best_value = metric(best, key)
        if reference is None or best is None or best_value is None:
            continue
        delta = best_value - reference
        rows.append(
            {
                "metric": key,
                "direction": direction,
                "base": reference,
                "best_grpo": best_value,
                "best_reward": best.reward,
                "best_mode": best.mode,
                "delta": delta,
                "delta_pct": (delta / reference * 100.0) if reference else None,
            }
        )
    return rows


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_latex(path: Path, runs: list[Run], base: dict[str, Any] | None) -> None:
    """Write a booktabs table for the final report."""
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Reward & Mode & FID $\downarrow$ & FD-DINO $\downarrow$ & Precision $\uparrow$ & Recall $\uparrow$ \\",
        r"\midrule",
    ]
    for run in runs:
        fid = metric(run, "fid")
        fd = metric(run, "fd_dino")
        precision = metric(run, "precision")
        recall = metric(run, "recall")
        if fid is None:
            continue
        mode = r"$\beta{=}0$" if run.mode == "beta0" else r"$\beta$ static"
        lines.append(
            f"{REWARD_LABELS[run.reward]} & {mode} & "
            f"{fmt_fid(fid)} & {fmt_fid(fd)} & {fmt_rate(precision)} & {fmt_rate(recall)} \\\\"
        )
    if base is not None:
        lines.append(
            f"Base FM 200k & -- & {fmt_fid(base_metric(base, 'fid'))} & "
            f"{fmt_fid(base_metric(base, 'fd_dino'))} & "
            f"{fmt_rate(base_metric(base, 'precision'))} & "
            f"{fmt_rate(base_metric(base, 'recall'))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- figures


def plot_eval_bars(
    runs: list[Run], base: dict[str, Any] | None, figures_dir: Path
) -> None:
    """Grouped bars: one panel per metric, β=0 vs β static per reward."""
    rewards = sorted(
        {run.reward for run in runs if SAMPLER in run.evals},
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
                     if candidate.reward == reward and candidate.mode == mode and SAMPLER in candidate.evals),
                    None,
                )
                value = metric(run, key) if run else None
                values.append(float("nan") if value is None else value)
            bars = ax.bar([v + offset for v in x], values, width, color=MODE_COLORS[mode], label=MODE_LABELS[mode])
            for bar, value in zip(bars, values):
                if not math.isnan(value):
                    ax.text(bar.get_x() + bar.get_width() / 2, value, fmt_metric(key, value),
                            ha="center", va="bottom", fontsize=7)
        reference = base_metric(base, key)
        if reference is not None:
            ax.axhline(reference, color="black", linestyle="--", linewidth=1.1,
                       label="base 200k" if ax is axes[0] else None)
        ax.set_xticks(x, [REWARD_LABELS[reward] for reward in rewards])
        ax.set_title(title)
        ax.margins(y=0.14)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "CIFAR-10 200k rerun — final quality, Dormand-Prince (dopri5), n=10000, seed=0"
    )
    fig.subplots_adjust(top=0.84, wspace=0.28)
    save_figure(fig, figures_dir / FIG_EVAL_DOPRI5)


def plot_fid_heatmap(
    runs: list[Run], base: dict[str, Any] | None, figures_dir: Path
) -> None:
    rewards = sorted({run.reward for run in runs}, key=lambda reward: REWARDS.index(reward))
    modes = [mode for mode in ("beta0", "beta_static") if any(run.mode == mode for run in runs)]
    if not rewards or not modes:
        return
    lookup = {(run.reward, run.mode): run for run in runs}
    matrix = [
        [math.nan if (value := metric(lookup.get((reward, mode)), "fid")) is None else value
         for mode in modes]
        for reward in rewards
    ]
    flat = [value for row in matrix for value in row if not math.isnan(value)]
    if not flat:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    image = ax.imshow(matrix, cmap="viridis_r", aspect="auto")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if not math.isnan(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white", fontsize=10)
    ax.set_xticks(range(len(modes)), [MODE_LABELS[mode] for mode in modes])
    ax.set_yticks(range(len(rewards)), [REWARD_LABELS[reward] for reward in rewards])
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="FID ↓")
    reference = base_metric(base, "fid")
    subtitle = "" if reference is None else f" — base 200k = {reference:.2f}"
    fig.suptitle(f"FID heatmap (dopri5): reward × β mode, lower is better{subtitle}")
    fig.subplots_adjust(top=0.84)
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


def plot_precision_recall(
    runs: list[Run], base: dict[str, Any] | None, figures_dir: Path
) -> None:
    completed = [run for run in runs if run.complete]
    if not completed:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for run in completed:
        precision = metric(run, "precision")
        recall = metric(run, "recall")
        if precision is None or recall is None:
            continue
        ax.scatter(precision, recall, color=REWARD_COLORS[run.reward],
                   marker=MODE_MARKERS[run.mode], s=70, zorder=3)
    reward_handles = [Line2D([], [], marker="o", color=REWARD_COLORS[r], linestyle="None", label=REWARD_LABELS[r])
                      for r in present_rewards({(run.reward, run.mode): run for run in completed})]
    mode_handles = [Line2D([], [], marker=MODE_MARKERS[m], color="black", linestyle="None", label=MODE_LABELS[m])
                    for m in ("beta0", "beta_static") if any(run.mode == m for run in completed)]
    base_precision = base_metric(base, "precision")
    base_recall = base_metric(base, "recall")
    if base_precision is not None and base_recall is not None:
        ax.scatter(base_precision, base_recall, color="black", marker="*", s=260, zorder=4)
        mode_handles.append(
            Line2D([], [], marker="*", color="black", linestyle="None", markersize=12, label="base 200k")
        )
    ax.legend(handles=reward_handles + mode_handles, frameon=False, fontsize=9, loc="lower right")
    ax.set_xlabel("Precision ↑")
    ax.set_ylabel("Recall ↑")
    ax.set_title("Precision / recall trade-off on dopri5 (color = reward, marker = β mode)")
    fig.subplots_adjust(top=0.88)
    save_figure(fig, figures_dir / FIG_PRECISION_RECALL)


def plot_training_time(timing: list[dict[str, Any]], figures_dir: Path) -> None:
    if not timing:
        return
    labels = [f"{row_reward_label(row['reward'])}\n{row_mode_label(row['mode'])}" for row in timing]
    x = list(range(len(timing)))
    train = [(row["train_s"] or 0.0) / 3600.0 for row in timing]
    dopri = [(row["dopri5_eval_s"] or 0.0) / 3600.0 for row in timing]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x, train, color="#4c72b0", label="GRPO training")
    ax.bar(x, dopri, bottom=train, color="#c44e52", label="dopri5 eval")
    for xi, row in zip(x, timing):
        total = (row["total_s"] or 0.0) / 3600.0
        ax.text(xi, total, f"{total:.2f} h", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("wall clock, hours")
    ax.set_title("Wall-clock cost per run: training dominates; dopri5 eval adds ~15–16 minutes")
    ax.legend(frameon=False, fontsize=9)
    ax.margins(y=0.12)
    fig.subplots_adjust(bottom=0.20, top=0.88)
    save_figure(fig, figures_dir / FIG_TRAINING_TIME)


def plot_base_context(
    curve: list[dict[str, Any]], base: dict[str, Any] | None, figures_dir: Path
) -> bool:
    """Legacy base-FM curve plus the same-protocol base point, for context only."""
    if not curve and base is None:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (key, title) in zip(axes, (("fid", "FID ↓"), ("fd_dino", "FD-DINO ↓"))):
        if curve:
            ordered = sorted(curve, key=lambda row: row["step"])
            steps = [int(row["step"]) for row in ordered]
            ax.plot(steps, [float(row[key]) for row in ordered], "o-", color="#1f77b4",
                    linewidth=1.6, label="legacy Euler-100, n=5000")
        value = base_metric(base, key)
        if value is not None:
            step = int(base.get("step", 200000))
            ax.scatter([step], [value], color="#d62728", marker="*", s=260, zorder=4,
                       label="base 200k, dopri5, n=10000")
        ax.set_xlabel("base FM training steps")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Base flow matching: legacy curve vs same-protocol base evaluation")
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


def _quality_table(runs: list[Run], base: dict[str, Any] | None) -> list[str]:
    subset = [run for run in runs if SAMPLER in run.evals]
    if not subset:
        return ["No completed runs for this sampler."]
    rows = [
        "| run | mode | n | FID ↓ | FD-DINO ↓ | Precision ↑ | Recall ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for run in subset:
        row = run.evals[SAMPLER]
        rows.append(
            f"| {REWARD_LABELS[run.reward]} | {MODE_LABELS[run.mode]} | {row.get('n', '—')} | "
            f"{fmt_fid(metric(run, 'fid'))} | {fmt_fid(metric(run, 'fd_dino'))} | "
            f"{fmt_rate(metric(run, 'precision'))} | {fmt_rate(metric(run, 'recall'))} |"
        )
    if base is not None:
        rows.append(
            f"| Base FM 200k | — | {base.get('n', '—')} | {fmt_fid(base_metric(base, 'fid'))} | "
            f"{fmt_fid(base_metric(base, 'fd_dino'))} | {fmt_rate(base_metric(base, 'precision'))} | "
            f"{fmt_rate(base_metric(base, 'recall'))} |"
        )
    return rows


def _delta_table(deltas: list[dict[str, Any]]) -> list[str]:
    if not deltas:
        return ["No Δ data."]
    rows = [
        "| reward | metric | β=0 | β static | Δ | Δ, % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in deltas:
        pct = "—" if row["delta_pct"] is None else f"{row['delta_pct']:+.1f}%"
        rows.append(
            f"| {REWARD_LABELS[row['reward']]} | {row['metric']} | {row['beta0']:.4g} | "
            f"{row['beta_static']:.4g} | {row['delta']:+.4g} | {pct} |"
        )
    return rows


def _timing_table(timing: list[dict[str, Any]]) -> list[str]:
    rows = [
        "| reward | mode | train, h | dopri5 eval, h | total, h |",
        "|---|---|---:|---:|---:|",
    ]
    for row in timing:
        rows.append(
            f"| {row_reward_label(row['reward'])} | {row_mode_label(row['mode'])} | "
            f"{fmt_hours(row['train_s'])} | {fmt_hours(row['dopri5_eval_s'])} | "
            f"{fmt_hours(row['total_s'])} |"
        )
    return rows


def _base_comparison_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["No base comparison data."]
    lines = [
        "| metric | | base 200k | best GRPO | run | Δ | Δ, % |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in rows:
        arrow = "↓" if row["direction"] == "lower" else "↑"
        pct = "—" if row["delta_pct"] is None else f"{row['delta_pct']:+.1f}%"
        key = row["metric"]
        run = f"{REWARD_LABELS[row['best_reward']]}, {MODE_LABELS[row['best_mode']]}"
        lines.append(
            f"| {METRIC_LABELS[key]} | {arrow} | {fmt_metric(key, row['base'])} | "
            f"{fmt_metric(key, row['best_grpo'])} | {run} | {fmt_delta(key, row['delta'])} | {pct} |"
        )
    return lines


def _base_summary(base: dict[str, Any], base_comparison: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    out.append(
        f"- База 200k (`ema_0200000.pt`, dopri5): FID **{fmt_fid(base_metric(base, 'fid'))}**, "
        f"FD-DINO **{fmt_fid(base_metric(base, 'fd_dino'))}**, precision "
        f"**{fmt_rate(base_metric(base, 'precision'))}**, recall "
        f"**{fmt_rate(base_metric(base, 'recall'))}**."
    )
    by_metric = {row["metric"]: row for row in base_comparison}
    for key, label, _direction in METRICS:
        row = by_metric.get(key)
        if row is None:
            continue
        out.append(
            f"- Лучший GRPO {label}: **{fmt_metric(key, row['best_grpo'])}** "
            f"({REWARD_LABELS[row['best_reward']]}, {MODE_LABELS[row['best_mode']]}), "
            f"Δ к базе {fmt_delta(key, row['delta'])}."
        )
    fid = by_metric.get("fid")
    fd_dino = by_metric.get("fd_dino")
    if fid is not None:
        if fid["base"] < fid["best_grpo"]:
            out.append("- По **FID база лучше любого GRPO-прогона**; дообучение его не улучшило.")
        else:
            out.append("- По **FID лучший GRPO-прогон лучше базы**.")
    if fd_dino is not None:
        if fd_dino["best_grpo"] < fd_dino["base"]:
            out.append("- По **FD-DINO лучший GRPO-прогон лучше базы**.")
        else:
            out.append("- По **FD-DINO база лучше любого GRPO-прогона**.")
    return out


def build_report(
    runs: list[Run],
    coverage: dict[str, dict[str, str]],
    deltas: list[dict[str, Any]],
    timing: list[dict[str, Any]],
    base: dict[str, Any] | None,
    base_comparison: list[dict[str, Any]],
    figures: list[str],
    image: Callable[[str, str], str],
) -> str:
    out: list[str] = []
    out.append("# CIFAR-10 Flow-GRPO 200k rerun: `dopri5` tables and figures")
    out.append("")
    out.append("Отчёт собран только из логов `runs/cifar_grpo_200k_rerun` и eval базы "
               "`runs/eval_base200k_n10000.jsonl`; сырые логи не изменялись. Анализ "
               "ограничен детерминированным сэмплером Dormand-Prince (`dopri5`), все "
               "оценки — `n=10000`, `seed=0`. SDE-строки из логов здесь не используются.")
    out.append("")
    out.append("## Коротко")
    out.append("")
    if base is not None:
        out.extend(_base_summary(base, base_comparison))
    else:
        best = _best(runs, "fid", lower=True)
        if best is not None:
            out.append(
                f"- Лучший FID среди GRPO-прогонов: **{fmt_fid(metric(best, 'fid'))}** "
                f"({REWARD_LABELS[best.reward]}, {MODE_LABELS[best.mode]})."
            )
    if _beta_static_helps_drl(runs):
        out.append(
            "- **β static помогает DRL по FID**, но немного ухудшает FID/FD-DINO у MMD и "
            "Energy (подробности в таблице Δ)."
        )
    else:
        out.append("- **β static по-разному влияет на rewards:** сравнение — в таблице Δ ниже.")
    out.append("- **β iterative не завершён:** для DRL есть только начало `train.log`, у "
               "MMD/Energy каталогов нет. В таблицы он не включён.")
    if base is None:
        out.append("- **Оценки базы в том же протоколе нет:** база не загружена, сравнение "
                   "с ней пропущено.")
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
    out.append("- Оценка только `dopri5` (`atol=rtol=1e-5`, адаптивное число шагов, ≈122 NFE). "
               "GRPO во время обучения по-прежнему использует аналитический log-prob "
               "Euler–Maruyama SDE; `ode_last_step` — не ODE-солвер.")
    out.append("- FID/FD-DINO/P/R считаются относительно train-референсов CIFAR-10. База 200k "
               "оценена в том же протоколе (`n=10000`, `seed=0`, `dopri5`), поэтому сравнение "
               "с ней корректно.")
    out.append("")
    if base is not None:
        out.append("## База 200k против лучшего GRPO")
        out.append("")
        out.append("Для каждой метрики показан лучший GRPO-прогон рядом с базой в одинаковом "
                   "протоколе. Стрелка — желаемое направление метрики.")
        out.append("")
        out.extend(_base_comparison_table(base_comparison))
        out.append("")
    out.append("## Качество: dopri5")
    out.append("")
    out.extend(_quality_table(runs, base))
    out.append("")
    out.append(image(FIG_EVAL_DOPRI5, "dopri5 quality"))
    out.append("")
    out.append("## Δ β static − β=0")
    out.append("")
    out.extend(_delta_table(deltas))
    out.append("")
    out.append("## Время")
    out.append("")
    out.extend(_timing_table(timing))
    out.append("")
    out.append("Время взято из логов: `train.jsonl` (последняя итерация) и `eval.jsonl` "
               "(`t_total`). `dopri5`-eval занимает ~15–16 минут; обучение с β static "
               "дольше из-за дополнительного forward якоря.")
    out.append("")
    if FIG_FID_HEATMAP in figures:
        out.append("## FID по rewards и β")
        out.append("")
        out.append(image(FIG_FID_HEATMAP, "FID heatmap"))
        out.append("")
    if FIG_TRAINING_REWARDS in figures:
        out.append("## Динамика обучения")
        out.append("")
        out.append(image(FIG_TRAINING_REWARDS, "Training rewards"))
        out.append("")
    if FIG_TRAINING_KL in figures:
        out.append(image(FIG_TRAINING_KL, "KL traces"))
        out.append("")
    if FIG_DRL_DISCRIMINATOR in figures:
        out.append("## DRL-дискриминатор")
        out.append("")
        out.append("DRL использует online-дискриминатор: награда `r = log D = -softplus(-s)` "
                   "входит в GRPO через нормированный advantage, а дискриминатор отдельно "
                   "обновляется BCE-лоссом (`AdamW`, `disc_lr=1e-4`). Отдельного взвешенного "
                   "GAN-слагаемого в лоссе политики нет.")
        out.append("")
        out.append(image(FIG_DRL_DISCRIMINATOR, "DRL discriminator"))
        out.append("")
    if FIG_PRECISION_RECALL in figures:
        out.append("## Precision / recall")
        out.append("")
        out.append(image(FIG_PRECISION_RECALL, "Precision-recall"))
        out.append("")
    if FIG_TRAINING_TIME in figures:
        out.append("## Стоимость по времени")
        out.append("")
        out.append(image(FIG_TRAINING_TIME, "Training time"))
        out.append("")
    if FIG_BASE_CONTEXT in figures:
        out.append("## Контекст: базовая FM-модель")
        out.append("")
        out.append("Синяя кривая — старая оценка базы (Euler-100, `n=5000`) и приведена только "
                   "для тренда. Красная звезда — база 200k в том же протоколе, что и GRPO "
                   "(`dopri5`, `n=10000`, `seed=0`).")
        out.append("")
        out.append(image(FIG_BASE_CONTEXT, "Base FM context"))
        out.append("")
    out.append("## Файлы")
    out.append("")
    out.append("- `tables/summary.csv` — по одной строке на GRPO-прогон (только `dopri5`).")
    out.append("- `tables/deltas.csv` — β static минус β=0, абсолютно и в процентах.")
    out.append("- `tables/timing.csv` — train/dopri5-eval секунды.")
    out.append("- `tables/base_eval.csv` — eval базы 200k в том же протоколе.")
    out.append("- `tables/base_comparison.csv` — база против лучшего GRPO по каждой метрике.")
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
    out.append("По умолчанию картинки встроены в этот Markdown как base64, чтобы отчёт "
               "открывался без относительных путей. Для обычных ссылок добавьте "
               "`--no-embed-images`.")
    out.append("")
    return "\n".join(out)


def _beta_static_helps_drl(runs: list[Run]) -> bool:
    """True when DRL β static improves FID over β=0 under dopri5."""
    by_key = {(run.reward, run.mode): run for run in runs}
    beta0 = by_key.get(("drl", "beta0"))
    static = by_key.get(("drl", "beta_static"))
    if beta0 is None or static is None:
        return False
    start = metric(beta0, "fid")
    end = metric(static, "fid")
    return start is not None and end is not None and end < start


# --------------------------------------------------------------------------- entry point


def image_markdown(figures_dir: Path, filename: str, alt: str, embed: bool) -> str:
    """Render a Markdown image, either embedded as base64 or as a relative link."""
    if not embed:
        return f"![{alt}](figures/{filename})"
    payload = base64.b64encode((figures_dir / filename).read_bytes()).decode("ascii")
    return f"![{alt}](data:image/png;base64,{payload})"


def generate(
    runs_root: Path,
    out_dir: Path,
    base_eval: Path | None = None,
    base_curve: Path | None = None,
    embed_images: bool = True,
) -> list[Path]:
    """Generate every figure, table and the Markdown report; return written paths."""
    runs_map, coverage = load_runs(runs_root)
    runs = completed_runs(runs_map)
    base = load_base_eval(base_eval)
    figures_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = build_summary(runs, base)
    deltas = build_deltas(runs)
    timing = build_timing(runs, base)
    base_comparison = build_base_comparison(base, runs)

    table_names = ["summary.csv", "deltas.csv", "timing.csv", "summary.tex"]
    write_csv(tables_dir / "summary.csv", SUMMARY_COLUMNS, summary_rows)
    write_csv(tables_dir / "deltas.csv", DELTA_COLUMNS, deltas)
    write_csv(tables_dir / "timing.csv", TIMING_COLUMNS, timing)
    write_latex(tables_dir / "summary.tex", runs, base)
    if base is not None:
        write_csv(tables_dir / "base_eval.csv", BASE_COLUMNS, [build_base_row(base)])
        write_csv(
            tables_dir / "base_comparison.csv",
            BASE_COMPARISON_COLUMNS,
            base_comparison,
        )
        table_names += ["base_eval.csv", "base_comparison.csv"]

    configure_style()
    figures: list[str] = []
    if any(SAMPLER in run.evals for run in runs):
        plot_eval_bars(runs, base, figures_dir)
        figures.append(FIG_EVAL_DOPRI5)
        plot_fid_heatmap(runs, base, figures_dir)
        figures.append(FIG_FID_HEATMAP)
        plot_precision_recall(runs, base, figures_dir)
        figures.append(FIG_PRECISION_RECALL)
    if any(run.train for run in runs):
        plot_training_rewards(runs, figures_dir)
        figures.append(FIG_TRAINING_REWARDS)
        if any(run.mode == "beta_static" and run.train for run in runs):
            plot_training_kl(runs, figures_dir)
            figures.append(FIG_TRAINING_KL)
        if any(run.reward == "drl" and run.train and "disc_loss" in run.train[0] for run in runs):
            plot_drl_discriminator(runs, figures_dir)
            figures.append(FIG_DRL_DISCRIMINATOR)
    if timing:
        plot_training_time(timing, figures_dir)
        figures.append(FIG_TRAINING_TIME)

    curve_rows = load_jsonl(base_curve) if base_curve is not None else []
    if plot_base_context(curve_rows, base, figures_dir):
        figures.append(FIG_BASE_CONTEXT)

    report = out_dir / "README.md"
    report.write_text(
        build_report(
            runs,
            coverage,
            deltas,
            timing,
            base,
            base_comparison,
            figures,
            lambda name, alt: image_markdown(figures_dir, name, alt, embed_images),
        ),
        encoding="utf-8",
    )
    written = [report]
    written += [tables_dir / name for name in table_names]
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
        "--base-eval",
        type=Path,
        default=None,
        help="same-protocol base eval JSONL (default: <repo-root>/runs/eval_base200k_n10000.jsonl)",
    )
    parser.add_argument(
        "--base-curve",
        type=Path,
        default=None,
        help="optional legacy base-FM curve JSONL (default: <repo-root>/runs/fid_curve.jsonl)",
    )
    parser.add_argument(
        "--no-embed-images",
        action="store_true",
        help="write relative figure links instead of embedding base64 images",
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    runs_root = (args.runs_root or repo_root / "runs" / "cifar_grpo_200k_rerun").resolve()
    out_dir = (args.out_dir or repo_root / "runs" / "presentation_200k").resolve()
    base_eval = args.base_eval or repo_root / "runs" / "eval_base200k_n10000.jsonl"
    base_curve = args.base_curve or repo_root / "runs" / "fid_curve.jsonl"
    if not base_eval.exists():
        base_eval = None
    if not base_curve.exists():
        base_curve = None
    paths = generate(
        runs_root,
        out_dir,
        base_eval=base_eval,
        base_curve=base_curve,
        embed_images=not args.no_embed_images,
    )
    for path in paths:
        try:
            shown = path.relative_to(out_dir)
        except ValueError:
            shown = path
        print(f"wrote {shown}")


if __name__ == "__main__":
    main()
