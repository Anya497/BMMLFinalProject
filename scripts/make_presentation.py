"""Build reproducible figures and Markdown tables from the finished GRPO runs.

The script only reads experiment logs under ``<repo_root>/runs`` and writes a
self-contained presentation bundle to ``<repo_root>/runs/presentation`` by
default. Raw logs are never modified.

Example:
    uv run python scripts/make_presentation.py
    uv run python scripts/make_presentation.py --out-dir /tmp/presentation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

DATASETS = ("gmm8", "checkerboard", "moons")
REWARDS = ("mmd", "energy", "drl")
TOY_MODES = ("beta0", "beta_static", "beta_iterative")
CIFAR_MODES = ("beta0", "beta_static")
MODE_LABELS = {"beta0": "β=0", "beta_static": "β static", "beta_iterative": "β iterative"}
REWARD_LABELS = {"mmd": "MMD", "energy": "Energy", "drl": "DRL"}
REWARD_COLORS = {"mmd": "#1f77b4", "energy": "#2ca02c", "drl": "#d62728"}
MODE_STYLES = {"beta0": "-", "beta_static": "--", "beta_iterative": ":"}
CIFAR_COLORS = {"base": "#8c8c8c", "beta0": "#d62728", "beta_static": "#1f77b4"}

FIG_TOY_W2 = "toy_dynamics_w2.png"
FIG_TOY_MMD2 = "toy_dynamics_mmd2.png"
FIG_TOY_FINAL = "toy_final_w2.png"
FIG_CIFAR_DYN = "cifar_reward_kl.png"
FIG_CIFAR_QUALITY = "cifar_quality_before_after.png"
FIG_CIFAR_SAMPLERS = "cifar_sampler_comparison.png"
FIG_CIFAR_BASE = "cifar_base_fm_curve.png"
FIGURES = (
    FIG_TOY_W2,
    FIG_TOY_MMD2,
    FIG_TOY_FINAL,
    FIG_CIFAR_DYN,
    FIG_CIFAR_QUALITY,
    FIG_CIFAR_SAMPLERS,
    FIG_CIFAR_BASE,
)


# --------------------------------------------------------------------------- loading


def load_json(path: Path) -> dict[str, Any]:
    """Read one JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL artifact, skipping blank lines."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_toy(toy_dir: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load all 27 toy runs, keyed by (dataset, reward, beta mode)."""
    runs: dict[tuple[str, str, str], dict[str, Any]] = {}
    for dataset in DATASETS:
        for reward in REWARDS:
            for mode in TOY_MODES:
                payload = load_json(toy_dir / f"{dataset}_{reward}_{mode}.json")
                history = payload.get("history") or [payload["eval_initial"], payload["eval_final"]]
                runs[(dataset, reward, mode)] = {
                    "initial": payload["eval_initial"],
                    "final": payload["eval_final"],
                    "history": history,
                }
    return runs


def load_toy_floor(runs_dir: Path) -> dict[str, dict[str, float]]:
    """Load data-vs-data floors from the toy base evaluation."""
    base = load_json(runs_dir / "toy_base.json")
    return {name: dict(values["data_vs_data"]) for name, values in base.items()}


def load_cifar_train(runs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load CIFAR reward traces for the two fine-tuning modes."""
    root = runs_dir / "cifar_grpo_20k"
    return {mode: load_jsonl(root / mode / "train.jsonl") for mode in CIFAR_MODES}


def load_cifar_eval(runs_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load final CIFAR evaluations, keyed by (beta mode, sampler)."""
    root = runs_dir / "cifar_grpo_20k"
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for mode in CIFAR_MODES:
        for row in load_jsonl(root / mode / "eval.jsonl"):
            rows[(mode, row["sampler"])] = row
    return rows


def load_base_eval(runs_dir: Path) -> dict[str, dict[str, Any]]:
    """Load base-20k evaluations with the samplers used for the fine-tuned models."""
    curve = load_jsonl(runs_dir / "fid_curve.jsonl")
    ode = [row for row in curve if row["step"] == 20000]
    samplers = load_jsonl(runs_dir / "sampler_cmp.jsonl")
    sde = [
        row
        for row in samplers
        if row["step"] == 20000
        and row["sampler"] == "sde"
        and row["steps"] == 10
        and abs(float(row["sde_a"]) - 0.3) < 1e-9
    ]
    return {"ode": ode[-1], "sde": sde[0]}


# --------------------------------------------------------------------------- formatting


def fmt_toy(value: float) -> str:
    """Compact 3-significant-digit formatting for toy distances."""
    return f"{value:.3g}"


def fmt_fid(value: float) -> str:
    return f"{value:.2f}"


def fmt_rate(value: float) -> str:
    return f"{value:.3f}"


def nearest(rows: list[dict[str, Any]], iteration: int) -> dict[str, Any]:
    """Find the logged row closest to a given iteration."""
    return min(rows, key=lambda row: abs(int(row["iter"]) - iteration))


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
    # Manual subplots_adjust calls already reserve room for suptitles/legends;
    # tight_layout would override them and can clip the figure-level legend.
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def toy_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    seen: dict[str, Any] = {}
    for handle, label in zip(handles, labels):
        seen.setdefault(label, handle)
    fig.legend(
        seen.values(), seen.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.92),
        ncol=6, frameon=False,
    )


def plot_toy_dynamics(
    toy: dict[tuple[str, str, str], dict[str, Any]],
    floor: dict[str, dict[str, float]],
    figures_dir: Path,
    metric: str,
    filename: str,
) -> None:
    """Plot start-to-final metric dynamics for all 27 toy runs."""
    label = "W₂" if metric == "w2" else "MMD²"
    values = [
        point[metric]
        for row in toy.values()
        for point in row["history"]
        if point[metric] > 0
    ]
    upper = max(values) * 1.5
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        for reward in REWARDS:
            for mode in TOY_MODES:
                row = toy[(dataset, reward, mode)]
                xs = [point["iter"] for point in row["history"]]
                ys = [point[metric] for point in row["history"]]
                ax.plot(
                    xs,
                    ys,
                    color=REWARD_COLORS[reward],
                    linestyle=MODE_STYLES[mode],
                    linewidth=1.5,
                    label=f"{REWARD_LABELS[reward]} {MODE_LABELS[mode]}",
                )
        floor_value = floor[dataset][metric]
        if floor_value > 0:
            ax.axhline(floor_value, color="black", linestyle="-.", linewidth=1.0, label="data floor")
        ax.set_title(dataset)
        ax.set_xlabel("GRPO iteration")
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-3, top=upper)
    axes[0].set_ylabel(label)
    fig.suptitle(f"Toy GRPO: {label} dynamics, 3 rewards × 3 β modes")
    toy_legend(fig, axes[0])
    fig.subplots_adjust(top=0.78, wspace=0.08)
    save_figure(fig, figures_dir / filename)


def plot_toy_final(
    toy: dict[tuple[str, str, str], dict[str, Any]],
    floor: dict[str, dict[str, float]],
    figures_dir: Path,
) -> None:
    """Small-multiple bar chart of final W₂ by dataset, reward and β mode."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
    for i, dataset in enumerate(DATASETS):
        for j, reward in enumerate(REWARDS):
            ax = axes[i, j]
            values = [toy[(dataset, reward, mode)]["final"]["w2"] for mode in TOY_MODES]
            bars = ax.bar(range(3), values, color=["#4c72b0", "#dd8452", "#55a868"])
            ax.axhline(floor[dataset]["w2"], color="black", linestyle="-.", linewidth=1.0)
            ax.set_yscale("log")
            ax.set_ylim(0.05, 60)
            ax.set_xticks(range(3), ["β=0", "static", "iterative"], fontsize=8)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15, f"{value:.2f}",
                        ha="center", va="bottom", fontsize=7)
            ax.set_title(f"{dataset} / {REWARD_LABELS[reward]}", fontsize=10)
    fig.supylabel("final W₂ (log scale)")
    fig.suptitle("Toy GRPO: final W₂ after 500 iterations (dashed = data-vs-data floor)")
    fig.subplots_adjust(top=0.92, hspace=0.35, wspace=0.12)
    save_figure(fig, figures_dir / FIG_TOY_FINAL)


def plot_cifar_dynamics(train: dict[str, list[dict[str, Any]]], figures_dir: Path) -> None:
    """Plot CIFAR reward and KL traces for β=0 vs β=static."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for mode in CIFAR_MODES:
        rows = train[mode]
        xs = [row["iter"] for row in rows]
        axes[0].plot(xs, [row["reward_mean"] for row in rows], linewidth=1.5, label=MODE_LABELS[mode])
        axes[1].plot(xs, [row.get("kl", 0.0) for row in rows], linewidth=1.5, label=MODE_LABELS[mode])
    axes[0].axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    axes[0].set_title("Discriminator reward (higher = more hacking)")
    axes[0].set_ylabel("mean reward per sample")
    axes[1].set_title("KL to anchor")
    axes[1].set_ylabel("KL")
    for ax in axes:
        ax.set_xlabel("GRPO iteration")
        ax.legend(frameon=False)
    fig.suptitle("CIFAR DRL Flow-GRPO: reward rises while β=static keeps the model closer")
    fig.subplots_adjust(top=0.84)
    save_figure(fig, figures_dir / FIG_CIFAR_DYN)


def plot_cifar_quality(
    base: dict[str, dict[str, Any]],
    fine: dict[tuple[str, str], dict[str, Any]],
    figures_dir: Path,
) -> None:
    """Before/after quality bars for both samplers and all four metrics."""
    metrics = (("fid", "FID ↓"), ("fd_dino", "FD_DINO ↓"),
               ("precision", "Precision ↑"), ("recall", "Recall ↑"))
    samplers = (("ode", "ODE-100"), ("sde", "SDE-10 a=0.3"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        x = list(range(len(samplers)))
        width = 0.26
        base_values = [base[sampler][key] for sampler, _ in samplers]
        beta0_values = [fine[("beta0", sampler)][key] for sampler, _ in samplers]
        static_values = [fine[("beta_static", sampler)][key] for sampler, _ in samplers]
        ax.bar([v - width for v in x], base_values, width, color=CIFAR_COLORS["base"], label="base 20k (n=5k)")
        ax.bar(x, beta0_values, width, color=CIFAR_COLORS["beta0"], label="DRL β=0 (n=10k)")
        ax.bar([v + width for v in x], static_values, width, color=CIFAR_COLORS["beta_static"],
               label="DRL β=static (n=10k)")
        ax.set_xticks(x, [label for _, label in samplers])
        ax.set_title(title)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("CIFAR-10: quality before and after DRL fine-tuning (base 20k)")
    fig.text(0.5, 0.01, "Base evaluated on n=5000, fine-tuned on n=10000: FID is not strictly comparable across n.",
             ha="center", fontsize=8, color="#555555")
    fig.subplots_adjust(top=0.91, bottom=0.09, hspace=0.35)
    save_figure(fig, figures_dir / FIG_CIFAR_QUALITY)


def plot_cifar_samplers(sampler_rows: list[dict[str, Any]], figures_dir: Path) -> None:
    """Compare samplers on the un-fine-tuned 20k and 100k checkpoints."""
    combos = (
        ("ode", None, 100, "ODE-100"),
        ("ode", None, 10, "ODE-10"),
        ("sde", 0.3, 10, "SDE-10 a=0.3"),
        ("sde", 0.7, 10, "SDE-10 a=0.7"),
        ("sde", 0.7, 20, "SDE-20 a=0.7"),
    )
    steps = (20000, 100000)

    def row_for(step: int, sampler: str, sde_a: float | None, n_steps: int) -> dict[str, Any]:
        for row in sampler_rows:
            if (row["step"] != step or row["sampler"] != sampler or row["steps"] != n_steps):
                continue
            if (sde_a is None and row["sde_a"] is None) or (
                sde_a is not None and row["sde_a"] is not None and abs(float(row["sde_a"]) - sde_a) < 1e-9
            ):
                return row
        raise ValueError(f"missing sampler row: step={step} sampler={sampler} "
                         f"sde_a={sde_a} steps={n_steps}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (key, title) in zip(axes, (("fid", "FID ↓"), ("fd_dino", "FD_DINO ↓"))):
        x = list(range(len(combos)))
        width = 0.36
        for offset, step in zip((-width / 2, width / 2), steps):
            values = [row_for(step, *combo[:3])[key] for combo in combos]
            ax.bar([v + offset for v in x], values, width, label=f"base {step // 1000}k")
        ax.set_xticks(x, [combo[3] for combo in combos], fontsize=8)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Sampler comparison on the base flow (n=5000, same seed)")
    fig.subplots_adjust(top=0.84, bottom=0.16)
    save_figure(fig, figures_dir / FIG_CIFAR_SAMPLERS)


def plot_cifar_base_curve(curve: list[dict[str, Any]], figures_dir: Path) -> None:
    """Show how the base flow improved with pretraining steps; mark the 20k base."""
    curve = sorted(curve, key=lambda row: row["step"])
    steps = [row["step"] for row in curve]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (key, title) in zip(axes, (("fid", "FID ↓"), ("fd_dino", "FD_DINO ↓"))):
        ax.plot(steps, [row[key] for row in curve], "o-", color="#1f77b4", linewidth=1.6)
        ax.axvline(20000, color="#d62728", linestyle="--", linewidth=1.4, label="20k base used for GRPO")
        ax.set_xlabel("base FM training steps")
        ax.set_ylabel(title)
        ax.set_title(f"Base flow: {title} vs training steps")
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Context: base flow-matching quality before GRPO fine-tuning (n=5000, ODE-100)")
    fig.subplots_adjust(top=0.83)
    save_figure(fig, figures_dir / FIG_CIFAR_BASE)


# --------------------------------------------------------------------------- report


def build_report(
    toy: dict[tuple[str, str, str], dict[str, Any]],
    floor: dict[str, dict[str, float]],
    train: dict[str, list[dict[str, Any]]],
    fine: dict[tuple[str, str], dict[str, Any]],
    base: dict[str, dict[str, Any]],
    sampler_rows: list[dict[str, Any]],
) -> str:
    """Render the full Markdown presentation with tables and figure links."""
    out: list[str] = []
    out.append("# Flow-GRPO: что изменилось после дообучения")
    out.append("")
    out.append("Все числа посчитаны из логов в `runs/`; сырые логи не изменялись. "
               "Картинки лежат в `figures/` рядом с этим файлом.")
    out.append("")
    out.append("## Коротко")
    out.append("")
    out.append("- **Toy:** MMD и Energy не расходятся (W₂ 0.20–0.34; на gmm8 даже улучшение "
               "0.384→0.315); DRL уходит в reward hacking во всех 9 прогонах "
               "(W₂ 2.87–31.14), β>0 только замедляет уход.")
    out.append("- **CIFAR:** запускалась **только DRL-награда** (β=0 и β=static). "
               "β=static заметно лучше β=0: ODE FID 26.2 против 48.5, SDE FID 28.6 против 57.2.")
    out.append("- **Цена дообучения:** precision растёт, recall падает; награда растёт, FID ухудшается — "
               "типичный reward hacking дискриминатора, обученного на базовой 20k-модели.")
    out.append("- **Честная оговорка:** база CIFAR оценена на n=5000, дообученные модели — на n=10000, "
               "поэтому FID сравниваем приблизительно. MMD/Energy на CIFAR не запускались.")
    out.append("")

    out.append("## 1. Toy: W₂ до → после (3 датасета × 3 награды × 3 режима β)")
    out.append("")
    out.append("Пол `data vs data`: " + ", ".join(
        f"{name} {fmt_toy(floor[name]['w2'])}" for name in DATASETS) + ".")
    out.append("")
    out.append("| датасет | награда | β=0 | β static | β iterative |")
    out.append("|---|---|---:|---:|---:|")
    for dataset in DATASETS:
        for reward in REWARDS:
            cells = []
            for mode in TOY_MODES:
                row = toy[(dataset, reward, mode)]
                start, end = row["initial"]["w2"], row["final"]["w2"]
                flag = " ⚠️" if end > 1.0 else ""
                cells.append(f"{fmt_toy(start)} → {fmt_toy(end)}{flag}")
            out.append(f"| {dataset} | {REWARD_LABELS[reward]} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("![Toy W2 dynamics](figures/" + FIG_TOY_W2 + ")")
    out.append("")
    out.append("![Toy final W2](figures/" + FIG_TOY_FINAL + ")")
    out.append("")

    out.append("## 2. Toy: MMD² до → после")
    out.append("")
    out.append("| датасет | награда | β=0 | β static | β iterative |")
    out.append("|---|---|---:|---:|---:|")
    for dataset in DATASETS:
        for reward in REWARDS:
            cells = []
            for mode in TOY_MODES:
                row = toy[(dataset, reward, mode)]
                start, end = row["initial"]["mmd2"], row["final"]["mmd2"]
                flag = " ⚠️" if end > 0.05 else ""
                cells.append(f"{fmt_toy(start)} → {fmt_toy(end)}{flag}")
            out.append(f"| {dataset} | {REWARD_LABELS[reward]} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("![Toy MMD2 dynamics](figures/" + FIG_TOY_MMD2 + ")")
    out.append("")

    out.append("## 3. CIFAR: качество до и после DRL-дообучения")
    out.append("")
    out.append("База — `ema_0020000.pt` (20k шагов FM). На CIFAR запускалась **только DRL-награда**, "
               "режимов `beta_iterative`, MMD и Energy здесь не было.")
    out.append("")
    out.append("| сэмплер | модель | n | FID ↓ | FD_DINO ↓ | Precision ↑ | Recall ↑ |")
    out.append("|---|---|---:|---:|---:|---:|---:|")
    sampler_labels = (("ode", "ODE-100"), ("sde", "SDE-10 a=0.3"))
    for sampler, label in sampler_labels:
        row = base[sampler]
        out.append(
            f"| {label} | база 20k | {row['n']} | {fmt_fid(row['fid'])} | {fmt_fid(row['fd_dino'])} | "
            f"{fmt_rate(row['precision'])} | {fmt_rate(row['recall'])} |"
        )
        for mode in CIFAR_MODES:
            row = fine[(mode, sampler)]
            out.append(
                f"| {label} | DRL {MODE_LABELS[mode]} | {row['n']} | {fmt_fid(row['fid'])} | "
                f"{fmt_fid(row['fd_dino'])} | {fmt_rate(row['precision'])} | {fmt_rate(row['recall'])} |"
            )
    out.append("")
    out.append("⚠️ Базовая модель оценена на `n=5000` (`runs/fid_curve.jsonl`, `runs/sampler_cmp.jsonl`), "
               "дообученные — на `n=10000` (`runs/cifar_grpo_20k/*/eval.jsonl`). "
               "FID и P/R зависят от n, поэтому сравнение приблизительное.")
    out.append("")
    out.append("![CIFAR quality before/after](figures/" + FIG_CIFAR_QUALITY + ")")
    out.append("")

    out.append("## 4. CIFAR: динамика награды и KL")
    out.append("")
    out.append("| итерация | reward β=0 | KL β=0 | reward β=static | KL β=static |")
    out.append("|---:|---:|---:|---:|---:|")
    for milestone in (1, 250, 500, 750, 1000):
        row0, row1 = nearest(train["beta0"], milestone), nearest(train["beta_static"], milestone)
        out.append(
            f"| {milestone} | {row0['reward_mean']:.2f} | {row0.get('kl', 0):.2f} | "
            f"{row1['reward_mean']:.2f} | {row1.get('kl', 0):.2f} |"
        )
    out.append("")
    out.append("Награда растёт (−16.6 → +5.35 при β=0; −16.6 → −2.71 при β=static), "
               "но FID ухудшается: это reward hacking дискриминатора, обученного на базовой модели. "
               "β=static замедляет уход, но KL за 1000 шагов вырос до ~4.4.")
    out.append("")
    out.append("![CIFAR reward and KL](figures/" + FIG_CIFAR_DYN + ")")
    out.append("")

    out.append("## 5. Сравнение сэмплеров на базовой модели (без GRPO)")
    out.append("")
    out.append("| чекпоинт | сэмплер | FID ↓ | FD_DINO ↓ | Precision ↑ | Recall ↑ | t_gen, s / 5k |")
    out.append("|---:|---|---:|---:|---:|---:|---:|")
    ordered = sorted(
        sampler_rows,
        key=lambda row: (row["step"], row["sampler"], row["steps"], float(row["sde_a"] or 0)),
    )
    for row in ordered:
        if row["sampler"] == "sde":
            name = f"SDE-{row['steps']} a={row['sde_a']}"
        else:
            name = f"ODE-{row['steps']}"
        out.append(
            f"| {row['step'] // 1000}k | {name} | {fmt_fid(row['fid'])} | {fmt_fid(row['fd_dino'])} | "
            f"{fmt_rate(row['precision'])} | {fmt_rate(row['recall'])} | {row['t_gen']:.1f} |"
        )
    out.append("")
    out.append("SDE-10 быстрее ODE-100 примерно в 3–5 раз, но на 20k-базе качество хуже; "
               "к 100k шагам SDE-10 a=0.3 почти догоняет ODE-100 (FID 15.8 против 11.2).")
    out.append("")
    out.append("![Sampler comparison](figures/" + FIG_CIFAR_SAMPLERS + ")")
    out.append("")
    out.append("![Base FM curve](figures/" + FIG_CIFAR_BASE + ")")
    out.append("")

    out.append("## 6. Выводы для презентации")
    out.append("")
    out.append("1. **Toy, MMD/Energy:** метрики не расходятся и остаются в диапазоне W₂ 0.20–0.34; "
               "на gmm8 W₂ улучшается с 0.384 до ~0.315–0.325. DRL сходится к reward hacking "
               "на всех 9 прогонах (W₂ 2.87–31.14), β>0 замедляет, но не устраняет проблему.")
    out.append("2. **CIFAR, только DRL:** β=0 даёт FID 48.5 (ODE) / 57.2 (SDE), β=static — "
               "26.2 / 28.6. Статический KL-якорь заметно стабильнее.")
    out.append("3. **Precision ↑, Recall ↓:** модель стала «острее», но потеряла покрытие — "
               "типичный reward hacking при росте награды и падении FID.")
    out.append("4. **Сэмплеры:** SDE-10 даёт большой выигрыш в скорости, но уступает ODE-100 по качеству; "
               "на базе 20k это разница заметнее, чем на 100k.")
    out.append("")
    out.append("Воспроизведение: `uv run python scripts/make_presentation.py` "
               "(опционально `--repo-root PATH --out-dir PATH`).")
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- entry point


def generate(repo_root: Path, out_dir: Path) -> list[Path]:
    """Generate every figure and the Markdown report; return written paths."""
    runs_dir = repo_root / "runs"
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    toy = load_toy(runs_dir / "toy_grpo_matrix")
    floor = load_toy_floor(runs_dir)
    train = load_cifar_train(runs_dir)
    fine = load_cifar_eval(runs_dir)
    base = load_base_eval(runs_dir)
    curve = load_jsonl(runs_dir / "fid_curve.jsonl")
    sampler_rows = load_jsonl(runs_dir / "sampler_cmp.jsonl")
    sampler_rows += [
        {**row, "sampler": "ode", "sde_a": None, "steps": 100}
        for row in curve
        if row["step"] in (20000, 100000)
    ]

    configure_style()
    plot_toy_dynamics(toy, floor, figures_dir, "w2", FIG_TOY_W2)
    plot_toy_dynamics(toy, floor, figures_dir, "mmd2", FIG_TOY_MMD2)
    plot_toy_final(toy, floor, figures_dir)
    plot_cifar_dynamics(train, figures_dir)
    plot_cifar_quality(base, fine, figures_dir)
    plot_cifar_samplers(sampler_rows, figures_dir)
    plot_cifar_base_curve(curve, figures_dir)

    report = out_dir / "README.md"
    report.write_text(
        build_report(toy, floor, train, fine, base, sampler_rows), encoding="utf-8"
    )
    return [report, *(figures_dir / name for name in FIGURES)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root containing runs/ (default: parent of scripts/)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: <repo-root>/runs/presentation)",
    )
    args = parser.parse_args()
    out_dir = args.out_dir or args.repo_root / "runs" / "presentation"
    paths = generate(args.repo_root.resolve(), out_dir.resolve())
    for path in paths:
        print(f"wrote {path.relative_to(out_dir.resolve()) if path.is_relative_to(out_dir.resolve()) else path}")


if __name__ == "__main__":
    main()
