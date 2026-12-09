"""Build a compact FID-vs-iteration table/plot from ``scripts/eval_cifar_curve.sh`` output.

The curve file is a JSONL of ``eval_fm.py`` rows, one per checkpoint and sampler. This script
groups by sampler, sorts by checkpoint step, optionally adds a same-protocol base row from a
second JSONL, and writes ``report.md`` plus ``fid_curve.png``.

Example:
    uv run python scripts/make_eval_curve_report.py \
        --curve runs/cifar_drl_fix_test_eval/drl/beta0/eval_curve.jsonl \
        --base runs/cifar_drl_fix_test_eval/base_eval.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from drlft.reporting import configure_style, load_jsonl, save_figure  # noqa: E402

METRICS = (("fid", "FID", "lower"), ("fd_dino", "FD-DINO", "lower"))


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def pct_delta(value: float, reference: float) -> str:
    delta = 100.0 * (value - reference) / reference
    return f"{delta:+.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", type=Path, required=True, help="eval JSONL from eval_cifar_curve.sh")
    parser.add_argument("--base", type=Path, default=None, help="optional base eval JSONL")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <curve dir>/curve_report")
    parser.add_argument("--title", default="FID vs GRPO iteration")
    args = parser.parse_args()

    rows = [row for row in load_jsonl(args.curve) if "step" in row and "sampler" in row]
    if not rows:
        raise SystemExit(f"no eval rows with step/sampler in {args.curve}")

    out_dir = args.out_dir or (args.curve.parent / "curve_report")
    out_dir.mkdir(parents=True, exist_ok=True)

    base = {}
    if args.base is not None and args.base.exists():
        base = {row["sampler"]: row for row in load_jsonl(args.base) if "sampler" in row}
    elif args.base is not None:
        print(f"warning: base eval not found: {args.base}")

    by_sampler: dict[str, list[dict]] = {}
    for row in rows:
        by_sampler.setdefault(row["sampler"], []).append(row)
    for sampler_rows in by_sampler.values():
        sampler_rows.sort(key=lambda row: row["step"])

    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (key, label, _direction) in zip(axes, METRICS):
        for sampler, sampler_rows in by_sampler.items():
            xs = [row["step"] for row in sampler_rows]
            ys = [row[key] for row in sampler_rows]
            line = ax.plot(xs, ys, marker="o", label=sampler)[0]
            best = min(sampler_rows, key=lambda row: row[key])
            ax.annotate(f"best {best['step']}", (best["step"], best[key]),
                        textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7,
                        color=line.get_color())
            if sampler in base:
                ax.axhline(base[sampler][key], color=line.get_color(), linestyle="--", alpha=0.55,
                           label=f"{sampler} base")
        ax.set_title(label)
        ax.set_xlabel("GRPO iteration (EMA checkpoint)")
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    fig.suptitle(args.title)
    save_figure(fig, out_dir / "fid_curve.png")

    lines = [
        f"# {args.title}",
        "",
        "Lower is better for FID / FD-DINO. The dashed line is the base model evaluated with the",
        "same sampler and `n`.",
        "",
        "| sampler | step | FID | ΔFID vs base | FD-DINO | ΔFD-DINO vs base | precision | recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sampler in sorted(by_sampler):
        ref = base.get(sampler)
        for row in by_sampler[sampler]:
            fid_delta = pct_delta(row["fid"], ref["fid"]) if ref else "—"
            dino_delta = pct_delta(row["fd_dino"], ref["fd_dino"]) if ref else "—"
            lines.append(
                f"| {sampler} | {row['step']} | {fmt(row['fid'])} | {fid_delta} | "
                f"{fmt(row['fd_dino'])} | {dino_delta} | "
                f"{fmt(row.get('precision', float('nan')))} | {fmt(row.get('recall', float('nan')))} |"
            )
    lines += ["", "## Best checkpoint", ""]
    for sampler in sorted(by_sampler):
        sampler_rows = by_sampler[sampler]
        best = min(sampler_rows, key=lambda row: row["fid"])
        text = f"- `{sampler}`: best FID **{fmt(best['fid'])}** at step **{best['step']}**"
        if sampler in base:
            text += f" ({pct_delta(best['fid'], base[sampler]['fid'])} vs base)"
        lines.append(text)
    lines += ["", "![FID curve](fid_curve.png)", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_dir / 'report.md'}")
    print(f"wrote {out_dir / 'fid_curve.png'}")


if __name__ == "__main__":
    main()
