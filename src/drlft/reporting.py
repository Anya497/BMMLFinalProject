"""Shared helpers for building presentation bundles from experiment logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL artifact; return an empty list when the file is absent."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
