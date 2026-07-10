#!/usr/bin/env python3
"""Plot per-case process_info.time trajectory (cumulative machining time vs run).

Usage:
  venv312/bin/python scripts/plot_case_time_trajectory.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESS_INFO = ROOT / "datasets/nasa/process_info.csv"


def plot_grid(df: pd.DataFrame, out_path: Path) -> None:
    cases = sorted(df["case"].unique())
    ncols = 4
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for idx, c in enumerate(cases):
        ax = axes[idx // ncols][idx % ncols]
        d = df[df["case"] == c].sort_values("run")
        ax.plot(d["run"], d["time"], "-o", color="#4878d0", markersize=4, linewidth=1.3)
        doc, feed, mat = d["DOC"].iloc[0], d["feed"].iloc[0], d["material_name"].iloc[0]
        ax.set_title(f"Case {c}  (DOC={doc}, feed={feed}, {mat})", fontsize=8.5)
        ax.set_xlabel("run", fontsize=8)
        ax.set_ylabel("time (min)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
    for idx in range(len(cases), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle("Case-wise process_info.time trajectory (cumulative machining time vs run)", fontsize=13)
    plt.tight_layout()
    fig.savefig(str(out_path) + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(str(out_path) + ".svg", bbox_inches="tight")
    plt.close(fig)


def plot_overlay(df: pd.DataFrame, out_path: Path) -> None:
    cases = sorted(df["case"].unique())
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = cm.viridis(np.linspace(0, 1, len(cases)))
    for c, col in zip(cases, colors):
        d = df[df["case"] == c].sort_values("run")
        ax.plot(d["run"], d["time"], "-o", color=col, markersize=3, linewidth=1.2, label=f"Case {c}")
    ax.set_xlabel("run")
    ax.set_ylabel("time (min, cumulative)")
    ax.set_title("Case-wise process_info.time trajectory (overlay)")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(str(out_path) + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(str(out_path) + ".svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = ROOT / "experiments/analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_case_time_trajectory"
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESS_INFO)
    plot_grid(df, figures_dir / "time_trajectory_grid")
    plot_overlay(df, figures_dir / "time_trajectory_overlay")

    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
