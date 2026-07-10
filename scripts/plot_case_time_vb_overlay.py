#!/usr/bin/env python3
"""Plot per-case process_info.time trajectory overlaid with VB (dual axis).

Left axis: cumulative machining time (min). Right axis: VB (mm) -- observed
runs as solid black markers, interpolated/non-observed runs as open gray
markers per project convention.

Usage:
  venv312/bin/python scripts/plot_case_time_vb_overlay.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESS_INFO = ROOT / "datasets/nasa/process_info.csv"

EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1, 2), (1, 3), (1, 5), (1, 16), (2, 6), (8, 4), (11, 7), (11, 14), (11, 17),
    (12, 4), (12, 10), (13, 1), (13, 2), (14, 1), (14, 5), (15, 1), (16, 1), (16, 2), (16, 4),
}


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = d.groupby("case")["run"].transform("min")
    d.loc[(d["run"] == min_run) & d["VB"].isna(), "VB"] = 0.0
    d["VB"] = d.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside")
    )
    d = d.dropna(subset=["VB"]).reset_index(drop=True)
    mask = d.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return d[~mask].reset_index(drop=True)


def plot_grid(df: pd.DataFrame, out_path: Path) -> None:
    cases = sorted(df["case"].unique())
    ncols = 4
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.2 * nrows), squeeze=False)
    for idx, c in enumerate(cases):
        ax = axes[idx // ncols][idx % ncols]
        ax2 = ax.twinx()
        d = df[df["case"] == c].sort_values("run")
        runs = d["run"].to_numpy(int)
        is_obs = np.array([(c, r) not in NON_OBSERVED_RUNS for r in runs])

        l1, = ax.plot(runs, d["time"], "-o", color="#4878d0", markersize=4,
                       linewidth=1.3, label="time (min)")
        l2, = ax2.plot(runs[is_obs], d["VB"].to_numpy()[is_obs], "-o", color="black",
                        markersize=4, linewidth=1.2, label="VB (observed)")
        if (~is_obs).any():
            l3 = ax2.plot(runs[~is_obs], d["VB"].to_numpy()[~is_obs], "o", mfc="none",
                          mec="gray", markersize=5, linewidth=0, label="VB (interpolated)")[0]
        else:
            l3 = None

        doc, feed, mat = d["DOC"].iloc[0], d["feed"].iloc[0], d["material_name"].iloc[0]
        ax.set_title(f"Case {c}  (DOC={doc}, feed={feed}, {mat})", fontsize=8.5)
        ax.set_xlabel("run", fontsize=8)
        ax.set_ylabel("time (min)", fontsize=8, color="#4878d0")
        ax2.set_ylabel("VB (mm)", fontsize=8, color="black")
        ax.tick_params(labelsize=7, axis="both", colors="#4878d0")
        ax.tick_params(axis="x", colors="black")
        ax2.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            handles = [l1, l2] + ([l3] if l3 is not None else [])
            ax.legend(handles=handles, labels=[h.get_label() for h in handles],
                      fontsize=6.5, loc="upper left")
    for idx in range(len(cases), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle("Case-wise time vs VB overlay (dual axis)", fontsize=13)
    plt.tight_layout()
    fig.savefig(str(out_path) + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(str(out_path) + ".svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = ROOT / "experiments/analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_case_time_vb_overlay"
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(PROCESS_INFO)
    df = preprocess(raw)
    plot_grid(df, figures_dir / "time_vb_overlay_grid")

    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
