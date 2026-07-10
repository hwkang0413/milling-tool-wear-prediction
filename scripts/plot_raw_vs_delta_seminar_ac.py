#!/usr/bin/env python3
"""Create seminar-ready AC-only raw/delta feature trajectory figures.

Input is the existing raw-vs-delta analysis CSV. The figure variant keeps only
AC rms/std/absmax, uses a 1x3 layout, removes titles, keeps x-axis labels, and
highlights two cases while rendering all others in gray.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANALYSIS_DIR = ROOT / "experiments/analysis/2026-06-25_110417_raw_vs_delta_feature"
STATS = ["rms", "std", "absmax"]
HIGHLIGHT_COLORS = {11: "#1f77b4", 16: "#d62728"}


def choose_highlight_cases(df: pd.DataFrame) -> tuple[int, int]:
    """Pick two cases that show the largest first-run AC-rms baseline contrast."""
    first = df.sort_values(["case", "run"]).groupby("case", as_index=False).first()
    col = "raw__AC·rms"
    low = int(first.loc[first[col].idxmin(), "case"])
    high = int(first.loc[first[col].idxmax(), "case"])
    return low, high


def plot_kind(df: pd.DataFrame, kind: str, out_dir: Path, highlight_cases: tuple[int, int]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.1), sharex=True)
    cases = sorted(int(c) for c in df["case"].unique())
    highlight = set(highlight_cases)

    for ax, stat in zip(axes, STATS):
        col = f"{kind}__AC·{stat}"

        for case_id in cases:
            if case_id in highlight:
                continue
            g = df[df["case"] == case_id].sort_values("run")
            ax.plot(g["progress"], g[col], color="#b8b8b8", lw=0.9, alpha=0.42, zorder=1)

        for case_id in highlight_cases:
            g = df[df["case"] == case_id].sort_values("run")
            ax.plot(
                g["progress"],
                g[col],
                color=HIGHLIGHT_COLORS.get(case_id, "black"),
                lw=2.2,
                alpha=0.98,
                zorder=3,
                label=f"Case {case_id}",
            )

        if kind == "delta":
            ax.axhline(0.0, color="#333333", lw=0.8, ls="--", alpha=0.6, zorder=0)
        ax.set_xlabel("run progress (0 to 1)", fontsize=10)
        ax.set_ylabel(f"AC {stat} ({kind})", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.grid(True, axis="y", alpha=0.22, lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.035),
               ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out_dir / f"seminar_ac_{kind}_trajectory.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    analysis_dir = DEFAULT_ANALYSIS_DIR
    data_path = analysis_dir / "data/raw_delta_features_long.csv"
    out_dir = analysis_dir / "figures"
    df = pd.read_csv(data_path)

    highlight_cases = choose_highlight_cases(df)
    selected = pd.DataFrame(
        [
            {
                "case": c,
                "selection": "lowest_first_run_AC_rms" if i == 0 else "highest_first_run_AC_rms",
                "first_run_AC_rms": float(
                    df[df["case"] == c].sort_values("run")["raw__AC·rms"].iloc[0]
                ),
            }
            for i, c in enumerate(highlight_cases)
        ]
    )
    selected.to_csv(analysis_dir / "data/seminar_ac_highlight_cases.csv", index=False)

    plot_kind(df, "raw", out_dir, highlight_cases)
    plot_kind(df, "delta", out_dir, highlight_cases)
    print(f"analysis_dir={analysis_dir}")
    print(f"highlight_cases={highlight_cases}")
    print(f"saved={out_dir / 'seminar_ac_raw_trajectory.png'}")
    print(f"saved={out_dir / 'seminar_ac_delta_trajectory.png'}")


if __name__ == "__main__":
    main()
