#!/usr/bin/env python3
"""E1_S2 causal-window sensitivity — history length(N)별 성능 추이 (FeatGRU + FeatLSTM)."""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXEC = Path(sorted(glob.glob(str(ROOT / "experiments/executions/E1/S2/2026-*causal_window_sensitivity")))[-1])
N_ORDER = ["N=1", "N=2", "N=3", "N=5", "N=10", "N=all"]
ANCHOR = {"FeatGRU": 0.103496, "FeatLSTM": 0.095934}   # B1_S1 seq-to-seq 전체이력
COLOR = {"FeatGRU": "#4878d0", "FeatLSTM": "#ee854a"}


def main():
    met = pd.read_csv(EXEC / "metrics/metrics_rmse_r2_mae.csv")
    met[["cell", "n"]] = met["model"].str.split("::", expand=True)
    x = np.arange(len(N_ORDER))
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.2))
    for cell in ["FeatGRU", "FeatLSTM"]:
        sub = met[met["cell"] == cell].set_index("n").loc[N_ORDER]
        axL.errorbar(x, sub["rmse_mean"], yerr=sub["rmse_std"], marker="o", lw=1.8,
                     capsize=4, color=COLOR[cell], label=f"{cell} (S2 causal-window)")
        axL.axhline(ANCHOR[cell], ls="--", lw=1, color=COLOR[cell], alpha=0.6)
        axR.plot(x, sub["r2_mean"], marker="s", lw=1.8, color=COLOR[cell], label=cell)
    axL.text(0.02, ANCHOR["FeatLSTM"], "  B1 seq2seq FeatLSTM 0.0959", color=COLOR["FeatLSTM"],
             fontsize=8, va="top")
    axL.text(0.02, ANCHOR["FeatGRU"], "  B1 seq2seq FeatGRU 0.1035", color=COLOR["FeatGRU"],
             fontsize=8, va="bottom")
    axL.set_xticks(x); axL.set_xticklabels(N_ORDER)
    axL.set_xlabel("causal window length N (current run + previous, ending at T)")
    axL.set_ylabel("observed-VB RMSE [mm]")
    axL.set_title("(1) RMSE vs causal window N  -  eval set fixed (all observed runs)")
    axL.legend(fontsize=9); axL.grid(alpha=0.3)
    axR.axhline(0, color="gray", lw=0.8, ls=":")
    axR.set_xticks(x); axR.set_xticklabels(N_ORDER); axR.set_xlabel("causal window length N")
    axR.set_ylabel("R²"); axR.set_title("(2) R² vs causal window N")
    axR.legend(fontsize=9); axR.grid(alpha=0.3)
    fig.suptitle("E1_S2 — performance vs causal window length  (predict run T from last N runs incl. T)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(EXEC / "figures" / f"causal_window_trend.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("created:", EXEC / "figures/causal_window_trend.png")
    print(met[["cell", "n", "rmse_mean", "rmse_std", "r2_mean", "mae_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
