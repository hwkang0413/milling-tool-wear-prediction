#!/usr/bin/env python3
"""I19_S5 visualization: Case 11 raw vs PGA-corrected VB trajectory, all 11 models.

Small multiples (one panel per model): true VB, raw prediction (seed-mean), PGA
prediction (seed-mean). The physics model only kicks in beyond t* (run 20-23,
shaded) — everything before is identical raw==pga by construction (I19_S1 design).

Output: experiments/analysis/{timestamp}_i19_s5_case11_pga_trajectory/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SRC = ROOT / "experiments/executions/class_I/I19/S5/2026-07-10_210337_pga_case11_all_e7_models/metrics/case11_predictions_with_pga.csv"
MODEL_ORDER = [
    "FeatLSTM", "FeatGRU", "FeatTCN", "Factored_1layer",
    "Mo2023_RNN", "Mo2023_GRU", "Mo2023_LSTM", "Mo2023_CNN", "Mo2023_S_DNN",
    "KA-TCN", "ExtraTrees-LSTM",
]
COLOR_RAW = "#9c9c9c"
COLOR_PGA = "#2a78d6"
COLOR_TRUE = "#0b0b0b"


def main() -> None:
    df = pd.read_csv(SRC)
    agg = (df.groupby(["model", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"), vb_pred_raw=("vb_pred_raw", "mean"),
                  vb_pred_pga=("vb_pred_pga", "mean"), observed=("observed", "first"),
                  extrapolated=("extrapolated", "first")))

    ncol = 4
    nrow = -(-len(MODEL_ORDER) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    t_star_run = None
    for i, model in enumerate(MODEL_ORDER):
        ax = axes[i // ncol][i % ncol]
        g = agg[agg["model"] == model].sort_values("run")
        if g.empty:
            ax.set_visible(False)
            continue
        extrap_runs = g.loc[g["extrapolated"], "run"]
        if not extrap_runs.empty:
            ax.axvspan(extrap_runs.min() - 0.5, extrap_runs.max() + 0.5, color="#fde9d9", zorder=0)
        ax.plot(g["run"], g["vb_true"], color=COLOR_TRUE, lw=1.4, marker="o", ms=3, label="VB true", zorder=3)
        ax.plot(g["run"], g["vb_pred_raw"], color=COLOR_RAW, lw=1.3, ls="--", label="raw pred", zorder=2)
        ax.plot(g["run"], g["vb_pred_pga"], color=COLOR_PGA, lw=1.6, label="PGA-corrected", zorder=2)
        ax.set_title(model, fontsize=10)
        ax.set_xlabel("run"); ax.set_ylabel("VB")
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for j in range(len(MODEL_ORDER), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("I19_S5: Case 11 — raw vs PGA-corrected prediction (orange band = t* < time, PGA-active region)",
                 fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/analysis" / f"{ts}_i19_s5_case11_pga_trajectory"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "case11_pga_trajectory.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "case11_pga_trajectory.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_dir}")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
