#!/usr/bin/env python3
"""I19_S5 zoom-in: Case 11 extrapolation region (run 17-23) only, 1x4 panels:
FeatLSTM, FeatGRU, XGBoost, FeatTCN. Each panel overlays [raw pred, PGA-corrected, VB true].

XGBoost wasn't in the original 11-model E7 PGA run (I19_S5) — it's added here by
applying the same post-hoc PGA (I19_S1's fit_analytical_model/apply_pga, train
14-case fit, leakage-safe) to its official B1_S12 LOCV-15 prediction (3-stat+C7R8,
1-seed, deterministic model per A8).

Output: experiments/analysis/{timestamp}_i19_s5_case11_zoom_4model/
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

from run_I5_S2_noise_aug_all_b1_3stat import CASE_SCOPE  # noqa: E402
from run_I19_S1_physics_guided_adjustment import fit_analytical_model, apply_pga  # noqa: E402

CASE11 = 11
ZOOM_RUN_MIN = 17
I19_S5_PREDS = (
    ROOT / "experiments/executions/class_I/I19/S5/2026-07-10_210337_pga_case11_all_e7_models"
    "/metrics/case11_predictions_with_pga.csv"
)
B1_S12_PREDS = (
    ROOT / "experiments/executions/class_B/B1/S12/2026-07-06_161520_all16_3stat_official_baseline"
    "/metrics/predictions.csv"
)
PANELS = ["FeatLSTM", "FeatGRU", "XGBoost", "FeatTCN"]
COLOR_RAW = "#9c9c9c"
COLOR_PGA = "#2a78d6"
COLOR_TRUE = "#0b0b0b"


def add_xgboost_pga(process_df: pd.DataFrame) -> pd.DataFrame:
    train_ids = [c for c in CASE_SCOPE if c != CASE11]
    coef, _, _ = fit_analytical_model(train_ids, process_df)
    t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
    xgb = pd.read_csv(B1_S12_PREDS)
    xgb = xgb[(xgb["model"] == "XGBoost") & (xgb["case"] == CASE11)].copy()
    adj = apply_pga(xgb, process_df, coef, t_star)
    return adj.rename(columns={"vb_pred": "vb_pred_raw"})


def main() -> None:
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()

    existing = pd.read_csv(I19_S5_PREDS)
    xgb_adj = add_xgboost_pga(process_df)
    combined = pd.concat([existing, xgb_adj], ignore_index=True)

    agg = (combined.groupby(["model", "run"], as_index=False)
                   .agg(vb_true=("vb_true", "first"), vb_pred_raw=("vb_pred_raw", "mean"),
                        vb_pred_pga=("vb_pred_pga", "mean"), extrapolated=("extrapolated", "first")))
    agg = agg[agg["run"] >= ZOOM_RUN_MIN]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=False)
    for ax, model in zip(axes, PANELS):
        g = agg[agg["model"] == model].sort_values("run")
        extrap_runs = g.loc[g["extrapolated"], "run"]
        if not extrap_runs.empty:
            ax.axvspan(extrap_runs.min() - 0.5, extrap_runs.max() + 0.5, color="#fde9d9", zorder=0)
        ax.plot(g["run"], g["vb_pred_raw"], color=COLOR_RAW, lw=1.8, ls="--", marker="s", ms=5,
                label="raw pred", zorder=2)
        ax.plot(g["run"], g["vb_pred_pga"], color=COLOR_PGA, lw=2.0, marker="D", ms=5,
                label="PGA-corrected", zorder=2)
        ax.plot(g["run"], g["vb_true"], color=COLOR_TRUE, lw=2.0, marker="o", ms=6,
                label="VB true", zorder=3)
        ax.set_title(model, fontsize=12)
        ax.set_xlabel("run")
        ax.set_xticks(g["run"].astype(int))
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    axes[0].set_ylabel("VB")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3,
               fontsize=10, frameon=False)
    fig.suptitle(f"Case 11 extrapolation zoom (run {ZOOM_RUN_MIN}-23) — orange band = PGA-active region (t > t*)",
                 fontsize=12, y=1.04)
    fig.tight_layout()

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/analysis" / f"{ts}_i19_s5_case11_zoom_4model"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "case11_zoom_4model.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "case11_zoom_4model.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_dir}")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
