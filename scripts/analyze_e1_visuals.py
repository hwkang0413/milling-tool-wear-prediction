#!/usr/bin/env python3
"""E1 (Sequence Length Sensitivity) 시각화 2종.

(1) vb_trajectories — 3행×5열로 재구성, 범례를 하단 외부로 빼 제목 겹침 해결.
(2) history_length_trend — 이력 길이(N)에 따른 RMSE/R²/MAE 성능 추이.

E1 exec predictions.csv(+aggregate.csv)에서 계산. 출력은 E1 exec figures/에 갱신.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _artifacts import locv_metrics_from_predictions  # noqa: E402

EXEC = ROOT / "experiments/executions/E1/S1/2026-06-23_122740_sequence_length_sensitivity"
N_ORDER = ["N=1", "N=2", "N=3", "N=5", "N=10", "N=all"]


def plot_trajectories(df, out_dir):
    agg = (df.groupby(["model", "case", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"),
                  observed=("observed", "first")))
    models = [m for m in N_ORDER if m in agg["model"].unique()]
    cmap = plt.get_cmap("viridis")
    colors = {m: cmap(i / max(len(models) - 1, 1)) for i, m in enumerate(models)}
    cases = sorted(agg["case"].unique())
    ncol, nrow = 5, 3                       # 15 cases → 정확히 3×5
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 2.7 * nrow), squeeze=False)
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = agg[agg["case"] == c].drop_duplicates(["model", "run"])
        base = ct[ct["model"] == models[0]].sort_values("run")
        runs = base["run"].to_numpy(); obs = base["observed"].to_numpy(bool)
        vt = base["vb_true"].to_numpy()
        ax.plot(runs, vt, "k-", lw=1.4, zorder=6, label="VB true")
        ax.scatter(runs[obs], vt[obs], c="k", s=16, zorder=7)
        ax.scatter(runs[~obs], vt[~obs], facecolors="none", edgecolors="gray",
                   s=24, zorder=7, label="Interpolated VB")
        for m in models:
            mc = ct[ct["model"] == m].sort_values("run")
            ax.plot(mc["run"], mc["vb_pred"], "-", color=colors[m], lw=1.1, alpha=0.85, label=m)
        ax.set_title(f"Case {c}", fontsize=9)
        ax.tick_params(labelsize=8)
        if i % ncol == 0:
            ax.set_ylabel("VB [mm]", fontsize=8)
        if i // ncol == nrow - 1:
            ax.set_xlabel("run", fontsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    # 범례를 그리드 하단 외부에 배치 → 상단 제목과 겹치지 않음
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               fontsize=9, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("E1 Sequence Length Sensitivity — Case-wise VB Trajectory by N", fontsize=13, y=0.998)
    fig.tight_layout(rect=(0, 0.035, 1, 0.975))   # 하단 범례·상단 제목 공간 확보
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"vb_trajectories.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trend(df, agg_csv, out_dir):
    met = locv_metrics_from_predictions(df).set_index("model")
    agg = pd.read_csv(agg_csv).set_index("n_label")
    labels = [m for m in N_ORDER if m in met.index]
    x = np.arange(len(labels))
    rmse = [met.loc[m, "rmse_mean"] for m in labels]
    rstd = [agg.loc[m, "std"] if m in agg.index else 0.0 for m in labels]
    r2 = [met.loc[m, "r2_mean"] for m in labels]
    mae = [met.loc[m, "mae_mean"] for m in labels]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
    # 좌: RMSE ±std
    axL.errorbar(x, rmse, yerr=rstd, marker="o", lw=1.8, capsize=4, color="#d62728")
    for xi, v in zip(x, rmse):
        axL.annotate(f"{v:.4f}", (xi, v), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8)
    axL.axhline(0.095934, ls="--", color="gray", lw=1, alpha=0.7)
    axL.text(0.02, 0.095934, "  B1 FeatLSTM 0.0959", color="gray", fontsize=8, va="bottom")
    axL.set_xticks(x); axL.set_xticklabels(labels)
    axL.set_xlabel("history length N (# previous runs)"); axL.set_ylabel("observed-VB RMSE [mm]")
    axL.set_title("(1) RMSE vs history length  -  longer = monotonically better")
    axL.grid(alpha=0.3)
    # 우: R² / MAE
    axR.plot(x, r2, marker="s", lw=1.8, color="#1f77b4", label="R²")
    axR.set_ylabel("R²", color="#1f77b4"); axR.tick_params(axis="y", labelcolor="#1f77b4")
    axR.set_xticks(x); axR.set_xticklabels(labels); axR.set_xlabel("history length N")
    axR.grid(alpha=0.3)
    ax2 = axR.twinx()
    ax2.plot(x, mae, marker="^", lw=1.8, color="#2ca02c", label="MAE")
    ax2.set_ylabel("MAE [mm]", color="#2ca02c"); ax2.tick_params(axis="y", labelcolor="#2ca02c")
    axR.set_title("(2) R2 up / MAE down vs history length  (N=1 R2 undefined)")
    fig.suptitle("E1 — performance vs history length N  (N=all = full history)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"history_length_trend.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame({"N": labels, "rmse": rmse, "rmse_std": rstd, "r2": r2, "mae": mae})


def main():
    df = pd.read_csv(EXEC / "metrics/predictions.csv")
    figdir = EXEC / "figures"
    plot_trajectories(df, figdir)
    trend = plot_trend(df, EXEC / "metrics/aggregate.csv", figdir)
    trend.to_csv(EXEC / "metrics/history_length_trend.csv", index=False)
    print("updated:", figdir / "vb_trajectories.png", "(3x5, legend fixed)")
    print("created:", figdir / "history_length_trend.png")
    print(trend.to_string(index=False))


if __name__ == "__main__":
    main()
