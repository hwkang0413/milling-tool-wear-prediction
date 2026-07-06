#!/usr/bin/env python3
"""B5(ID-SWE) 앙상블 variant별 + overlay case-wise VB trajectory.

기존 execution의 metrics/predictions.csv(base5 + E0~E3, seed-평균)에서 사후 생성.
산출물 정책(2026-06-23)에 따라 E2뿐 아니라 E0/E1/E2/E3 전부와 겹친(overlay) 버전을 산출.

생성물(figures/):
  - trajectory_ensembles_overlay.{png,svg}  : case별 true + E0/E1/E2/E3 겹쳐 그림
  - trajectory_{E0_mean,E1_static_seq,E2_id_swe_mean,E3_id_swe_median}.{png,svg}
       : variant별 (variant + seq-mean(GRU+LSTM) + true)

사용:
  python scripts/plot_b5_ensemble_trajectories.py <execution_dir>
  (인자 생략 시 가장 최근 B5/S1 실행 사용)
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

VARIANTS = {
    "E0_mean": "E0_mean_pred",
    "E1_static_seq": "E1_static_seq_pred",
    "E2_id_swe_mean": "E2_id_swe_mean_pred",
    "E3_id_swe_median": "E3_id_swe_median_pred",
}
VCOLORS = {
    "E0_mean": "#6acc65", "E1_static_seq": "#ee854a",
    "E2_id_swe_mean": "#d65f5f", "E3_id_swe_median": "#956cb4",
}


def _grid(n, ncols=5):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    return fig, axes, nrows, ncols


def _true_lines(ax, d):
    runs = d["run"].to_numpy(int)
    is_obs = d["observed"].to_numpy(bool)
    y = d["y_true"].to_numpy(float)
    ax.plot(runs[is_obs], y[is_obs], "-", color="black", marker="o", markersize=4,
            linewidth=1.0, label="VB (observed)", zorder=5)
    if (~is_obs).any():
        ax.plot(runs[~is_obs], y[~is_obs], "o", mfc="none", mec="gray", markersize=5,
                linewidth=0, label="VB (interpolated)", zorder=5)


def plot_overlay(df, out_dir, title="B5 ID-SWE — Ensemble variants overlay"):
    cases = sorted(df["case"].unique())
    fig, axes, nrows, ncols = _grid(len(cases))
    for idx, c in enumerate(cases):
        ax = axes[idx // ncols][idx % ncols]
        d = df[df["case"] == c].sort_values("run")
        runs = d["run"].to_numpy(int)
        for vname, col in VARIANTS.items():
            ax.plot(runs, d[col], "-", color=VCOLORS[vname], linewidth=1.2,
                    marker="o", markersize=2.5, alpha=0.85, label=vname)
        _true_lines(ax, d)
        ax.set_title(f"Case {c}", fontsize=10)
        ax.set_xlabel("run", fontsize=8); ax.set_ylabel("VB", fontsize=8)
        ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)
    for idx in range(len(cases), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 6), fontsize=9, frameon=False)
    fig.suptitle(title, y=1.02, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "trajectory_ensembles_overlay.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "trajectory_ensembles_overlay.svg", bbox_inches="tight")
    plt.close(fig)


def plot_per_variant(df, out_dir, rmse_map=None):
    cases = sorted(df["case"].unique())
    has_seq = {"FeatGRU_pred", "FeatLSTM_pred"}.issubset(df.columns)
    for vname, col in VARIANTS.items():
        fig, axes, nrows, ncols = _grid(len(cases))
        for idx, c in enumerate(cases):
            ax = axes[idx // ncols][idx % ncols]
            d = df[df["case"] == c].sort_values("run")
            runs = d["run"].to_numpy(int)
            ax.plot(runs, d[col], "-", color=VCOLORS[vname], marker="o", markersize=4,
                    linewidth=1.4, label=vname, zorder=4)
            if has_seq:
                y_seq = 0.5 * (d["FeatGRU_pred"].to_numpy() + d["FeatLSTM_pred"].to_numpy())
                ax.plot(runs, y_seq, "--", color="#4878d0", linewidth=1.1,
                        label="seq mean (GRU+LSTM)")
            _true_lines(ax, d)
            ax.set_title(f"Case {c}", fontsize=10)
            ax.set_xlabel("run", fontsize=8); ax.set_ylabel("VB", fontsize=8)
            ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)
            if idx == 0:
                ax.legend(fontsize=6.5, loc="upper left")
        for idx in range(len(cases), nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")
        rmse_txt = f" — RMSE={rmse_map[vname]:.6f}" if rmse_map and vname in rmse_map else ""
        fig.suptitle(f"B5 ID-SWE — {vname}{rmse_txt}", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(out_dir / f"trajectory_{vname}.png", dpi=140, bbox_inches="tight")
        fig.savefig(out_dir / f"trajectory_{vname}.svg", bbox_inches="tight")
        plt.close(fig)


def generate(exec_dir: Path, rmse_map=None):
    pred = pd.read_csv(exec_dir / "metrics" / "predictions.csv")
    fig_dir = exec_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_overlay(pred, fig_dir)
    plot_per_variant(pred, fig_dir, rmse_map=rmse_map)
    return fig_dir


def main() -> int:
    if len(sys.argv) > 1:
        exec_dir = Path(sys.argv[1])
    else:
        cands = sorted((ROOT / "experiments" / "executions" / "B5" / "S1").glob("*/"))
        if not cands:
            print("B5/S1 실행을 찾을 수 없음"); return 1
        exec_dir = cands[-1]
    fig_dir = generate(exec_dir)
    print(f"생성됨: {fig_dir}/trajectory_ensembles_overlay.* + trajectory_E0~E3.*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
