"""공유 산출물 헬퍼 — 산출물 정책(2026-06-23).

모든 실험 스크립트는 RMSE '집계'만 저장하지 말고, 사후 분석이 가능하도록:
  (1) 모델별 per-run **test 예측을 집계 전에 기록** → metrics/predictions.csv
  (2) **case별 VB 실측 vs 예측 trajectory** → figures/vb_trajectories.{png,svg}
를 반드시 산출한다. 보간(NON_OBSERVED) run은 open marker/회색으로 시각 구분한다.

사용:
    rows = []
    collect(rows, "FeatLSTM", seed, case, runs, vb_true, vb_pred, NON_OBSERVED_RUNS)
    df = save_predictions(rows, out_dir / "metrics")
    plot_case_trajectories(df, out_dir / "figures", title="B1_S1")
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def collect(rows, model, seed, case, runs, vb_true, vb_pred, non_observed):
    """모델 1개·seed 1개·test case 1개의 전체 run 예측을 rows에 누적(집계 전 raw)."""
    runs = np.asarray(runs).astype(int)
    vb_true = np.asarray(vb_true, dtype=float)
    vb_pred = np.asarray(vb_pred, dtype=float)
    for r, t, p in zip(runs, vb_true, vb_pred):
        rows.append({
            "model": model, "seed": int(seed), "case": int(case), "run": int(r),
            "vb_true": float(t), "vb_pred": float(p),
            "observed": (int(case), int(r)) not in non_observed,
        })


def save_predictions(rows, out_dir):
    """raw 예측을 predictions.csv로 저장하고 DataFrame 반환."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "predictions.csv", index=False)
    return df


def plot_case_trajectories(df, out_dir, title="", models=None, ncol=4):
    """case별 VB 실측 vs 예측(모델별 seed-평균) trajectory. 보간 run은 open/회색."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = (df.groupby(["model", "case", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"),
                  vb_pred=("vb_pred", "mean"),
                  observed=("observed", "first")))
    cases = sorted(agg["case"].unique())
    models = models or sorted(agg["model"].unique())
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = (agg[agg["case"] == c].drop_duplicates("run").sort_values("run"))
        runs = ct["run"].to_numpy()
        obs = ct["observed"].to_numpy(bool)
        ax.plot(runs, ct["vb_true"], "k-", lw=1.3, zorder=3, label="VB true")
        ax.scatter(runs[obs], ct["vb_true"].to_numpy()[obs], c="k", s=18, zorder=4)
        ax.scatter(runs[~obs], ct["vb_true"].to_numpy()[~obs], facecolors="none",
                   edgecolors="gray", s=24, zorder=4, label="Interpolated VB")
        for m in models:
            sm = agg[(agg["case"] == c) & (agg["model"] == m)].sort_values("run")
            if not sm.empty:
                ax.plot(sm["run"], sm["vb_pred"], lw=1.0, alpha=0.75, label=m)
        ax.set_title(f"Case {c}", fontsize=9)
        ax.set_xlabel("run"); ax.set_ylabel("VB")
        ax.tick_params(labelsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               ncol=min(len(labels), 6), fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "vb_trajectories.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "vb_trajectories.svg", bbox_inches="tight")
    plt.close(fig)
