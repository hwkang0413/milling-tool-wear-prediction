#!/usr/bin/env python3
"""B1 전 모델 trajectory overlay — DL / ML / All 3장.

B1_S1(8) + B1_S3(6) = 14 모델의 case별 VB 실측 vs 예측(seed-평균) trajectory를
한 그림에 overlay. 보간(non-observed) run은 open/회색. 3×5 격자.
Output: experiments/analysis/{ts}_b1_trajectory_overlays/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "experiments/executions/B1/S1/2026-06-23_114012_comparison_feature_based/metrics/predictions.csv"

DL = ["FeatureMLP", "FeatGRU", "FeatLSTM", "FeatTCN", "BNN"]
ML = ["CarryForward", "Ridge", "RandomForest", "XGBoost", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR"]
ALL = DL + ML
# 14색 뚜렷한 분리(tab10 10 + Dark2 4), 모델별 고정 — 그룹 간 색 일관
_PALETTE = [plt.cm.tab10(i) for i in range(10)] + [plt.cm.Dark2(i) for i in range(4)]
COLOR = {m: _PALETTE[i] for i, m in enumerate(ALL)}


def overlay(agg, models, title, path):
    cases = sorted(agg["case"].unique())
    ncol, nrow = 5, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = agg[agg["case"] == c].drop_duplicates(["model", "run"])
        truth = ct.drop_duplicates("run").sort_values("run")
        runs, obs = truth["run"].to_numpy(), truth["observed"].to_numpy(bool)
        vt = truth["vb_true"].to_numpy()
        ax.plot(runs, vt, "k-", lw=1.4, zorder=5, label="VB true")
        ax.scatter(runs[obs], vt[obs], c="k", s=18, zorder=6)
        ax.scatter(runs[~obs], vt[~obs], facecolors="none", edgecolors="gray", s=26, zorder=6,
                   label="Interpolated VB")
        for m in models:
            sm = ct[ct["model"] == m].sort_values("run")
            if not sm.empty:
                ax.plot(sm["run"], sm["vb_pred"], lw=1.1, alpha=0.8, color=COLOR[m], label=m)
        ax.set_title(f"Case {c}", fontsize=9)
        ax.set_xlabel("run"); ax.set_ylabel("VB"); ax.tick_params(labelsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(labels), 8), fontsize=8, frameon=False)
    fig.suptitle(title, y=0.99, fontsize=13)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print("saved", path.with_suffix(".png"))


def main():
    s3 = sorted((ROOT / "experiments/executions/B1/S3").glob("*_extended_models/metrics/predictions.csv"))[-1]
    df = pd.concat([pd.read_csv(S1), pd.read_csv(s3)], ignore_index=True)
    agg = (df.groupby(["model", "case", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"),
                  observed=("observed", "first")))
    out = ROOT / "experiments" / "analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_b1_trajectory_overlays"
    out.mkdir(parents=True, exist_ok=True)
    overlay(agg, DL, "B1 — DL models overlay (FeatureMLP/GRU/LSTM/TCN/BNN)", out / "dl_overlay")
    overlay(agg, ML, "B1 — ML models overlay (Naive/Ridge/RF/XGB/SVR/Lasso/ElasticNet/PLSR/GPR)", out / "ml_overlay")
    overlay(agg, ALL, "B1 — All 14 models overlay", out / "all_overlay")
    print("→", out)


if __name__ == "__main__":
    main()
