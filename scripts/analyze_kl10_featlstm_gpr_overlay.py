#!/usr/bin/env python3
"""KL_1.0(best) vs FeatLSTM vs GPR — case별 VB trajectory 오버레이.

세 모델의 예측을 한 case 패널에 겹쳐 그려 비교. seed는 모델별 평균.
예측 trajectory 플롯 규칙: 보간(NON_OBSERVED) VB는 open marker/회색.
  - KL_1.0  : B5_S5 GatingNet+KL Prior best (leaderboard source)
  - FeatLSTM: B1_S1 canonical (4stat) best DL
  - GPR     : B1_S3 extended (run-independent baseline)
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
SOURCES = {
    "KL_1.0": ("experiments/executions/B5/S5/2026-06-24_165347_gating_with_lstm_prior/metrics/predictions_kl_1.0.csv", "kl_1.0", "#d62728"),
    "FeatLSTM": ("experiments/executions/B1/S1/2026-06-23_114012_comparison_feature_based/metrics/predictions.csv", "FeatLSTM", "#1f77b4"),
    "GPR": ("experiments/executions/B1/S3/2026-06-24_140431_extended_models/metrics/predictions.csv", "GPR", "#2ca02c"),
}


def load(path, model):
    d = pd.read_csv(ROOT / path)
    d = d[d["model"] == model]
    return (d.groupby(["case", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"),
                  observed=("observed", "first")))


def macro_rmse(g):
    rmses = []
    for _, c in g.groupby("case"):
        o = c[c["observed"]]
        if len(o):
            rmses.append(np.sqrt(np.mean((o["vb_true"] - o["vb_pred"]) ** 2)))
    return float(np.mean(rmses)) if rmses else float("nan")


def main():
    data = {name: load(p, m) for name, (p, m, _) in SOURCES.items()}
    colors = {name: c for name, (_, _, c) in SOURCES.items()}
    macros = {name: macro_rmse(g) for name, g in data.items()}

    ref = data["FeatLSTM"]
    cases = sorted(ref["case"].unique())
    ncol = 5
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 2.8 * nrow), squeeze=False)
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = ref[ref["case"] == c].sort_values("run")
        runs = ct["run"].to_numpy(); obs = ct["observed"].to_numpy(bool)
        vt = ct["vb_true"].to_numpy()
        ax.plot(runs, vt, "k-", lw=1.3, zorder=5, label="VB true")
        ax.scatter(runs[obs], vt[obs], c="k", s=16, zorder=6)
        ax.scatter(runs[~obs], vt[~obs], facecolors="none", edgecolors="gray",
                   s=24, zorder=6, label="Interpolated VB")
        for name, g in data.items():
            gc = g[g["case"] == c].sort_values("run")
            ax.plot(gc["run"], gc["vb_pred"], "-", color=colors[name], lw=1.4,
                    alpha=0.9, zorder=3, label=name)
        ax.set_title(f"Case {c}", fontsize=9)
        ax.tick_params(labelsize=8)
        if i % ncol == 0:
            ax.set_ylabel("VB [mm]", fontsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, -0.01))
    title = "  |  ".join(f"{n} {macros[n]:.4f}" for n in SOURCES)
    fig.suptitle(f"KL_1.0 vs FeatLSTM vs GPR — case-wise VB trajectory   (macro-RMSE: {title})",
                 fontsize=13, y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/analysis" / f"{ts}_kl10_vs_featlstm_gpr_overlay"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"kl10_vs_featlstm_gpr.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # per-case rmse table
    rows = []
    for c in cases:
        rec = {"case": c}
        for name, g in data.items():
            o = g[(g["case"] == c) & (g["observed"])]
            rec[f"rmse_{name}"] = float(np.sqrt(np.mean((o["vb_true"] - o["vb_pred"]) ** 2))) if len(o) else np.nan
        rows.append(rec)
    pd.DataFrame(rows).to_csv(out / "per_case_rmse.csv", index=False)
    print("macro-RMSE:", {k: round(v, 4) for k, v in macros.items()})
    print("OUT:", out)


if __name__ == "__main__":
    main()
