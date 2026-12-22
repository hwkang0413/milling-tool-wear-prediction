#!/usr/bin/env python3
"""B1 개별 모델(per-model) VB trajectory 자료.

정책 plot_case_trajectories는 한 case 패널에 전 모델을 겹쳐 그려 개별 모델 추적이 어렵다.
여기서는 **모델마다 1개 figure**(case 그리드)를 만들어 각 모델의 예측 궤적을 단독으로 본다.
예측 trajectory 플롯 규칙: 보간(NON_OBSERVED) VB는 open marker/회색, 범례 "Interpolated VB".

사용:
  python scripts/analyze_b1_per_model_trajectories.py            # 기본: canonical B1_S1(4stat)
  python scripts/analyze_b1_per_model_trajectories.py --pred <predictions.csv> --tag <name>
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRED = ROOT / "experiments/executions/B1/S1/2026-06-23_114012_comparison_feature_based/metrics/predictions.csv"


def plot_one_model(agg: pd.DataFrame, model: str, out_dir: Path, ncol: int = 5):
    md = agg[agg["model"] == model]
    cases = sorted(md["case"].unique())
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.7 * nrow), squeeze=False)
    rmses = []
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = md[md["case"] == c].drop_duplicates("run").sort_values("run")
        runs = ct["run"].to_numpy()
        obs = ct["observed"].to_numpy(bool)
        vt = ct["vb_true"].to_numpy()
        vp = ct["vb_pred"].to_numpy()
        ax.plot(runs, vt, "k-", lw=1.3, zorder=3, label="VB true")
        ax.scatter(runs[obs], vt[obs], c="k", s=18, zorder=4)
        ax.scatter(runs[~obs], vt[~obs], facecolors="none", edgecolors="gray",
                   s=26, zorder=4, label="Interpolated VB")
        ax.plot(runs, vp, "-", color="#d62728", lw=1.4, alpha=0.9, zorder=2, label="VB pred")
        ax.scatter(runs[obs], vp[obs], c="#d62728", s=12, zorder=2)
        if obs.sum():
            rmse = float(np.sqrt(np.mean((vt[obs] - vp[obs]) ** 2)))
            rmses.append(rmse)
            ax.set_title(f"Case {c}  (RMSE {rmse:.3f})", fontsize=9)
        else:
            ax.set_title(f"Case {c}", fontsize=9)
        ax.tick_params(labelsize=8)
        if i % ncol == 0:
            ax.set_ylabel("VB [mm]", fontsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, -0.01))
    macro = np.mean(rmses) if rmses else float("nan")
    fig.suptitle(f"B1 — {model}  ·  per-case VB trajectory  (observed-VB RMSE mean={macro:.4f})",
                 fontsize=13, y=1.0)
    fig.tight_layout(rect=(0, 0.02, 1, 0.99))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"trajectory_{model}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(DEFAULT_PRED))
    ap.add_argument("--tag", default="B1_S1_4stat")
    args = ap.parse_args()

    df = pd.read_csv(args.pred)
    # seed 평균 예측 (model×case×run)
    agg = (df.groupby(["model", "case", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"),
                  observed=("observed", "first")))
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/analysis" / f"{ts}_b1_per_model_trajectories_{args.tag}"
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    models = sorted(agg["model"].unique())
    summary = []
    for m in models:
        macro = plot_one_model(agg, m, fig_dir)
        summary.append({"model": m, "macro_rmse_observed": macro})
        print(f"  {m:<14} macro-RMSE={macro:.4f}  → trajectory_{m}.png")
    sdf = pd.DataFrame(summary).sort_values("macro_rmse_observed")
    (out / "data").mkdir(exist_ok=True)
    sdf.to_csv(out / "data" / "per_model_macro_rmse.csv", index=False)
    (out / "README.md").write_text(
        f"# B1 per-model VB trajectory ({args.tag})\n\n"
        f"source predictions: `{args.pred}`\n\n"
        f"모델마다 1개 figure(15-case 그리드). VB true(검정, observed=채움/interpolated=open·회색) "
        f"vs seed-평균 예측(빨강). 각 패널 제목에 case observed-VB RMSE.\n\n"
        f"figures/trajectory_<model>.png — 모델 {len(models)}종\n"
        f"data/per_model_macro_rmse.csv — 모델별 case-평균 observed-VB RMSE\n", encoding="utf-8")
    print(f"\nOUT: {out}")


if __name__ == "__main__":
    main()
