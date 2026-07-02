"""Per-case, per-run 모델 예측 퍼짐(spread) 시각화 — I16 pool 16개 모델.

각 case의 각 run에서 16개 모델(seed-mean) 예측이 얼마나 흩어져 있는지를
min-max 밴드(전체 범위) + IQR 밴드(25~75%ile)로 보여준다. 실측 VB(관측/보간
구분)와 모델 평균 예측을 함께 그려 "퍼짐이 실측과의 괴리와 같이 커지는지"를
한눈에 판단할 수 있게 한다.

산출물:
  1) model_prediction_spread_grid.png/svg — case별 4x4 grid (run vs VB, spread band)
  2) case_spread_summary.png/svg — case별 평균 퍼짐(run-mean std) 요약 bar
  3) per_case_run_spread.csv — case, run, n_models, mean/std/min/p25/median/p75/max, vb_true, observed

Saved to: experiments/analysis/{ts}_model_prediction_spread_per_case/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _i16_pool_cache import load_pool_df  # noqa: E402

BAND_COLOR = "#2f6db3"


def compute_spread(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby(["model", "case", "run"], as_index=False).agg(
        vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"), observed=("observed", "first"))
    rows = []
    for (c, r), g in agg.groupby(["case", "run"]):
        preds = g["vb_pred"].to_numpy()
        rows.append({
            "case": c, "run": r, "n_models": len(preds),
            "vb_true": g["vb_true"].iloc[0], "observed": bool(g["observed"].iloc[0]),
            "mean_pred": float(np.mean(preds)), "std_pred": float(np.std(preds)),
            "min_pred": float(np.min(preds)), "p25_pred": float(np.percentile(preds, 25)),
            "median_pred": float(np.median(preds)), "p75_pred": float(np.percentile(preds, 75)),
            "max_pred": float(np.max(preds)),
        })
    return pd.DataFrame(rows).sort_values(["case", "run"])


def plot_grid(spread: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(spread["case"].unique())
    ncol = 4
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), squeeze=False)
    fig.suptitle(
        "Model Prediction Spread per Run — I16 Pool (16 models, seed-mean)\n"
        "shaded: min–max range (light) / IQR 25–75% (dark)  |  dashed: mean prediction",
        fontsize=13, fontweight="bold", y=1.01,
    )

    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        g = spread[spread["case"] == c].sort_values("run")
        runs = g["run"].to_numpy()
        obs = g["observed"].to_numpy(bool)

        ax.fill_between(runs, g["min_pred"], g["max_pred"], color=BAND_COLOR, alpha=0.15,
                        linewidth=0, label="Min–Max range")
        ax.fill_between(runs, g["p25_pred"], g["p75_pred"], color=BAND_COLOR, alpha=0.40,
                        linewidth=0, label="IQR (25–75%)")
        ax.plot(runs, g["mean_pred"], color=BAND_COLOR, lw=1.3, ls="--", zorder=5,
               label="Mean prediction")

        ax.plot(runs, g["vb_true"], color="black", lw=1.6, zorder=6)
        ax.scatter(runs[obs], g["vb_true"].to_numpy()[obs], color="black", s=20, zorder=7,
                  label="Observed VB")
        ax.scatter(runs[~obs], g["vb_true"].to_numpy()[~obs], facecolors="none",
                  edgecolors="gray", s=24, zorder=7, label="Interpolated VB")

        ax.set_title(f"Case {c}  (mean std={g['std_pred'].mean():.3f} mm)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Run", fontsize=8)
        ax.set_ylabel("VB (mm)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, ls=":", alpha=0.35)

    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
              ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    out_png = out_dir / "model_prediction_spread_grid.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def plot_summary(spread: pd.DataFrame, out_dir: Path) -> None:
    case_mean_std = spread.groupby("case")["std_pred"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([str(c) for c in case_mean_std.index], case_mean_std.to_numpy(),
                 color=BAND_COLOR, edgecolor="none")
    for b, v in zip(bars, case_mean_std.to_numpy()):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.3f}",
               ha="center", va="bottom", fontsize=8, color="#333333")
    ax.set_xlabel("Case", fontsize=10)
    ax.set_ylabel("Mean run-wise std of model predictions (mm)", fontsize=10)
    ax.set_title("Case-level Model Disagreement — mean(std across 16 models), averaged over runs",
                fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    out_png = out_dir / "case_spread_summary.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_model_prediction_spread_per_case"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_pool_df()
    spread = compute_spread(df)
    spread.to_csv(out_dir / "per_case_run_spread.csv", index=False)
    print(f"Saved: {out_dir / 'per_case_run_spread.csv'}")

    plot_grid(spread, out_dir)
    plot_summary(spread, out_dir)

    print(f"\nEXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
