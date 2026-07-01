#!/usr/bin/env python3
"""전 모델 종류(앙상블 제외)의 all-time best 예측 궤적 overlay.

각 base 모델 계열(FeatLSTM/FeatGRU/FeatTCN/FeatureMLP/BNN/ReprGRU/ReprLSTM/WDCNN/
Ridge/RandomForest/XGBoost/SVR/Lasso/ElasticNet/PLSR/GPR/CarryForward)에 대해,
지금까지의 모든 실험(class_B+class_I+class_E, 표준 4-stat·15-case·비-look-ahead)
predictions.csv를 스캔해 RMSE가 가장 낮은 실행을 찾아 case별로 overlay한다.

앙상블/게이팅/스태킹/오라클(B5, B6, I6, I10, I11, I12)은 제외 — "모델 종류"가 아니라
여러 모델의 조합이므로. B1_S2(case1 제외 14-case 평가)와 *_nstat3(3-stat 변형, 정책 외)도
비교 기준이 다르거나 정책 미준수라 제외. I14_S2/I15_S1/S2(Case1 mono 제외, look-ahead
bias로 정정됨, feedback_no_test_informed_locv_exceptions 참고)도 제외 — honest 버전
(I14_S3/I15_S3/S4)만 사용.

Output: experiments/analysis/{ts}_all_models_best_overlay/
  all_overlay.{png,svg}, dl_overlay.{png,svg}, ml_overlay.{png,svg}
"""
from __future__ import annotations

import glob
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_SUBSTR = [
    "/B5/", "/B6/", "/I6/", "/I10/", "/I11/", "/I12/",  # 앙상블/게이팅/스태킹/오라클
    "smoke",
    "nstat3",  # 정책 외 3-stat 변형
    "/B1/S2/",  # case1 제외 14-case 평가(비교 기준 상이)
    "I14/S2/2026-07-01_101109_monoreg_featgru",       # look-ahead bias (정정됨)
    "I15/S1/2026-07-01_103236", "I15/S2/2026-07-01_103621",  # look-ahead bias (정정됨)
    "predictions_with_uncertainty", "predictions_kl_",
]

FAMILIES = ["FeatureMLP", "FeatLSTM", "FeatGRU", "FeatTCN", "BNN",
            "CarryForward", "RandomForest", "XGBoost", "Ridge", "Lasso",
            "ElasticNet", "PLSR", "GPR", "SVR",
            "WDCNN", "ReprGRU", "ReprLSTM", "ReprTCN"]
FAMILIES_BY_LEN = sorted(FAMILIES, key=len, reverse=True)

DL_FAMILIES = ["FeatureMLP", "BNN", "FeatLSTM", "FeatGRU", "FeatTCN", "WDCNN", "ReprGRU", "ReprLSTM"]
ML_FAMILIES = ["CarryForward", "Ridge", "RandomForest", "XGBoost", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR"]

_PALETTE = [plt.cm.tab20(i) for i in range(20)]


def family_of(model: str) -> str | None:
    for f in FAMILIES_BY_LEN:
        if model.startswith(f):
            return f
    return None


def locv_rmse(df: pd.DataFrame, model: str) -> tuple[float | None, int]:
    sub = df[(df["model"] == model) & (df["observed"])]
    if sub.empty:
        return None, 0
    pc = (sub.groupby(["case", "seed"])
             .apply(lambda g: np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"])))
             .reset_index(name="rmse"))
    return float(pc.groupby("seed")["rmse"].mean().mean()), sub["case"].nunique()


def find_best_per_family() -> pd.DataFrame:
    files = (glob.glob(str(ROOT / "experiments/executions/class_B/**/predictions*.csv"), recursive=True) +
             glob.glob(str(ROOT / "experiments/executions/class_I/**/predictions*.csv"), recursive=True) +
             glob.glob(str(ROOT / "experiments/executions/class_E/**/predictions*.csv"), recursive=True))
    files = [f for f in files if not any(s in f for s in EXCLUDE_SUBSTR)]

    rows = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if "model" not in df.columns or "observed" not in df.columns:
            continue
        for m in df["model"].unique():
            rmse, ncases = locv_rmse(df, m)
            if rmse is None or ncases != 15:
                continue
            fam = family_of(m)
            if fam is None:
                continue
            rows.append({"family": fam, "model": m, "rmse": rmse, "file": f})

    rdf = pd.DataFrame(rows)
    return rdf.loc[rdf.groupby("family")["rmse"].idxmin()].sort_values("rmse").reset_index(drop=True)


def load_stage(path: str, model_val: str, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    sub = df[df["model"] == model_val].copy()
    agg = (sub.groupby(["case", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"),
                  observed=("observed", "first")))
    agg["stage"] = label
    return agg


def overlay(best: pd.DataFrame, title: str, path: Path) -> None:
    labels = [f"{row.family} ({row.rmse:.4f})" for row in best.itertuples()]
    frames = [load_stage(row.file, row.model, lab)
              for row, lab in zip(best.itertuples(), labels)]
    truth_src = max(frames, key=len)
    data = pd.concat(frames, ignore_index=True)

    cases = sorted(truth_src["case"].unique())
    ncol, nrow = 5, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    color = {lab: _PALETTE[i % 20] for i, lab in enumerate(labels)}
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        truth = truth_src[truth_src["case"] == c].sort_values("run")
        runs, obs = truth["run"].to_numpy(), truth["observed"].to_numpy(bool)
        vt = truth["vb_true"].to_numpy()
        ax.plot(runs, vt, "k-", lw=1.6, zorder=5, label="VB true")
        ax.scatter(runs[obs], vt[obs], c="k", s=18, zorder=6)
        ax.scatter(runs[~obs], vt[~obs], facecolors="none", edgecolors="gray", s=26, zorder=6,
                   label="Interpolated VB")
        for lab in labels:
            sc = data[(data["case"] == c) & (data["stage"] == lab)].sort_values("run")
            if not sc.empty:
                ax.plot(sc["run"], sc["vb_pred"], lw=1.1, alpha=0.85, color=color[lab], label=lab)
        ax.set_title(f"Case {c}", fontsize=9)
        ax.set_xlabel("run"); ax.set_ylabel("VB"); ax.tick_params(labelsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(labels_), 6), fontsize=7.5, frameon=False)
    fig.suptitle(title, y=0.995, fontsize=13)
    fig.tight_layout(rect=[0, 0.10, 1, 0.97])
    fig.savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print("saved", path.with_suffix(".png"))


def main() -> None:
    best = find_best_per_family()
    print(best[["family", "model", "rmse", "file"]].to_string(index=False))

    out = ROOT / "experiments" / "analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_all_models_best_overlay"
    out.mkdir(parents=True, exist_ok=True)
    best.to_csv(out / "best_per_family.csv", index=False)

    overlay(best, "All model families — all-time best (ensembles excluded)", out / "all_overlay")
    overlay(best[best["family"].isin(DL_FAMILIES)],
            "DL model families — all-time best", out / "dl_overlay")
    overlay(best[best["family"].isin(ML_FAMILIES)],
            "ML/statistical model families — all-time best", out / "ml_overlay")
    print("->", out)


if __name__ == "__main__":
    main()
