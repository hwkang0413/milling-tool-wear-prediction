"""Case 1 — I16 pool 모델 예측의 run별 단조 위반 카운트.

규칙(사용자 정의): 위반 = VB_pred[t] - VB_pred[t-1] < 0  (엄격, 임계값 없음)
대상: I16 앙상블 pool 16개 모델의 seed-mean 예측, run 2 ~ 마지막 run.

3단 구성(공유 x축, run):
  1) 실측 VB trajectory (관측=채운 점 / 보간=빈 점)
  2) 모델 × run 위반 binary matrix
  3) run별 위반 모델 수 bar (막대 위 직접 라벨)

Saved to: experiments/analysis/{ts}_case1_monotonicity_violations/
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
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _i16_pool_cache import load_pool_df  # noqa: E402

CASE_ID = 1
MODEL_ORDER = [
    "FeatLSTM", "FeatGRU", "FeatTCN",
    "ReprGRU", "ReprLSTM", "WDCNN",
    "BNN", "XGBoost", "SVR", "RandomForest", "GPR",
    "ElasticNet", "Lasso", "Ridge", "FeatureMLP", "PLSR",
]
FAMILY_BOUNDARIES = [3, 6]


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_case1_monotonicity_violations"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_pool_df()
    g = df[df["case"] == CASE_ID].groupby(["model", "run"], as_index=False).agg(
        vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"), observed=("observed", "first"))
    piv = g.pivot(index="run", columns="model", values="vb_pred").sort_index()[MODEL_ORDER]
    truth = g[g["model"] == MODEL_ORDER[0]].set_index("run").sort_index()

    runs = piv.index.to_numpy()               # 1..17
    trans_runs = runs[1:]                      # 전이의 도착 run t (2..17)
    delta = piv.diff().iloc[1:]                # [n_trans, 16]
    viol = (delta < 0).astype(int)             # 사용자 규칙: 엄격히 < 0
    counts = viol.sum(axis=1)

    counts_df = pd.DataFrame({
        "run_t": trans_runs,
        "n_violating_models": counts.to_numpy(),
        "violating_models": [", ".join(viol.columns[viol.loc[r] == 1]) for r in viol.index],
    })
    counts_df.to_csv(out_dir / "case1_violation_counts.csv", index=False)

    fig, axes = plt.subplots(
        3, 1, figsize=(12.5, 12.5), sharex=True,
        gridspec_kw={"height_ratios": [1.1, 2.4, 1.1], "hspace": 0.12})
    fig.suptitle(
        f"Case {CASE_ID} — Prediction Monotonicity Violations (I16 pool, seed-mean)\n"
        "rule: VB_pred[t] − VB_pred[t−1] < 0",
        fontsize=13, fontweight="bold", y=0.975)

    # 1) 실측 VB
    ax = axes[0]
    obs_mask = truth["observed"].to_numpy(bool)
    ax.plot(runs, truth["vb_true"], color="black", lw=1.6, zorder=3)
    ax.scatter(runs[obs_mask], truth["vb_true"][obs_mask], color="black", s=26, zorder=4,
               label="Observed VB")
    ax.scatter(runs[~obs_mask], truth["vb_true"][~obs_mask], facecolors="none",
               edgecolors="gray", s=32, zorder=4, label="Interpolated VB")
    tv = truth["vb_true"].to_numpy()
    for i in range(1, len(runs)):
        if obs_mask[i] and obs_mask[i - 1] and tv[i] < tv[i - 1]:
            ax.axvspan(runs[i] - 0.5, runs[i] + 0.5, color="#e8a33d", alpha=0.25, zorder=1)
    ax.axvspan(np.nan, np.nan, color="#e8a33d", alpha=0.25, label="True VB decrease")
    ax.set_ylabel("VB (mm)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax.grid(True, ls=":", alpha=0.35)
    ax.tick_params(labelsize=8)

    # 2) 위반 matrix (모델 × run)
    ax = axes[1]
    mat = viol.to_numpy().T                    # [16 models, n_trans]
    ax.imshow(mat, cmap=matplotlib.colors.ListedColormap(["#f4f6f8", "#2f6db3"]),
              aspect="auto", extent=[trans_runs[0] - 0.5, trans_runs[-1] + 0.5, len(MODEL_ORDER) - 0.5, -0.5])
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER, fontsize=8)
    for b in FAMILY_BOUNDARIES:
        ax.axhline(b - 0.5, color="white", lw=2.0)
    ax.set_ylabel("Model (violation = filled)", fontsize=9)
    ax.tick_params(length=0, labelsize=8)

    # 3) run별 위반 모델 수
    ax = axes[2]
    bars = ax.bar(trans_runs, counts, width=0.72, color="#2f6db3", edgecolor="none")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, str(int(c)),
                ha="center", va="bottom", fontsize=8, color="#333333")
    ax.set_ylim(0, max(int(counts.max()) + 2, 6))
    ax.set_ylabel("# violating models / 16", fontsize=9)
    ax.set_xlabel("Run t (transition t−1 → t)", fontsize=9)
    ax.set_xticks(trans_runs)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.tick_params(labelsize=8)

    out_png = out_dir / "case1_monotonicity_violations.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    print(counts_df.to_string(index=False))
    print(f"\nSaved: {out_png}")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
