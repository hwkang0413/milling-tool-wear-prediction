"""Per-case model-prediction similarity heatmaps — Pearson r / trajectory RMSE / DTW.

목적: I16 pool 16개 모델의 case별 예측 trajectory(seed-mean)가 서로 얼마나
닮았는지를 세 가지 지표로 시각화. 앙상블/라우팅 논의에서 "모델 합의가 독립
증거인가"(상관 구조)를 case 단위로 점검하는 근거 자료.

  - Pearson r  : 궤적의 선형 상관(모양 유사도, 스케일 불변) — diverging, midpoint 0
  - RMSE       : 궤적 간 평균 거리(mm) — run별 1:1 대응
  - DTW        : 시간축 정렬을 허용한 궤적 거리(mm/step, path-length 정규화)

모델 축은 계열 순서 고정(Seq DL → Repr DL → ML), 계열 경계에 구분선.
Saved to: experiments/analysis/{ts}_model_prediction_similarity_heatmaps/
(figures/ 하위 디렉터리는 gitignore 대상이므로 루트에 직접 저장)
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

# 계열 순서 고정: Seq DL(3) | Repr DL(3) | ML(10)
MODEL_ORDER = [
    "FeatLSTM", "FeatGRU", "FeatTCN",
    "ReprGRU", "ReprLSTM", "WDCNN",
    "BNN", "XGBoost", "SVR", "RandomForest", "GPR",
    "ElasticNet", "Lasso", "Ridge", "FeatureMLP", "PLSR",
]
FAMILY_BOUNDARIES = [3, 6]   # Seq|Repr, Repr|ML 경계(구분선 위치)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """단순 O(n·m) DTW, 총 비용을 warping path 길이로 나눈 mm/step 값."""
    n, m = len(a), len(b)
    cost = np.abs(a[:, None] - b[None, :])
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    # path 길이 역추적 대신 상한(n+m)에 가까운 근사 대신 정확한 길이 계산
    i, j, length = n, m, 0
    while i > 1 or j > 1:
        length += 1
        step = int(np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]]))
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    length += 1
    return float(acc[n, m] / length)


def pairwise_matrices(traj: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = len(MODEL_ORDER)
    corr = np.eye(k)
    rmse = np.zeros((k, k))
    dtw = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            a, b = traj[MODEL_ORDER[i]], traj[MODEL_ORDER[j]]
            r = np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
            corr[i, j] = corr[j, i] = r
            d = float(np.sqrt(np.mean((a - b) ** 2)))
            rmse[i, j] = rmse[j, i] = d
            w = dtw_distance(a, b)
            dtw[i, j] = dtw[j, i] = w
    return corr, rmse, dtw


def draw_heatmap(ax, mat: np.ndarray, title: str, cmap: str, vmin: float, vmax: float,
                 cbar_label: str) -> None:
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels(MODEL_ORDER, rotation=90, fontsize=7)
    ax.set_yticklabels(MODEL_ORDER, fontsize=7)
    for b in FAMILY_BOUNDARIES:
        ax.axhline(b - 0.5, color="white", lw=2.0)
        ax.axvline(b - 0.5, color="white", lw=2.0)
    ax.set_title(title, fontsize=10, fontweight="bold", color="#333333")
    ax.tick_params(length=0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(cbar_label, fontsize=8, color="#555555")
    cbar.ax.tick_params(labelsize=7)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_model_prediction_similarity_heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_pool_df()
    agg = df.groupby(["model", "case", "run"], as_index=False).agg(vb_pred=("vb_pred", "mean"))

    long_rows = []
    for case_id in sorted(agg["case"].unique()):
        g = agg[agg["case"] == case_id]
        piv = g.pivot(index="run", columns="model", values="vb_pred").sort_index()
        traj = {m: piv[m].to_numpy(float) for m in MODEL_ORDER}
        corr, rmse, dtw = pairwise_matrices(traj)

        dist_vmax = float(max(rmse.max(), dtw.max()))
        fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2))
        fig.suptitle(
            f"Model Prediction Similarity — Case {case_id} (L={len(piv)} runs, seed-mean, I16 pool)",
            fontsize=12.5, fontweight="bold", y=1.00,
        )
        draw_heatmap(axes[0], corr, "Pearson correlation", "RdBu_r", -1.0, 1.0, "r")
        draw_heatmap(axes[1], rmse, "Trajectory RMSE distance", "Blues", 0.0, dist_vmax, "mm")
        draw_heatmap(axes[2], dtw, "DTW distance (path-normalized)", "Blues", 0.0, dist_vmax, "mm / step")
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out_png = out_dir / f"model_prediction_similarity_case{case_id:02d}.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_png}")

        for i in range(len(MODEL_ORDER)):
            for j in range(i + 1, len(MODEL_ORDER)):
                long_rows.append({
                    "case": case_id, "model_a": MODEL_ORDER[i], "model_b": MODEL_ORDER[j],
                    "pearson_r": corr[i, j], "rmse_mm": rmse[i, j], "dtw_mm_per_step": dtw[i, j],
                })

    pd.DataFrame(long_rows).to_csv(out_dir / "pairwise_similarity_long.csv", index=False)
    print(f"Saved: {out_dir / 'pairwise_similarity_long.csv'}")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
