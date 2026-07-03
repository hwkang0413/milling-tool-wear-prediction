"""공유 산출물 헬퍼 — 산출물 정책(2026-06-23, 2026-07-01 확장).

모든 실험 스크립트는 RMSE '집계'만 저장하지 말고, 사후 분석이 가능하도록:
  (1) 모델별 per-run **test 예측을 집계 전에 기록** → metrics/predictions.csv
  (2) **case별 VB 실측 vs 예측 trajectory** → figures/vb_trajectories.{png,svg}
  (3) **inference time** (추론 1회 소요 시간, ms) → summary.json에 기록
  (4) **Case 1 제외 성능** (RMSE/R²/MAE) → 전체 15-case 지표와 나란히 기록
      (Case 1은 비단조로 알려진 이상 케이스 — project_oracle_routing_bottleneck 참고;
      전체 성능과 "Case1 제외" 성능을 함께 봐야 그 케이스가 지표를 얼마나 흔드는지 드러남)
를 반드시 산출한다. 보간(NON_OBSERVED) run은 open marker/회색으로 시각 구분한다.

사용:
    rows = []
    collect(rows, "FeatLSTM", seed, case, runs, vb_true, vb_pred, NON_OBSERVED_RUNS)
    df = save_predictions(rows, out_dir / "metrics")
    plot_case_trajectories(df, out_dir / "figures", title="B1_S1")
    metrics_all = locv_metrics_from_predictions(df)
    metrics_no_case1 = locv_metrics_from_predictions(df, exclude_cases={1})
    with inference_timer(summary, "inference_time_ms_total"):
        pred = model.predict(x_test)
    summary["inference_time_ms_per_run"] = summary["inference_time_ms_total"] / n_runs
"""
from __future__ import annotations

import time as _time
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Per-group RMSE/R²/MAE (H-class 관례와 동일). 표본<2 또는 무분산이면 R²=NaN."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred))) if len(y_true) else float("nan")
    mae = float(mean_absolute_error(y_true, y_pred)) if len(y_true) else float("nan")
    if len(y_true) >= 2 and np.var(y_true) > 0:
        r2 = float(r2_score(y_true, y_pred))
    else:
        r2 = float("nan")  # R² undefined for a single point / zero-variance case
    return {"rmse": rmse, "r2": r2, "mae": mae}


def locv_metrics_from_predictions(df: pd.DataFrame, exclude_cases: set[int] | None = None) -> pd.DataFrame:
    """predictions.csv → 모델별 LOCV observed-VB {RMSE,R²,MAE} mean±std.

    프로토콜(A1): observed-VB만, **per-case 지표 → case 평균**(seed별) → seed mean±std.
    R²는 case별 NaN(표본<2)을 nanmean으로 제외. 모든 정책준수 실험에 공통 적용.

    exclude_cases: 집계에서 제외할 case 번호 집합(예: {1} → Case1 제외 성능). 기본 None=전체
    15-case. 정책(2026-07-01): 모든 실험은 전체 지표와 Case1 제외 지표를 나란히 산출한다 —
    locv_metrics_from_predictions(df) 와 locv_metrics_from_predictions(df, exclude_cases={1}).
    """
    def _nanmean(vals):
        vals = [v for v in vals if v == v]   # drop NaN without RuntimeWarning
        return float(np.mean(vals)) if vals else float("nan")

    obs = df[df["observed"]] if "observed" in df.columns else df
    if exclude_cases:
        obs = obs[~obs["case"].isin(exclude_cases)]
    seed_rows = []
    for (model, seed), g in obs.groupby(["model", "seed"]):
        per_case = [compute_metrics(c["vb_true"], c["vb_pred"]) for _, c in g.groupby("case")]
        seed_rows.append({
            "model": model, "seed": seed,
            "rmse": _nanmean([m["rmse"] for m in per_case]),
            "r2": _nanmean([m["r2"] for m in per_case]),
            "mae": _nanmean([m["mae"] for m in per_case]),
        })
    sd = pd.DataFrame(seed_rows)
    std0 = lambda s: float(s.std(ddof=0))   # match scripts' np.std (population) convention
    out = (sd.groupby("model")
             .agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", std0),
                  r2_mean=("r2", "mean"), r2_std=("r2", std0),
                  mae_mean=("mae", "mean"), mae_std=("mae", std0),
                  n_seed=("seed", "nunique"))
             .reset_index())
    return out


def locv_metrics_excluding_case1(df: pd.DataFrame) -> pd.DataFrame:
    """locv_metrics_from_predictions(df, exclude_cases={1})의 편의 래퍼."""
    return locv_metrics_from_predictions(df, exclude_cases={1})


@contextmanager
def inference_timer(record: dict, key: str = "inference_time_ms"):
    """추론 구간 소요시간(ms)을 record[key]에 기록하는 컨텍스트 매니저.

    사용:
        summary = {}
        with inference_timer(summary, "inference_time_ms_total"):
            pred = model.predict(x_test)   # 또는 LOCV 전체 predict 루프
        summary["inference_time_ms_per_run"] = summary["inference_time_ms_total"] / n_runs
    학습(fit) 시간은 포함하지 않음 — with 블록 안에는 순수 추론(예측) 호출만 넣을 것.
    """
    t0 = _time.perf_counter()
    yield
    record[key] = (_time.perf_counter() - t0) * 1000.0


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


def plot_case_trajectories(df, out_dir, title="", models=None, ncol=5, filename="vb_trajectories"):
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
    # Legend at the bottom so it never collides with the suptitle at the top.
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(labels), 6), fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, y=0.99, fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out_dir / f"{filename}.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / f"{filename}.svg", bbox_inches="tight")
    plt.close(fig)
