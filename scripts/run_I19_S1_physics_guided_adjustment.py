#!/usr/bin/env python3
"""I19_S1: Physics-Guided Adjustment(PGA) 후처리 보정 — FeatLSTM(I8).

Kim et al.(2026, "Robust tool wear prediction under novel operating conditions via
physics-guided unsupervised domain adaptation")의 PGA 채택. 학습을 바꾸지 않고 추론
시점에 후처리:

    VB(t) = xi * feed^q * DOC^r * time^m         (Taylor tool-life 해석 모델,
                                                    cutting speed는 이 데이터셋 설계상
                                                    상수라 xi에 흡수)
    PGA(t, y_hat) = y_hat(t)                       for t <= t*
                  = y_hat(t) * VB(t)/VB(t*)         for t >  t*

t* = 학습(14-case)에서 관측된 최대 가공시간. t>t*(미관측 고마모 구간)는 DNN 자체 외삽을
믿지 않고 물리 모델의 성장 비율로 재스케일링.

LOCV 번역: source/target 도메인 구분 없이 "train 14-case / held-out case"로 대응.
analytical 모델(xi,q,r,m)과 t*는 매 폴드마다 train 14-case만으로 계산(leakage-safe,
표준 회귀 fit이지 LOCV RMSE 탐색이 아님).

사전 확인: 15-case 중 Case11(23-run, 최장)만 마지막 4-run이 train14 최대 가공시간(81)을
초과(105) — 나머지 14개 case는 전부 학습 범위 내라 PGA가 예측을 바꾸지 않음(y_hat 그대로).

I8_S4의 기존 FeatLSTM predictions.csv(5-seed)를 그대로 재사용해 후처리만 적용 — 재학습 없음.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories, locv_metrics_from_predictions, locv_metrics_excluding_case1  # noqa: E402

CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
I8_PREDICTIONS = ROOT / "experiments/executions/class_I/I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv"
MODEL_TYPE = "FeatLSTM"


def fit_analytical_model(train_case_ids: list[int], process_df: pd.DataFrame) -> np.ndarray:
    """train case만으로 log(VB) = a0 + q*log(feed) + r*log(DOC) + m*log(time) + b*material_dummy
    형태의 log-log 선형회귀를 최소자승법으로 fit. VB<=0(run1 기준값) 및 결측은 제외.
    """
    sub = process_df[process_df["case"].isin(train_case_ids)].copy()
    sub = sub.dropna(subset=["VB"])
    sub = sub[sub["VB"] > 0]
    X = np.column_stack([
        np.ones(len(sub)),
        np.log(sub["feed"].to_numpy()),
        np.log(sub["DOC"].to_numpy()),
        np.log(sub["time"].to_numpy()),
        (sub["material"].to_numpy() == 2).astype(float),
    ])
    y = np.log(sub["VB"].to_numpy())
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = r2_score(y, pred)
    return coef, r2, len(sub)


def analytical_vb(coef: np.ndarray, feed: float, doc: float, time: float, material: int) -> float:
    """time=0(run1 기준값)은 물리적으로 VB=0에 대응 — log(0)=-inf 경고 없이 0.0 반환.
    (extrap 마스크 대상이 아닌 행이라 결과에는 영향 없으나, 코드 위생상 명시적으로 처리)
    """
    if time <= 0:
        return 0.0
    x = np.array([1.0, np.log(feed), np.log(doc), np.log(time), 1.0 if material == 2 else 0.0])
    return float(np.exp(x @ coef))


def apply_pga(sub_df: pd.DataFrame, process_df: pd.DataFrame, coef: np.ndarray, t_star: float) -> pd.DataFrame:
    """sub_df(단일 test case의 raw FeatLSTM 예측)에 PGA 후처리 적용."""
    out = sub_df.merge(process_df[["case", "run", "time", "DOC", "feed", "material"]],
                       on=["case", "run"], how="left")
    vb_t_star_per_row = out.apply(
        lambda r: analytical_vb(coef, r["feed"], r["DOC"], t_star, r["material"]), axis=1)
    vb_t_per_row = out.apply(
        lambda r: analytical_vb(coef, r["feed"], r["DOC"], r["time"], r["material"]), axis=1)
    extrap = out["time"].to_numpy() > t_star
    ratio = vb_t_per_row.to_numpy() / vb_t_star_per_row.to_numpy()
    out["vb_pred_pga"] = out["vb_pred"].to_numpy()
    out.loc[extrap, "vb_pred_pga"] = out.loc[extrap, "vb_pred"].to_numpy() * ratio[extrap]
    out["extrapolated"] = extrap
    return out


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I19" / "S1" / f"{ts}_physics_guided_adjustment"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I19_S1: Physics-Guided Adjustment (PGA) post-hoc on FeatLSTM(I8) ===")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    preds = pd.read_csv(I8_PREDICTIONS)
    preds = preds[preds["model"] == MODEL_TYPE].copy()
    log(f"Loaded I8 FeatLSTM predictions: {len(preds)} rows, seeds={sorted(preds['seed'].unique())}")

    fold_info = []
    all_rows = []
    for tc in CASE_SCOPE:
        train_ids = [c for c in CASE_SCOPE if c != tc]
        coef, r2, n_fit = fit_analytical_model(train_ids, process_df)
        t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
        test_max_time = float(process_df[process_df["case"] == tc]["time"].max())
        n_exceed = int((process_df[process_df["case"] == tc]["time"] > t_star).sum())
        fold_info.append({"case": tc, "t_star": t_star, "test_max_time": test_max_time,
                          "n_exceed": n_exceed, "analytical_r2": r2, "n_fit_points": n_fit,
                          "coef": coef.tolist()})
        log(f"  case={tc:2d}  t*={t_star:5.0f}  test_max_time={test_max_time:5.0f}  "
            f"exceed_runs={n_exceed}  analytical_R2={r2:.3f}(n={n_fit})")

        sub = preds[preds["case"] == tc].copy()
        adjusted = apply_pga(sub, process_df, coef, t_star)
        all_rows.append(adjusted)

    full = pd.concat(all_rows, ignore_index=True)

    def macro_rmse(df: pd.DataFrame, pred_col: str) -> tuple[float, float]:
        obs = df[df["observed"]]
        per_seed = []
        for seed in sorted(obs["seed"].unique()):
            s = obs[obs["seed"] == seed]
            per_case = s.groupby("case").apply(
                lambda g: np.sqrt(mean_squared_error(g["vb_true"], g[pred_col])))
            per_seed.append(per_case.mean())
        return float(np.mean(per_seed)), float(np.std(per_seed))

    rmse_raw_mean, rmse_raw_std = macro_rmse(full, "vb_pred")
    rmse_pga_mean, rmse_pga_std = macro_rmse(full, "vb_pred_pga")
    log(f"\n=== 전체 15-case RMSE ===")
    log(f"  Raw FeatLSTM(I8):  {rmse_raw_mean:.6f}±{rmse_raw_std:.6f}")
    log(f"  PGA 적용 후:       {rmse_pga_mean:.6f}±{rmse_pga_std:.6f}  (Δ={rmse_pga_mean-rmse_raw_mean:+.6f})")

    c11 = full[(full["case"] == 11) & (full["observed"])]
    per_seed_raw = c11.groupby("seed").apply(lambda g: np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"])))
    per_seed_pga = c11.groupby("seed").apply(lambda g: np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred_pga"])))
    log(f"\n=== Case 11 단독 RMSE(PGA 유일한 작용 지점) ===")
    log(f"  Raw:  {per_seed_raw.mean():.6f}±{per_seed_raw.std():.6f}")
    log(f"  PGA:  {per_seed_pga.mean():.6f}±{per_seed_pga.std():.6f}  (Δ={per_seed_pga.mean()-per_seed_raw.mean():+.6f})")

    c11_extrap = c11[c11["extrapolated"]]
    if not c11_extrap.empty:
        log(f"\n  Case11 외삽 구간(마지막 {c11_extrap['run'].nunique()}개 run) 상세(seed=0):")
        s0 = c11_extrap[c11_extrap["seed"] == 0].sort_values("run")
        for _, r in s0.iterrows():
            log(f"    run={int(r['run']):2d} time={r['time']:.0f} vb_true={r['vb_true']:.4f} "
                f"raw_pred={r['vb_pred']:.4f} pga_pred={r['vb_pred_pga']:.4f}")

    full_out = full.rename(columns={"vb_pred": "vb_pred_raw"})
    full_out["model"] = MODEL_TYPE
    full_out.to_csv(out_dir / "metrics" / "predictions_with_pga.csv", index=False)
    pd.DataFrame(fold_info).to_csv(out_dir / "metrics" / "fold_analytical_fit.csv", index=False)

    plot_frames = []
    for tag, col in [("raw", "vb_pred_raw"), ("pga", "vb_pred_pga")]:
        pf = full_out[["case", "run", "seed", "vb_true", col, "observed"]].rename(columns={col: "vb_pred"})
        pf["model"] = f"FeatLSTM_{tag}"
        plot_frames.append(pf)
    plot_case_trajectories(pd.concat(plot_frames, ignore_index=True), out_dir / "figures",
                           title="I19_S1: FeatLSTM Raw vs PGA-adjusted VB Trajectory")

    summary = {
        "experiment": "I19_S1_physics_guided_adjustment",
        "model": MODEL_TYPE, "source_predictions": str(I8_PREDICTIONS),
        "fold_info": fold_info,
        "rmse_raw_mean": rmse_raw_mean, "rmse_raw_std": rmse_raw_std,
        "rmse_pga_mean": rmse_pga_mean, "rmse_pga_std": rmse_pga_std,
        "delta_pga_vs_raw": rmse_pga_mean - rmse_raw_mean,
        "case11_rmse_raw": float(per_seed_raw.mean()), "case11_rmse_pga": float(per_seed_pga.mean()),
        "case11_delta": float(per_seed_pga.mean() - per_seed_raw.mean()),
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
