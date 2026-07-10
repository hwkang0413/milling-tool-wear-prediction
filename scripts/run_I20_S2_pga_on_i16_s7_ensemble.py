#!/usr/bin/env python3
"""I20_S2: PGA(Physics-Guided Adjustment)를 I16_S7(leakage-free, 13-model pool,
현재 공식 I16) 앙상블 출력에 재적용.

I20_S1은 I16_S1(구 4-stat, 16-model, test-case RS)의 prior_E_sharper(tau=0.007)
출력에 적용했음(0.080965->0.080786). I16이 2026-07-08 leakage-free 13-model pool로
재정의되면서(S7, best arm=prior_A_sharp/tau=0.01, RMSE=0.085027) I20도 이 새 출력
기준으로 재실행이 필요하다는 것이 ledger에 명시돼 있었음 — 이번이 그 재실행.

메커니즘은 I19_S1/I20_S1과 완전히 동일(t*=train 14-case 풀링 최대 가공시간). 재학습
없이 I16_S7 predictions.csv(model="prior_A_sharp", 5-seed)에 후처리만 적용.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402
from run_I19_S1_physics_guided_adjustment import (  # noqa: E402
    fit_analytical_model, analytical_vb, apply_pga,
)

CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
I16_S7_PREDICTIONS = ROOT / "experiments/executions/class_I/I16/S7/2026-07-08_201437_full_pool_gating_leakagefree_13model/metrics/predictions.csv"
MODEL_TYPE = "prior_A_sharp"          # I16_S7 best arm(tau=0.01)
I16_S7_BASELINE_RMSE = 0.085027


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I20" / "S2" / f"{ts}_pga_on_i16_s7_ensemble"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I20_S2: PGA post-hoc on I16_S7 ensemble (prior_A_sharp, tau=0.01, 13-model leakage-free) ===")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    preds = pd.read_csv(I16_S7_PREDICTIONS)
    preds = preds[preds["model"] == MODEL_TYPE].copy()
    log(f"Loaded I16_S7 ensemble predictions: {len(preds)} rows, seeds={sorted(preds['seed'].unique())}")

    fold_info = []
    all_rows = []
    for tc in CASE_SCOPE:
        train_ids = [c for c in CASE_SCOPE if c != tc]
        coef, r2, n_fit = fit_analytical_model(train_ids, process_df)
        t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
        test_max_time = float(process_df[process_df["case"] == tc]["time"].max())
        n_exceed = int((process_df[process_df["case"] == tc]["time"] > t_star).sum())
        fold_info.append({"case": tc, "t_star": t_star, "test_max_time": test_max_time,
                          "n_exceed": n_exceed, "analytical_r2": r2, "n_fit_points": n_fit})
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
    log(f"  I16_S7 ensemble(raw):  {rmse_raw_mean:.6f}±{rmse_raw_std:.6f}  (기록된 공식값: {I16_S7_BASELINE_RMSE})")
    log(f"  I16_S7 + PGA:          {rmse_pga_mean:.6f}±{rmse_pga_std:.6f}  (Δ={rmse_pga_mean-rmse_raw_mean:+.6f})")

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
        pf["model"] = f"I16_S7_{tag}"
        plot_frames.append(pf)
    plot_case_trajectories(pd.concat(plot_frames, ignore_index=True), out_dir / "figures",
                           title="I20_S2: I16_S7 Ensemble Raw vs PGA-adjusted VB Trajectory")

    summary = {
        "experiment": "I20_S2_pga_on_i16_s7_ensemble",
        "model": MODEL_TYPE, "source_predictions": str(I16_S7_PREDICTIONS),
        "i16_s7_baseline_rmse_ref": I16_S7_BASELINE_RMSE,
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
