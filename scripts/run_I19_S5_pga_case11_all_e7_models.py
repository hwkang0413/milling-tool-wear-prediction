#!/usr/bin/env python3
"""I19_S5: Apply PGA post-hoc adjustment to Case 11 only, across all E7 models.

Case 11 (23-run, longest case) is the only case in this LOCV-15 scope whose last few
runs exceed the training-fold's observed max machining time (t*) — the only case PGA
can act on (see I19_S1). This extends PGA from FeatLSTM-only (I19_S1) /
FeatLSTM+FeatGRU delta-loss (I19_S3) to the full model roster now available from E7's
prediction-trajectory-overlay work: FeatLSTM, FeatGRU, FeatTCN (ours), Factored_1layer
(Otic2025), ExtraTrees-LSTM (benchmark2026), Mo2023_{RNN,GRU,LSTM,CNN,S_DNN}, KA-TCN
(Sun2025) — 11 models total, all already-computed LOCV-15 predictions, no retraining.

No retraining: the analytical wear model is fit once from the other 14 cases' process
info (train-only, leakage-safe, same as I19_S1), then applied post-hoc to each model's
existing Case-11 predictions (5-seed each).

Output: experiments/executions/class_I/I19/S5/{timestamp}_pga_case11_all_e7_models/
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

from run_I5_S2_noise_aug_all_b1_3stat import CASE_SCOPE  # noqa: E402
from run_I19_S1_physics_guided_adjustment import fit_analytical_model, apply_pga  # noqa: E402

CASE11 = 11
COMBINED_PREDICTIONS = (
    ROOT / "experiments/analysis/2026-07-10_200503_e7_prediction_trajectory_overlay/combined_predictions.csv"
)
MODEL_ORDER = [
    "FeatLSTM", "FeatGRU", "FeatTCN", "Factored_1layer",
    "Mo2023_RNN", "Mo2023_GRU", "Mo2023_LSTM", "Mo2023_CNN", "Mo2023_S_DNN",
    "KA-TCN", "ExtraTrees-LSTM",
]


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/class_I/I19/S5" / f"{ts}_pga_case11_all_e7_models"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I19_S5: PGA on Case 11, across 11 E7 models (post-hoc, no retraining) ===")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    preds = pd.read_csv(COMBINED_PREDICTIONS)
    log(f"Loaded predictions: rows={len(preds)} models={sorted(preds['model'].unique())}")

    train_ids = [c for c in CASE_SCOPE if c != CASE11]
    coef, r2, n_fit = fit_analytical_model(train_ids, process_df)
    t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
    test_max_time = float(process_df[process_df["case"] == CASE11]["time"].max())
    n_exceed = int((process_df[process_df["case"] == CASE11]["time"] > t_star).sum())
    log(f"t*={t_star:.0f}  Case11 max_time={test_max_time:.0f}  exceed_runs={n_exceed}  "
        f"analytical_R2={r2:.3f}(n={n_fit})")

    case11_preds = preds[preds["case"] == CASE11].copy()

    rows = []
    adjusted_all = []
    for model in MODEL_ORDER:
        sub = case11_preds[case11_preds["model"] == model].copy()
        if sub.empty:
            log(f"  {model:<16} MISSING from combined predictions — skipped")
            continue
        adj = apply_pga(sub, process_df, coef, t_star)
        adjusted_all.append(adj)

        raw_rmses, pga_rmses = [], []
        for seed, g in adj.groupby("seed"):
            g_obs = g[g["observed"]]
            raw_rmses.append(float(np.sqrt(mean_squared_error(g_obs["vb_true"], g_obs["vb_pred"]))))
            pga_rmses.append(float(np.sqrt(mean_squared_error(g_obs["vb_true"], g_obs["vb_pred_pga"]))))
        raw_mean, raw_std = float(np.mean(raw_rmses)), float(np.std(raw_rmses))
        pga_mean, pga_std = float(np.mean(pga_rmses)), float(np.std(pga_rmses))
        delta = pga_mean - raw_mean
        delta_pct = delta / raw_mean * 100.0
        rows.append({
            "model": model, "case11_rmse_raw_mean": raw_mean, "case11_rmse_raw_std": raw_std,
            "case11_rmse_pga_mean": pga_mean, "case11_rmse_pga_std": pga_std,
            "delta": delta, "delta_pct": delta_pct,
        })
        log(f"  {model:<16} raw={raw_mean:.6f}±{raw_std:.6f}  pga={pga_mean:.6f}±{pga_std:.6f}  "
            f"Δ={delta:+.6f} ({delta_pct:+.2f}%)")

    summary_df = pd.DataFrame(rows).sort_values("delta_pct")
    summary_df.to_csv(out_dir / "metrics" / "case11_pga_summary.csv", index=False)
    full_adjusted = pd.concat(adjusted_all, ignore_index=True)
    full_adjusted.rename(columns={"vb_pred": "vb_pred_raw"}).to_csv(
        out_dir / "metrics" / "case11_predictions_with_pga.csv", index=False)

    n_improved = int((summary_df["delta_pct"] < 0).sum())
    log(f"\n=== SUMMARY: {n_improved}/{len(summary_df)} models improved by PGA on Case 11 ===")
    log(f"Mean Δ% across models: {summary_df['delta_pct'].mean():+.2f}%")

    result = {
        "experiment": "I19_S5_pga_case11_all_e7_models",
        "case": CASE11, "t_star": t_star, "test_max_time": test_max_time, "n_exceed_runs": n_exceed,
        "analytical_r2": r2, "n_fit_points": n_fit,
        "summary": summary_df.to_dict(orient="records"),
        "n_models": len(summary_df), "n_improved": n_improved,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
