#!/usr/bin/env python3
"""I19_S6: PGA post-hoc on Case 11, for the 12 remaining RI (run-independent) models
not yet covered by I19_S5 (which covered FeatLSTM/FeatGRU/FeatTCN + 8 external-paper
reimplementations). No retraining — reuses each model's own already-established best
arm predictions:

  Phase B (NoiseAug found POSITIVE, I5_S2/I5_S5): Ridge(a15), PLSR(a20), SVR(a15),
    GPR(a30), FeatureMLP(a25), BNN(a30), RandomForest(a15), ExtraTrees(a20),
    GradientBoosting(a20)
  Phase C (NoiseAug found NEGATIVE, best = Baseline): ElasticNet, Lasso, KNN

(XGBoost already covered separately via B1_S12 in plot_i19_s5_case11_zoom_4model.py.)

Output: experiments/executions/class_I/I19/S6/{timestamp}_pga_case11_ri_models/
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
I5_S2_PREDS = ROOT / "experiments/executions/class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat/metrics/predictions.csv"
I5_S5_PREDS = ROOT / "experiments/executions/class_I/I5/S5/2026-07-09_160526_extra_ml_noise_aug/metrics/predictions.csv"

# (source_file, model::arm) — best-of-noise-sweep per model, established in I5_S2/I5_S5
MODEL_SOURCES = {
    "Ridge":            (I5_S2_PREDS, "Ridge::NoiseAug_a15"),
    "PLSR":             (I5_S2_PREDS, "PLSR::NoiseAug_a20"),
    "SVR":              (I5_S2_PREDS, "SVR::NoiseAug_a15"),
    "GPR":              (I5_S2_PREDS, "GPR::NoiseAug_a30"),
    "FeatureMLP":       (I5_S2_PREDS, "FeatureMLP::NoiseAug_a25"),
    "BNN":              (I5_S2_PREDS, "BNN::NoiseAug_a30"),
    "RandomForest":     (I5_S2_PREDS, "RandomForest::NoiseAug_a15"),
    "ExtraTrees":       (I5_S5_PREDS, "ExtraTrees::NoiseAug_a20"),
    "GradientBoosting": (I5_S5_PREDS, "GradientBoosting::NoiseAug_a20"),
    "ElasticNet":       (I5_S2_PREDS, "ElasticNet::Baseline"),
    "Lasso":            (I5_S2_PREDS, "Lasso::Baseline"),
    "KNN":              (I5_S5_PREDS, "KNN::Baseline"),
}


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/class_I/I19/S6" / f"{ts}_pga_case11_ri_models"
    for sub in ("metrics", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I19_S6: PGA on Case 11, 12 remaining RI models (post-hoc, no retraining) ===")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    train_ids = [c for c in CASE_SCOPE if c != CASE11]
    coef, r2, n_fit = fit_analytical_model(train_ids, process_df)
    t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
    log(f"t*={t_star:.0f}  analytical_R2={r2:.3f}(n={n_fit})  (same fit as I19_S1/S5)")

    _cache: dict[Path, pd.DataFrame] = {}
    rows = []
    adjusted_all = []
    for model, (src, arm) in MODEL_SOURCES.items():
        if src not in _cache:
            _cache[src] = pd.read_csv(src)
        d = _cache[src]
        sub = d[(d["model"] == arm) & (d["case"] == CASE11)].copy()
        if sub.empty:
            log(f"  {model:<16} arm={arm} MISSING — skipped")
            continue
        sub["model"] = model  # relabel to plain model name for output
        adj = apply_pga(sub, process_df, coef, t_star)
        adj = adj.rename(columns={"vb_pred": "vb_pred_raw"})
        adjusted_all.append(adj)

        raw_rmses, pga_rmses = [], []
        for seed, g in adj.groupby("seed"):
            g_obs = g[g["observed"]]
            if g_obs.empty:
                continue
            raw_rmses.append(float(np.sqrt(mean_squared_error(g_obs["vb_true"], g_obs["vb_pred_raw"]))))
            pga_rmses.append(float(np.sqrt(mean_squared_error(g_obs["vb_true"], g_obs["vb_pred_pga"]))))
        raw_mean, raw_std = float(np.mean(raw_rmses)), float(np.std(raw_rmses))
        pga_mean, pga_std = float(np.mean(pga_rmses)), float(np.std(pga_rmses))
        delta = pga_mean - raw_mean
        delta_pct = delta / raw_mean * 100.0
        rows.append({
            "model": model, "source_arm": arm, "n_seeds": len(raw_rmses),
            "case11_rmse_raw_mean": raw_mean, "case11_rmse_raw_std": raw_std,
            "case11_rmse_pga_mean": pga_mean, "case11_rmse_pga_std": pga_std,
            "delta": delta, "delta_pct": delta_pct,
        })
        log(f"  {model:<16} ({arm:<28}) raw={raw_mean:.6f}±{raw_std:.6f}  "
            f"pga={pga_mean:.6f}±{pga_std:.6f}  Δ={delta:+.6f} ({delta_pct:+.2f}%)")

    summary_df = pd.DataFrame(rows).sort_values("delta_pct")
    summary_df.to_csv(out_dir / "metrics" / "case11_pga_ri_summary.csv", index=False)
    full_adjusted = pd.concat(adjusted_all, ignore_index=True)
    full_adjusted.to_csv(out_dir / "metrics" / "case11_predictions_with_pga_ri.csv", index=False)

    n_improved = int((summary_df["delta_pct"] < 0).sum())
    log(f"\n=== SUMMARY: {n_improved}/{len(summary_df)} RI models improved by PGA on Case 11 ===")
    log(f"Mean Δ% across models: {summary_df['delta_pct'].mean():+.2f}%")

    result = {
        "experiment": "I19_S6_pga_case11_ri_models",
        "case": CASE11, "t_star": t_star, "analytical_r2": r2, "n_fit_points": n_fit,
        "summary": summary_df.to_dict(orient="records"),
        "n_models": len(summary_df), "n_improved": n_improved,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
