#!/usr/bin/env python3
"""I20_S3: PGA post-hoc adjustment on individual I16_S7 base models.

I20_S2 applied Physics-Guided Adjustment(PGA) to the I16_S7 ensemble output.
This experiment excludes ensembles and applies the same leakage-safe PGA
post-processing to each individual model in the current leakage-free 13-model
I16_S7 pool.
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

import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from run_I19_S1_physics_guided_adjustment import apply_pga, fit_analytical_model  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import CASE_SCOPE  # noqa: E402


def macro_rmse_by_seed(df: pd.DataFrame, pred_col: str) -> tuple[float, float, list[dict]]:
    obs = df[df["observed"]].copy()
    rows: list[dict] = []
    seed_values: list[float] = []
    for seed in sorted(obs["seed"].unique()):
        seed_df = obs[obs["seed"] == seed]
        case_values = []
        for case_id, g in seed_df.groupby("case", sort=True):
            rmse = float(np.sqrt(mean_squared_error(g["vb_true"], g[pred_col])))
            rows.append({"seed": int(seed), "case": int(case_id), "case_rmse": rmse, "n_obs": int(len(g))})
            case_values.append(rmse)
        seed_values.append(float(np.mean(case_values)))
    return float(np.mean(seed_values)), float(np.std(seed_values)), rows


def case_rmse_by_seed(df: pd.DataFrame, pred_col: str, case_id: int) -> tuple[float, float]:
    sub = df[(df["observed"]) & (df["case"] == case_id)]
    values = [
        float(np.sqrt(mean_squared_error(g["vb_true"], g[pred_col])))
        for _, g in sub.groupby("seed", sort=True)
    ]
    return float(np.mean(values)), float(np.std(values))


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I20" / "S3" / f"{ts}_pga_on_individual_models"
    for sub in ["metrics", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I20_S3: PGA post-hoc on individual I16_S7 base models (ensemble excluded) ===")
    log(f"Models ({len(pool.ALL_MODELS)}): {pool.ALL_MODELS}")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    preds = pool.load_pool_df()
    preds = preds[preds["model"].isin(pool.ALL_MODELS)].copy()
    log(f"Loaded pool predictions: {len(preds)} rows, seeds={sorted(preds['seed'].unique())}")

    fold_info: list[dict] = []
    adjusted_frames: list[pd.DataFrame] = []
    for test_case in CASE_SCOPE:
        train_ids = [case_id for case_id in CASE_SCOPE if case_id != test_case]
        coef, r2, n_fit = fit_analytical_model(train_ids, process_df)
        t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
        test_max_time = float(process_df[process_df["case"] == test_case]["time"].max())
        n_exceed = int((process_df[process_df["case"] == test_case]["time"] > t_star).sum())
        fold_info.append(
            {
                "case": int(test_case),
                "t_star": t_star,
                "test_max_time": test_max_time,
                "n_exceed": n_exceed,
                "analytical_r2": float(r2),
                "n_fit_points": int(n_fit),
                "coef": coef.tolist(),
            }
        )
        log(
            f"  case={test_case:2d}  t*={t_star:5.0f}  test_max_time={test_max_time:5.0f}  "
            f"exceed_runs={n_exceed}  analytical_R2={r2:.3f}(n={n_fit})"
        )

        case_preds = preds[preds["case"] == test_case].copy()
        for model_name in pool.ALL_MODELS:
            sub = case_preds[case_preds["model"] == model_name].copy()
            adjusted = apply_pga(sub, process_df, coef, t_star)
            adjusted_frames.append(adjusted)

    full = pd.concat(adjusted_frames, ignore_index=True)
    full_out = full.rename(columns={"vb_pred": "vb_pred_raw"})
    full_out.to_csv(out_dir / "metrics" / "predictions_with_pga.csv", index=False)
    pd.DataFrame(fold_info).to_csv(out_dir / "metrics" / "fold_analytical_fit.csv", index=False)

    summary_rows: list[dict] = []
    per_case_rows: list[dict] = []
    case11_detail_rows: list[dict] = []
    for model_name in pool.ALL_MODELS:
        sub = full[full["model"] == model_name].copy()
        raw_mean, raw_std, raw_case_rows = macro_rmse_by_seed(sub, "vb_pred")
        pga_mean, pga_std, pga_case_rows = macro_rmse_by_seed(sub, "vb_pred_pga")
        c11_raw_mean, c11_raw_std = case_rmse_by_seed(sub, "vb_pred", 11)
        c11_pga_mean, c11_pga_std = case_rmse_by_seed(sub, "vb_pred_pga", 11)
        summary_rows.append(
            {
                "model": model_name,
                "rmse_raw_mean": raw_mean,
                "rmse_raw_std": raw_std,
                "rmse_pga_mean": pga_mean,
                "rmse_pga_std": pga_std,
                "delta_pga_vs_raw": pga_mean - raw_mean,
                "delta_pct": (pga_mean - raw_mean) / raw_mean * 100.0,
                "case11_rmse_raw_mean": c11_raw_mean,
                "case11_rmse_raw_std": c11_raw_std,
                "case11_rmse_pga_mean": c11_pga_mean,
                "case11_rmse_pga_std": c11_pga_std,
                "case11_delta": c11_pga_mean - c11_raw_mean,
                "case11_delta_pct": (c11_pga_mean - c11_raw_mean) / c11_raw_mean * 100.0,
            }
        )
        for raw_row, pga_row in zip(raw_case_rows, pga_case_rows):
            per_case_rows.append(
                {
                    "model": model_name,
                    "seed": raw_row["seed"],
                    "case": raw_row["case"],
                    "raw_case_rmse": raw_row["case_rmse"],
                    "pga_case_rmse": pga_row["case_rmse"],
                    "delta_pga_vs_raw": pga_row["case_rmse"] - raw_row["case_rmse"],
                    "n_obs": raw_row["n_obs"],
                }
            )

        c11 = sub[(sub["case"] == 11) & (sub["observed"]) & (sub["extrapolated"])].copy()
        for row in c11.sort_values(["seed", "run"]).itertuples(index=False):
            case11_detail_rows.append(
                {
                    "model": model_name,
                    "seed": int(row.seed),
                    "run": int(row.run),
                    "time": float(row.time),
                    "vb_true": float(row.vb_true),
                    "vb_pred_raw": float(row.vb_pred),
                    "vb_pred_pga": float(row.vb_pred_pga),
                    "delta_pred": float(row.vb_pred_pga - row.vb_pred),
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values("delta_pga_vs_raw").reset_index(drop=True)
    per_case_df = pd.DataFrame(per_case_rows).sort_values(["model", "seed", "case"]).reset_index(drop=True)
    case11_detail_df = pd.DataFrame(case11_detail_rows).sort_values(["model", "seed", "run"]).reset_index(drop=True)

    summary_df.to_csv(out_dir / "metrics" / "model_pga_summary.csv", index=False)
    per_case_df.to_csv(out_dir / "metrics" / "model_pga_per_seed_case_rmse.csv", index=False)
    case11_detail_df.to_csv(out_dir / "metrics" / "case11_extrapolated_run_details.csv", index=False)

    log("\n=== Overall model summary (sorted by PGA delta) ===")
    for row in summary_df.itertuples(index=False):
        log(
            f"  {row.model:12s} raw={row.rmse_raw_mean:.6f}±{row.rmse_raw_std:.6f}  "
            f"pga={row.rmse_pga_mean:.6f}±{row.rmse_pga_std:.6f}  "
            f"Δ={row.delta_pga_vs_raw:+.6f} ({row.delta_pct:+.2f}%)  "
            f"case11Δ={row.case11_delta:+.6f}"
        )

    best = summary_df.iloc[0].to_dict()
    worst = summary_df.iloc[-1].to_dict()
    result = {
        "experiment": "I20_S3_pga_on_individual_models",
        "description": "PGA post-hoc applied to each individual model in the current I16_S7 leakage-free 13-model pool; ensembles excluded.",
        "models": pool.ALL_MODELS,
        "source_pool": {
            "rs_path": str(ROOT / pool.I14_S5_PATH),
            "ri_path": str(ROOT / pool.I5_S2_PATH),
        },
        "fold_info": fold_info,
        "summary": summary_df.to_dict(orient="records"),
        "best_delta_model": best,
        "worst_delta_model": worst,
        "n_positive_models": int((summary_df["delta_pga_vs_raw"] < 0).sum()),
        "n_negative_models": int((summary_df["delta_pga_vs_raw"] > 0).sum()),
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
