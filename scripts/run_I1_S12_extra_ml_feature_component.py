#!/usr/bin/env python3
"""I1_S12: feature-component ablation for extra ML baselines.

Completes the 6-condition I1 feature-component grid for:
  ExtraTrees, GradientBoosting, KNN

Reuses I1_S6's official 3-stat feature construction and condition definitions.
Output: experiments/executions/class_I/I1/S12/<ts>_extra_ml_feature_component/
"""
from __future__ import annotations

import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions  # noqa: E402
from _extra_ml_models import (  # noqa: E402
    EXTRA_ML_MODELS, EXTRA_ML_NEEDS_SCALE, extra_model_seeds, make_extra_ml_model,
)
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS_4, META_FEATURES, NON_OBSERVED_RUNS, preprocess, obs_mask,
)
from run_I1_S6_feature_component_3stat import (  # noqa: E402
    FEAT_CONDITIONS, build_raw_cache, build_sequences, cases_to_df,
)


def run_ml_locv(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    seed: int,
    collector: list[dict],
    out_name: str,
    case_scope: list[int],
) -> float:
    rmses = []
    for tc in case_scope:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        x_tr = train_df[feature_cols].to_numpy(np.float32)
        y_tr = train_df["VB"].to_numpy(np.float32)
        x_te = test_df[feature_cols].to_numpy(np.float32)
        if model_name in EXTRA_ML_NEEDS_SCALE:
            scaler = StandardScaler().fit(x_tr)
            x_tr = scaler.transform(x_tr)
            x_te = scaler.transform(x_te)
        model = make_extra_ml_model(model_name, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_tr, y_tr)
            y_pred = np.clip(np.asarray(model.predict(x_te)).ravel(), 0.0, None)
        collect(collector, out_name, seed, tc, test_df["run"].to_numpy(int),
                test_df["VB"].to_numpy(float), y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_df["VB"].to_numpy(float)[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="I1_S12: Extra ML feature-component ablation")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    tag = "smoke_extra_ml_feature_component" if args.smoke else "extra_ml_feature_component"
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/class_I/I1/S12" / f"{ts}_{tag}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I1_S12: Extra ML feature-component ablation ===")
    log(f"smoke={args.smoke} | cases={case_scope} | models={EXTRA_ML_MODELS}")
    log(f"conditions={[c[0] for c in FEAT_CONDITIONS]}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(case_scope)].copy()
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    proc_clean = preprocess(process_df)
    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)

    pred_rows: list[dict] = []
    results: dict[str, dict[str, dict]] = {m: {} for m in EXTRA_ML_MODELS}
    t_total = time_mod.time()
    for cond_name, use_raw, use_delta, use_meta in FEAT_CONDITIONS:
        n_sensor_feats = 3 * len(SENSORS_4)
        input_dim = (n_sensor_feats if use_raw else 0) + (n_sensor_feats if use_delta else 0) + \
                    (len(META_FEATURES) if use_meta else 0)
        feature_cols = [f"f{k}" for k in range(input_dim)]
        log(f"\n=== Condition: {cond_name} (input_dim={input_dim}) ===")
        all_cases = build_sequences(raw_cache, first_run, proc_clean, use_raw, use_delta, use_meta)
        feat_df = cases_to_df(all_cases)

        for model_name in EXTRA_ML_MODELS:
            t0 = time_mod.time()
            out_name = f"{model_name}::{cond_name}"
            seed_rmses = []
            for seed in extra_model_seeds(model_name, smoke=args.smoke):
                rmse = run_ml_locv(feat_df, feature_cols, model_name, seed, pred_rows, out_name, case_scope)
                seed_rmses.append(rmse)
            results[model_name][cond_name] = {
                "mean": float(np.mean(seed_rmses)),
                "std": float(np.std(seed_rmses)),
                "seed_rmses": seed_rmses,
                "n_seed": len(seed_rmses),
            }
            log(f"  {model_name:<18} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f} "
                f"n_seed={len(seed_rmses)} [{time_mod.time() - t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="I1_S12 Extra ML Feature Components")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics[["model_type", "condition"]] = metrics["model"].str.split("::", expand=True)
    metrics.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    pd.DataFrame([
        {"model": m, "condition": c, **{k: v[k] for k in ("mean", "std", "n_seed")}}
        for m, by_cond in results.items()
        for c, v in by_cond.items()
    ]).to_csv(out_dir / "metrics" / "aggregate_rmse.csv", index=False)

    rows = metrics.set_index(["model_type", "condition"])
    for model_name in EXTRA_ML_MODELS:
        best_cond = min([c[0] for c in FEAT_CONDITIONS], key=lambda cn: rows.loc[(model_name, cn)]["rmse_mean"])
        log(f"Best {model_name}: {best_cond} ({rows.loc[(model_name, best_cond)]['rmse_mean']:.6f})")

    summary = {
        "experiment": "I1_S12_extra_ml_feature_component",
        "smoke": args.smoke,
        "conditions": [c[0] for c in FEAT_CONDITIONS],
        "models": EXTRA_ML_MODELS,
        "case_scope": case_scope,
        "results": results,
        "metrics": metrics.to_dict(orient="records"),
        "elapsed_s": round(time_mod.time() - t_total, 1),
        "timestamp": ts,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"Done in {summary['elapsed_s']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
