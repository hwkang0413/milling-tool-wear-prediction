#!/usr/bin/env python3
"""B1_S15: extra run-independent ML baselines under the official 3-stat protocol.

Adds three sklearn baselines requested after B1_S12:
  ExtraTrees, GradientBoosting, KNN

Same data/control path as I5_S2/B1_S12 for hand-crafted models:
3-stat_nomean Delta+Meta, AC+vT+vS+aS, EXTRAPOLATED_RUNS, LOCV-15,
observed-VB-only RMSE. Test folds are clean; no feature noise is applied here.

Output: experiments/executions/class_B/B1/S15/<ts>_extra_ml_baselines/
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
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, SENSORS, NON_OBSERVED_RUNS, INPUT_DIM,
    build_raw_cases, preprocess, raw_to_delta_meta, obs_mask,
)


def build_flat(train_cases: dict[int, dict]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for info in train_cases.values():
        xs.append(raw_to_delta_meta(info["raw"], info["meta"]))
        ys.append(info["vb"])
    return np.vstack(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def fit_predict_model(model_name: str, train_cases: dict[int, dict], test_case: dict, seed: int) -> np.ndarray:
    x_tr, y_tr = build_flat(train_cases)
    x_te = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    if model_name in EXTRA_ML_NEEDS_SCALE:
        scaler = StandardScaler().fit(x_tr)
        x_tr = scaler.transform(x_tr)
        x_te = scaler.transform(x_te)
    model = make_extra_ml_model(model_name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x_tr, y_tr)
        return np.clip(np.asarray(model.predict(x_te)).ravel(), 0.0, None)


def run_locv(cases: dict[int, dict], model_name: str, seed: int, collector: list[dict]) -> float:
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in CASE_SCOPE if c != tc and c in cases}
        test_case = cases[tc]
        pred = fit_predict_model(model_name, train, test_case, seed)
        runs = test_case["runs"]
        collect(collector, model_name, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="B1_S15: Extra ML baselines")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    tag = "smoke_extra_ml_baselines" if args.smoke else "extra_ml_baselines"
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/class_B/B1/S15" / f"{ts}_{tag}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B1_S15: Extra ML baselines (ExtraTrees/GradientBoosting/KNN) ===")
    log(f"smoke={args.smoke} | cases={case_scope} | INPUT_DIM={INPUT_DIM}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(case_scope)].copy()
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    cases = build_raw_cases(signal_df, preprocess(process_df))
    log(f"Cases built: {len(cases)} | run counts={ {c: cases[c]['n_runs'] for c in cases} }")

    pred_rows: list[dict] = []
    model_seed_results: dict[str, list[float]] = {}
    t0 = time_mod.time()
    for model_name in EXTRA_ML_MODELS:
        model_seed_results[model_name] = []
        for seed in extra_model_seeds(model_name, smoke=args.smoke):
            rmse = run_locv(cases, model_name, seed, pred_rows)
            model_seed_results[model_name].append(rmse)
            log(f"{model_name:<18} seed={seed} RMSE={rmse:.6f}")
        vals = model_seed_results[model_name]
        log(f"{model_name:<18} mean={float(np.mean(vals)):.6f} std={float(np.std(vals)):.6f}")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures", title="B1_S15 Extra ML Baselines", models=EXTRA_ML_MODELS)

    summary = {
        "experiment": "B1_S15_extra_ml_baselines",
        "smoke": args.smoke,
        "models": EXTRA_ML_MODELS,
        "case_scope": case_scope,
        "input_dim": INPUT_DIM,
        "model_seed_results": model_seed_results,
        "metrics": metrics.to_dict(orient="records"),
        "elapsed_sec": round(time_mod.time() - t0, 1),
        "timestamp": ts,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"Done in {summary['elapsed_sec']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
