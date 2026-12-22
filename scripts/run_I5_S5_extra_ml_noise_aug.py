#!/usr/bin/env python3
"""I5_S5: feature noise augmentation for extra ML baselines.

Runs the I5_S2 noise-augmentation grid for:
  ExtraTrees, GradientBoosting, KNN

Same official 3-stat Delta+Meta input, same alpha arms, same train-only noise
mechanics as I5_S2. Test folds are always clean.

Output: experiments/executions/class_I/I5/S5/<ts>_extra_ml_noise_aug/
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
    CASE_SCOPE, SENSORS, NON_OBSERVED_RUNS, INPUT_DIM, ALPHA_CONDITIONS,
    build_raw_cases, preprocess, compute_sigma, build_noisy_flat, raw_to_delta_meta, obs_mask,
)


def fit_predict_model(
    model_name: str,
    train_cases: dict[int, dict],
    test_case: dict,
    sigma: np.ndarray | None,
    seed: int,
    rng: np.random.Generator,
) -> np.ndarray:
    x_tr, y_tr = build_noisy_flat(train_cases, sigma, rng)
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


def run_locv_model(
    cases: dict[int, dict],
    model_name: str,
    arm_name: str,
    alpha: float | None,
    seed: int,
    collector: list[dict],
    case_scope: list[int],
) -> float:
    rng = np.random.default_rng(seed)
    rmses = []
    collect_key = f"{model_name}::{arm_name}"
    for tc in case_scope:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in case_scope if c != tc and c in cases}
        test_case = cases[tc]
        sigma = compute_sigma(train, alpha) if alpha is not None else None
        pred = fit_predict_model(model_name, train, test_case, sigma, seed, rng)
        runs = test_case["runs"]
        collect(collector, collect_key, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="I5_S5: Extra ML noise augmentation")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    alphas = [0.15] if args.smoke else ALPHA_CONDITIONS
    arms: dict[str, float | None] = {"Baseline": None}
    for a in alphas:
        arms[f"NoiseAug_a{int(a * 100):02d}"] = a

    tag = "smoke_extra_ml_noise_aug" if args.smoke else "extra_ml_noise_aug"
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/class_I/I5/S5" / f"{ts}_{tag}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I5_S5: Extra ML feature noise augmentation ===")
    log(f"smoke={args.smoke} | cases={case_scope} | models={EXTRA_ML_MODELS} | arms={list(arms)}")
    log(f"INPUT_DIM={INPUT_DIM}; noise target=raw_features_before_delta; test=clean")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(case_scope)].copy()
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    cases = build_raw_cases(signal_df, preprocess(process_df))
    log(f"Cases built: {len(cases)} | run counts={ {c: cases[c]['n_runs'] for c in cases} }")

    pred_rows: list[dict] = []
    model_arm_results: dict[str, dict[str, dict]] = {m: {} for m in EXTRA_ML_MODELS}
    t_total = time_mod.time()
    for model_name in EXTRA_ML_MODELS:
        log(f"\n=== Model: {model_name} ===")
        for arm_name, alpha in arms.items():
            seed_rmses = []
            for seed in extra_model_seeds(model_name, smoke=args.smoke):
                rmse = run_locv_model(cases, model_name, arm_name, alpha, seed, pred_rows, case_scope)
                seed_rmses.append(rmse)
                log(f"  {arm_name:<16} seed={seed} RMSE={rmse:.6f}")
            model_arm_results[model_name][arm_name] = {
                "mean": float(np.mean(seed_rmses)),
                "std": float(np.std(seed_rmses)),
                "seed_rmses": seed_rmses,
                "n_seed": len(seed_rmses),
            }
            log(f"  -> {arm_name:<16} mean={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics[["model_type", "arm"]] = metrics["model"].str.split("::", expand=True)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures", title="I5_S5 Extra ML Noise Augmentation")

    rows = metrics.set_index(["model_type", "arm"])
    for model_name in EXTRA_ML_MODELS:
        best_arm = min(arms, key=lambda arm: rows.loc[(model_name, arm)]["rmse_mean"])
        log(f"Best {model_name}: {best_arm} ({rows.loc[(model_name, best_arm)]['rmse_mean']:.6f})")

    summary = {
        "experiment": "I5_S5_extra_ml_noise_aug",
        "smoke": args.smoke,
        "models": EXTRA_ML_MODELS,
        "arms": list(arms),
        "case_scope": case_scope,
        "input_dim": INPUT_DIM,
        "noise_target": "raw_features_before_delta",
        "test_input": "clean",
        "model_arm_results": model_arm_results,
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
