#!/usr/bin/env python3
"""I14_S8: MonoReg train-only DWA ablation.

Keeps MonoReg itself fixed:
  - train-only target
  - margin=0.05
  - run-distance pair weight

Only the MSE/MonoReg loss weighting changes:
  - alpha=0 reference: mse_only from I8_S5
  - fixed alpha: loss = MSE + alpha * MonoReg
  - DWA reference: full_trainonly from I14_S5

The alpha=1.0 fixed-weight arm is reused from I14_S7 fixed_equal_loss when available.
New arms default to alpha in {0.1, 0.25, 0.5, 2.0, 4.0}.

Output: experiments/executions/class_I/I14/S8/{timestamp}_monoreg_trainonly_dwa_ablation/
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE,
    NON_OBSERVED_RUNS,
    SENSORS,
    build_raw_cases,
    compute_sigma,
    obs_mask,
    preprocess,
)
from _artifacts import collect, locv_metrics_from_predictions  # noqa: E402
from run_I14_S7_monoreg_trainonly_ablation import (  # noqa: E402
    FULL_REF_PREDICTIONS,
    MODEL_PARAMS,
    MONO_MARGIN,
    MSE_REF_PREDICTIONS,
    fit_predict_rnn_ablation,
    fit_predict_tcn_ablation,
)

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
S7_FIXED_ALPHA1_PREDICTIONS = (
    ROOT / "experiments/executions/class_I/I14/S7/"
    "2026-07-10_110521_monoreg_trainonly_ablation/metrics/predictions.csv"
)


def label_reference(path: Path, source_arm: str, target_arm: str, models: list[str], seeds: list[int]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "::" in str(df["model"].iloc[0]):
        df = df[df["model"].isin([f"{m}::{source_arm}" for m in models])].copy()
        df["model"] = df["model"].str.split("::", n=1).str[0]
    else:
        df = df[df["model"].isin(models)].copy()
    df = df[df["seed"].isin(seeds)].copy()
    df["model"] = df["model"].map(lambda m: f"{m}::{target_arm}")
    return df


def split_model_arm(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    parts = out["model"].str.split("::", n=1, expand=True)
    out.insert(0, "base_model", parts[0])
    out.insert(1, "arm", parts[1])
    return out.drop(columns=["model"])


def add_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in metrics.groupby("base_model", sort=False):
        g = g.copy()
        mse = float(g.loc[g["arm"] == "alpha_0_mse", "rmse_mean"].iloc[0])
        dwa = float(g.loc[g["arm"] == "dwa_full_trainonly", "rmse_mean"].iloc[0])
        g["delta_vs_mse"] = g["rmse_mean"] - mse
        g["delta_vs_dwa"] = g["rmse_mean"] - dwa
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)

    def order_key(arm: str) -> float:
        if arm == "alpha_0_mse":
            return 0.0
        if arm.startswith("alpha_"):
            try:
                return float(arm.removeprefix("alpha_"))
            except ValueError:
                return 99.0
        if arm == "dwa_full_trainonly":
            return 100.0
        return 99.0

    out["_ord"] = out["arm"].map(order_key)
    return out.sort_values(["base_model", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", nargs="+", choices=list(MODEL_PARAMS), default=list(MODEL_PARAMS))
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.25, 0.5, 2.0, 4.0])
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS
    alphas = [float(a) for a in args.alphas]
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I14/S8" / f"{ts}_monoreg_trainonly_dwa_ablation{suffix}"
    for sub in ("metrics", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I14_S8: MonoReg train-only DWA ablation ===")
    log(f"models={args.models} fixed_alphas={alphas} seeds={seeds} epochs={epochs}")
    log("Fixed-alpha loss: MSE + alpha * MonoReg")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    all_cases = build_raw_cases(signal_df, preprocess(process_df))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Clean cases={len(all_cases)} device={device}")

    ref_frames = [
        label_reference(MSE_REF_PREDICTIONS, "mse_only", "alpha_0_mse", args.models, seeds),
        label_reference(FULL_REF_PREDICTIONS, "full_trainonly", "dwa_full_trainonly", args.models, seeds),
    ]
    if not args.smoke and S7_FIXED_ALPHA1_PREDICTIONS.exists() and 1.0 not in alphas:
        ref_frames.append(
            label_reference(
                S7_FIXED_ALPHA1_PREDICTIONS,
                "fixed_equal_loss",
                "alpha_1",
                args.models,
                seeds,
            )
        )
        log(f"Reused fixed alpha=1.0 from {S7_FIXED_ALPHA1_PREDICTIONS}")

    pred_rows: list[dict] = []
    results: dict[str, dict] = {}
    t_total = time_mod.time()

    for alpha in alphas:
        arm_name = f"alpha_{alpha:g}"
        arm_cfg = {
            "margin": MONO_MARGIN,
            "pair_weight": "distance",
            "loss_weight": "fixed_alpha",
            "mono_alpha": alpha,
        }
        log(f"\n[{arm_name}] loss = MSE + {alpha:g} * MonoReg")
        for model_name in args.models:
            p = MODEL_PARAMS[model_name]
            seed_rmses = []
            t0 = time_mod.time()
            for seed in seeds:
                fold_rmses = []
                for tc in CASE_SCOPE:
                    if tc not in all_cases:
                        continue
                    train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                    sigma = compute_sigma(train, float(p["noise_alpha"])) if float(p["noise_alpha"]) > 0 else None
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if p["kind"] == "rnn":
                            pred = fit_predict_rnn_ablation(
                                train,
                                all_cases[tc],
                                model_name,
                                sigma,
                                device,
                                seed,
                                arm_cfg,
                                hidden_size=int(p["hidden_size"]),
                                num_layers=int(p["num_layers"]),
                                dropout=float(p["dropout"]),
                                head_hidden=int(p["head_hidden"]),
                                lr=float(p["lr"]),
                                weight_decay=float(p["weight_decay"]),
                                epochs=epochs,
                            )
                        else:
                            pred = fit_predict_tcn_ablation(
                                train,
                                all_cases[tc],
                                sigma,
                                device,
                                seed,
                                arm_cfg,
                                n_layers=int(p["n_layers"]),
                                channels=int(p["channels"]),
                                kernel_size=int(p["kernel_size"]),
                                dropout=float(p["dropout"]),
                                lr=float(p["lr"]),
                                weight_decay=float(p["weight_decay"]),
                                epochs=epochs,
                            )
                    runs = all_cases[tc]["runs"]
                    collect(pred_rows, f"{model_name}::{arm_name}", seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                    omask = obs_mask(tc, runs)
                    if omask.sum():
                        fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
                seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
                seed_rmses.append(seed_rmse)
                log(f"  {model_name:<10} seed={seed} RMSE={seed_rmse:.6f}")
            key = f"{model_name}::{arm_name}"
            results[key] = {
                "mean": float(np.mean(seed_rmses)),
                "std": float(np.std(seed_rmses)),
                "seed_rmses": seed_rmses,
            }
            log(f"  -> {model_name:<10} {arm_name:<10} RMSE={results[key]['mean']:.6f}±{results[key]['std']:.6f} [{time_mod.time()-t0:.0f}s]")

    pred_df = pd.concat(ref_frames + [pd.DataFrame(pred_rows)], ignore_index=True)
    pred_df.to_csv(out_dir / "metrics" / "predictions.csv", index=False)
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    summary_df = add_deltas(split_model_arm(metrics))
    summary_df.to_csv(out_dir / "metrics" / "dwa_ablation_summary.csv", index=False)

    log("\n=== SUMMARY (RMSE mean±std, lower is better) ===")
    for model_name in args.models:
        for _, row in summary_df[summary_df["base_model"] == model_name].iterrows():
            log(
                f"  {model_name:<10} {row['arm']:<20} "
                f"{row['rmse_mean']:.6f}±{row['rmse_std']:.6f} "
                f"ΔMSE={row['delta_vs_mse']:+.6f} ΔDWA={row['delta_vs_dwa']:+.6f}"
            )

    summary = {
        "experiment": "I14_S8_monoreg_trainonly_dwa_ablation",
        "models": args.models,
        "seeds": seeds,
        "epochs": epochs,
        "fixed_alphas": alphas,
        "new_arm_results": results,
        "reference_predictions": {
            "alpha_0_mse": str(MSE_REF_PREDICTIONS),
            "alpha_1": str(S7_FIXED_ALPHA1_PREDICTIONS),
            "dwa_full_trainonly": str(FULL_REF_PREDICTIONS),
        },
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
