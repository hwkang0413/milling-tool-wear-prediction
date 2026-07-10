#!/usr/bin/env python3
"""I28_S1: Cumulative Increment Consistency (CIC) drift loss — 4-arm ablation.

User-proposed loss (2026-07-10) targeting the late-run drift problem: small per-run
increment errors that share the same sign accumulate across a case's run sequence.
L = MSE + lambda_delta*L_delta + lambda_drift*L_drift (fixed lambdas, no DWA — see
configs/techniques/cic_drift_loss.yaml). Unlike MonoReg (I14, label-free ranking on
own predictions), this loss uses each training case's own real VB labels directly,
same as MSE — the held-out test case is never involved during training.

Same I8 HPO-best architecture/hyperparameters/noise_alpha and 3-stat+C7R8 pipeline as
I14/I15/I25/I26, for direct comparability. 3 models (FeatLSTM/FeatGRU/FeatTCN).

Arms:
  - none        : I8_S5 reference (reused, not retrained)
  - delta_only  : lambda_delta=0.3, lambda_drift=0.0
  - drift_only  : lambda_delta=0.0, lambda_drift=0.3
  - both        : lambda_delta=0.3, lambda_drift=0.3  (user's final proposed form)

Output: experiments/executions/class_I/I28/S1/{timestamp}_cic_drift_loss_ablation/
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
import torch
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, build_raw_cases, preprocess, compute_sigma, obs_mask,
)
from _i28_cic_drift_runner_3stat import fit_predict_rnn_cic, fit_predict_tcn_cic  # noqa: E402
from _configs import load_technique_config  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]

# Identical I8 HPO-best hyperparameters/noise_alpha as I14_S4/S5 (only loss terms differ)
MODEL_PARAMS = {
    "FeatLSTM": dict(kind="rnn", hidden_size=64, num_layers=4, dropout=0.19817977374853749,
                     head_hidden=128, lr=0.003310704753633179, weight_decay=0.0005849744274292497,
                     noise_alpha=0.2),
    "FeatGRU": dict(kind="rnn", hidden_size=128, num_layers=2, dropout=0.10250332782519057,
                    head_hidden=32, lr=0.0010802651928861684, weight_decay=1.584086778692536e-05,
                    noise_alpha=0.25),
    "FeatTCN": dict(kind="tcn", n_layers=5, channels=32, kernel_size=7, dropout=0.07249571668026032,
                    lr=0.0009913742383539253, weight_decay=6.335982905058639e-05, noise_alpha=0.2),
}
NONE_ARM = {"FeatLSTM": 0.086826, "FeatGRU": 0.089260, "FeatTCN": 0.101128}  # I8_S5 actual result
# NOTE (2026-07-10 correction): earlier version of this constant used 0.093037/0.096631/0.102023,
# which is run_I8_S5_best_confirm_3stat.py's own MISUSED_NONE_SO_FAR (wrong architecture/no-noise
# reference, inherited uncritically from I14_S5's NONE_ARM) — NOT that script's actual HPO-best+
# noise_alpha result. Fixed values are read directly from that script's own executed summary.json:
# experiments/executions/class_I/I8/S5/2026-07-08_195459_best_confirm_3stat/logs/summary.json
MONOREG_TRAINONLY_ARM = {"FeatLSTM": 0.086718, "FeatGRU": 0.088863, "FeatTCN": 0.101110}  # I14_S5, for context


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else 200

    cfg = load_technique_config("cic_drift_loss")
    arms = cfg["arms"]

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I28/S1" / f"{ts}_cic_drift_loss_ablation{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I28_S1: CIC drift loss ablation (none/delta_only/drift_only/both), A5(3-stat)+C7R8 ===")
    log(f"models={list(MODEL_PARAMS)} seeds={seeds} arms={list(arms)}")
    log(f"hyperparameters={cfg['hyperparameters']}")
    log(f"None(I8_S5)={NONE_ARM}  MonoReg-trainonly(I14_S5, reference only)={MONOREG_TRAINONLY_ARM}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)
    log(f"Clean cases: {len(all_cases)} (C7R8 included)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows = []
    results: dict[str, dict] = {}
    t_total = time_mod.time()
    train_arms = {k: v for k, v in arms.items() if k != "none"}

    for model_name, p in MODEL_PARAMS.items():
        noise_alpha = float(p["noise_alpha"])
        results[model_name] = {}
        for arm_name, arm_cfg in train_arms.items():
            t0 = time_mod.time()
            lambda_delta = float(arm_cfg["lambda_delta"])
            lambda_drift = float(arm_cfg["lambda_drift"])
            seed_rmses = []
            for seed in seeds:
                fold_rmses = []
                for tc in CASE_SCOPE:
                    if tc not in all_cases:
                        continue
                    train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                    sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if p["kind"] == "rnn":
                            pred = fit_predict_rnn_cic(
                                train, all_cases[tc], model_name, sigma, device, seed,
                                hidden_size=int(p["hidden_size"]), num_layers=int(p["num_layers"]),
                                dropout=float(p["dropout"]), head_hidden=int(p["head_hidden"]),
                                lr=float(p["lr"]), weight_decay=float(p["weight_decay"]),
                                lambda_delta=lambda_delta, lambda_drift=lambda_drift, epochs=epochs,
                            )
                        else:
                            pred = fit_predict_tcn_cic(
                                train, all_cases[tc], sigma, device, seed,
                                n_layers=int(p["n_layers"]), channels=int(p["channels"]),
                                kernel_size=int(p["kernel_size"]), dropout=float(p["dropout"]),
                                lr=float(p["lr"]), weight_decay=float(p["weight_decay"]),
                                lambda_delta=lambda_delta, lambda_drift=lambda_drift, epochs=epochs,
                            )
                    runs = all_cases[tc]["runs"]
                    collect(pred_rows, f"{model_name}_{arm_name}", seed, tc, runs,
                            all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                    omask = obs_mask(tc, runs)
                    if omask.sum():
                        fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
                seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
                seed_rmses.append(seed_rmse)
                log(f"  {model_name:<10} {arm_name:<12} seed={seed}  RMSE={seed_rmse:.6f}")
            mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
            results[model_name][arm_name] = {"mean": mu, "std": sd, "seed_rmses": seed_rmses}
            log(f"  -> {model_name:<10} {arm_name:<12} RMSE={mu:.6f}±{sd:.6f}  "
                f"(None={NONE_ARM[model_name]})  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I28_S1: CIC Drift Loss Ablation VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY (None(I8_S5) / delta_only / drift_only / both) ===")
    for m in MODEL_PARAMS:
        line = f"  {m:<10} None={NONE_ARM[m]:.6f}"
        for arm_name in train_arms:
            r = results[m][arm_name]
            delta_pct = (r["mean"] - NONE_ARM[m]) / NONE_ARM[m] * 100
            line += f"  {arm_name}={r['mean']:.6f}±{r['std']:.6f}({delta_pct:+.1f}%)"
        log(line)

    summary = {
        "experiment": "I28_S1_cic_drift_loss_ablation",
        "models": list(MODEL_PARAMS), "seeds": seeds, "arms": list(arms),
        "hyperparameters": cfg["hyperparameters"], "model_params": MODEL_PARAMS,
        "results": results, "none_arm_i8_s5": NONE_ARM,
        "monoreg_trainonly_arm_i14_s5_reference": MONOREG_TRAINONLY_ARM,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
