#!/usr/bin/env python3
"""I8_S5: HPO-best plain confirmation, current A5 (3-stat_nomean) + EXTRAPOLATED_RUNS
(C7R8) — the clean control arm for I13/I14/I15's None comparisons.

I8_S4 (2026-06-30) confirmed each model's HPO-best architecture+noise_alpha under the
OLD 4-stat/19-dim block, no C7R8. I13_S4/I14_S4/I15_S5's "None" reference values instead
used B1_S12 (FeatLSTM/FeatGRU: B1's own architecture, hidden_size=256, NO noise) and
I8_S4's original number as-is for FeatTCN (4-stat, no C7R8) — neither matches the
architecture or noise treatment the MonoReg/IMMD/Both arms actually use. This script
re-runs I8_S4's exact architecture+noise_alpha combination under the current 3-stat+C7R8
pipeline, with NO auxiliary loss at all (pure MSE) — the correct "None" arm to diff
MonoReg/IMMD/Both against.

Same I8 HPO-best hyperparameters as I13_S4/I14_S4/I15_S5's MODEL_PARAMS (identical
values, this is where those numbers came from).

Output: experiments/executions/class_I/I8/S5/{timestamp}_best_confirm_3stat/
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
from _i8_hpo_runner_3stat import fit_predict_rnn_hpo_3stat, fit_predict_tcn_hpo_3stat  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]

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
REFERENCE_PRE_A5 = {"FeatLSTM": 0.087941, "FeatGRU": 0.088087, "FeatTCN": 0.102023}  # I8_S4, old 4-stat, no C7R8
MISUSED_NONE_SO_FAR = {"FeatLSTM": 0.093037, "FeatGRU": 0.096631, "FeatTCN": 0.102023}  # B1_S12/I8_S4-old


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else 200

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I8/S5" / f"{ts}_best_confirm_3stat{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I8_S5: HPO-best plain confirmation (no aux loss), current A5(3-stat)+C7R8 ===")
    log(f"models={list(MODEL_PARAMS)} seeds={seeds}")
    log(f"pre-A5 reference (I8_S4, 4-stat, no C7R8)={REFERENCE_PRE_A5}")
    log(f"misused 'None' so far (B1_S12/I8_S4-old, wrong arch/noise)={MISUSED_NONE_SO_FAR}")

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
    results = {}
    t_total = time_mod.time()
    for model_name, p in MODEL_PARAMS.items():
        t0 = time_mod.time()
        noise_alpha = float(p["noise_alpha"])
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
                        pred = fit_predict_rnn_hpo_3stat(
                            train, all_cases[tc], model_name, sigma, device, seed,
                            hidden_size=int(p["hidden_size"]), num_layers=int(p["num_layers"]),
                            dropout=float(p["dropout"]), head_hidden=int(p["head_hidden"]),
                            lr=float(p["lr"]), weight_decay=float(p["weight_decay"]), epochs=epochs,
                        )
                    else:
                        pred = fit_predict_tcn_hpo_3stat(
                            train, all_cases[tc], sigma, device, seed,
                            n_layers=int(p["n_layers"]), channels=int(p["channels"]),
                            kernel_size=int(p["kernel_size"]), dropout=float(p["dropout"]),
                            lr=float(p["lr"]), weight_decay=float(p["weight_decay"]), epochs=epochs,
                        )
                runs = all_cases[tc]["runs"]
                collect(pred_rows, model_name, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                omask = obs_mask(tc, runs)
                if omask.sum():
                    fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
            seed_rmses.append(seed_rmse)
            log(f"  {model_name:<10} seed={seed}  RMSE={seed_rmse:.6f}")
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[model_name] = {"mean": mu, "std": sd, "seed_rmses": seed_rmses}
        log(f"  -> {model_name:<10} RMSE={mu:.6f}±{sd:.6f}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="I8_S5: HPO-best plain 3-stat VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY ===")
    for m, r in results.items():
        log(f"  {m:<10} RMSE={r['mean']:.6f}±{r['std']:.6f}  (pre-A5={REFERENCE_PRE_A5[m]}, "
            f"misused-None={MISUSED_NONE_SO_FAR[m]})")

    summary = {
        "experiment": "I8_S5_best_confirm_3stat",
        "models": list(MODEL_PARAMS), "seeds": seeds,
        "model_params": MODEL_PARAMS, "results": results,
        "reference_pre_a5": REFERENCE_PRE_A5, "misused_none_so_far": MISUSED_NONE_SO_FAR,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
