#!/usr/bin/env python3
"""I14_S4: Run-order MonoReg, current A5 (3-stat_nomean) + EXTRAPOLATED_RUNS (C7R8),
extended to all 3 Run-level Sequential models (FeatLSTM, FeatGRU, FeatTCN).

I14_S3 (honest, no Case1 exception) only covered FeatGRU under the old 4-stat/19-dim
block with no C7R8. This re-runs MonoReg for all three Run-level Sequential models
(FeatLSTM/FeatGRU/FeatTCN) under the current official protocol, using each model's
I8 HPO-best architecture/hyperparameters unchanged (only the feature pipeline changes:
3-stat + C7R8). FeatTCN + MonoReg has never been run before at all — I14 originally
only had FeatLSTM/FeatGRU scripts.

honest only (no MONO_EXCLUDED_CASES) — the Case1 exception was retired as look-ahead
bias (feedback_no_test_informed_locv_exceptions).

Reference anchors (pre-A5-change, no C7R8, honest): FeatGRU(I14_S3)=0.085404,
FeatLSTM was never run under MonoReg-only before (I15's IMMD+MonoReg covered it,
0.084666) — FeatTCN+MonoReg never run before at all.

Output: experiments/executions/class_I/I14/S4/{timestamp}_monoreg_3models_3stat/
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
from _i14_monoreg_runner_3stat import (  # noqa: E402
    fit_predict_rnn_monoreg_3stat, fit_predict_tcn_monoreg_3stat, MONO_MARGIN, MONO_TAU_D, EXCLUDED_CASES,
)
from _i14_monoreg_runner import DWA_TAU  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]

# I8 HPO-best params per model (unchanged — same architecture/hparams as pre-A5-change I14/I15)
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
REFERENCE_ANCHORS_PRE_A5 = {
    "FeatGRU": 0.085404,   # I14_S3, honest, 4-stat, no C7R8
    "FeatLSTM": None,      # MonoReg-only never run standalone pre-A5 (only via I15 IMMD+MonoReg)
    "FeatTCN": None,       # never run before at all
}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global SEEDS
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else 200

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I14/S4" / f"{ts}_monoreg_3models_3stat{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I14_S4: MonoReg, 3 Run-sequential models, current A5(3-stat)+C7R8 ===")
    log(f"models={list(MODEL_PARAMS)} seeds={seeds} excluded_cases={EXCLUDED_CASES} (honest)")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)   # 3-stat build_raw_cases assumed via imported preprocess; C7R8 included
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
                        pred = fit_predict_rnn_monoreg_3stat(
                            train, all_cases[tc], tc, model_name, sigma, device, seed,
                            hidden_size=int(p["hidden_size"]), num_layers=int(p["num_layers"]),
                            dropout=float(p["dropout"]), head_hidden=int(p["head_hidden"]),
                            lr=float(p["lr"]), weight_decay=float(p["weight_decay"]), epochs=epochs,
                        )
                    else:
                        pred = fit_predict_tcn_monoreg_3stat(
                            train, all_cases[tc], tc, sigma, device, seed,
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
        anchor = REFERENCE_ANCHORS_PRE_A5.get(model_name)
        log(f"  -> {model_name:<10} RMSE={mu:.6f}±{sd:.6f}  (pre-A5 anchor={anchor})  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="I14_S4: MonoReg 3-model 3-stat VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY ===")
    for m, r in results.items():
        log(f"  {m:<10} RMSE={r['mean']:.6f}±{r['std']:.6f}")

    summary = {
        "experiment": "I14_S4_monoreg_3models_3stat",
        "models": list(MODEL_PARAMS), "seeds": seeds, "excluded_cases": sorted(EXCLUDED_CASES),
        "model_params": MODEL_PARAMS, "results": results,
        "reference_anchors_pre_a5": REFERENCE_ANCHORS_PRE_A5,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
