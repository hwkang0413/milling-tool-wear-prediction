#!/usr/bin/env python3
"""E7_S4: Mo et al. (2023) S-DNN — 4-base stacking ensemble + Ridge-Adaboost meta-model.

4 base learners (plain RNN/GRU/LSTM, 1-layer/32-unit + 1D-CNN 128->64->32, paper's own
Table 9 NASA hyperparameters) combined via 5-fold stacking: out-of-fold predictions on
the 11 fixed-split train cases become a 4-dim meta-feature per run, fed to a
Ridge-based AdaBoost meta-model (paper's own best-of-8 meta-model choice, Table 6).
No cumulative descriptor (already found NEGATIVE in this project's E3_S1). See
configs/techniques/mo2023_sdnn_stacking.yaml for full mechanism/deviations.

Protocol: paper's own fixed split (train=11 cases, test={11,12,15,16}) — same split as
E7_S3(benchmark2026), NOT this project's LOCV-15.

Output: experiments/executions/class_E/E7/S4/{timestamp}_mo2023_sdnn_stacking/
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
from sklearn.ensemble import AdaBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, INPUT_DIM, build_raw_cases, preprocess,
    obs_mask, raw_to_delta_meta,
)
from _fixed_split_protocol import FIXED_SPLIT_TEST_CASES, fixed_split_train_cases  # noqa: E402
from _mo2023_sdnn_base_nets import fit_predict_rnn_base, fit_predict_cnn_base  # noqa: E402
from _configs import load_technique_config  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
BASE_NAMES = ["RNN", "GRU", "LSTM", "CNN"]

_cfg = load_technique_config("mo2023_sdnn_stacking")
_hp = _cfg["hyperparameters"]
N_FOLDS = int(_hp["n_stacking_folds"])
LR = float(_hp["lr"])
EPOCHS_DEFAULT = int(_hp["epochs"])
REF_LSTM_RMSE = 0.0643  # paper Table 11, NASA Case2, LSTM alone, same fixed split


def fit_predict_base(name: str, train_seqs, train_vb, test_seq, device, seed, epochs):
    if name == "CNN":
        return fit_predict_cnn_base(train_seqs, train_vb, test_seq, device, seed, epochs, LR, INPUT_DIM)
    return fit_predict_rnn_base(name, train_seqs, train_vb, test_seq, device, seed, epochs, LR, INPUT_DIM)


def make_folds(case_ids: list[int], n_folds: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    shuffled = list(case_ids)
    rng.shuffle(shuffled)
    return [shuffled[i::n_folds] for i in range(n_folds)]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS_DEFAULT

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_E/E7/S4" / f"{ts}_mo2023_sdnn_stacking{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E7_S4: Mo 2023 S-DNN stacking (RNN/GRU/LSTM/CNN + Ridge-Adaboost meta), fixed-split ===")
    log(f"test_cases(fixed)={FIXED_SPLIT_TEST_CASES} n_folds={N_FOLDS} seeds={seeds} epochs={epochs}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)

    train_ids = fixed_split_train_cases(CASE_SCOPE)
    test_ids = [c for c in FIXED_SPLIT_TEST_CASES if c in all_cases]
    log(f"train_cases={sorted(train_ids)} ({len(train_ids)})  test_cases={sorted(test_ids)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    feats = {c: raw_to_delta_meta(all_cases[c]["raw"], all_cases[c]["meta"]) for c in CASE_SCOPE if c in all_cases}

    pred_rows = []
    seed_results = {"S_DNN_stacked": [], **{f"{n}_alone": [] for n in BASE_NAMES}}
    t0 = time_mod.time()
    for seed in seeds:
        # --- 5-fold stacking on train cases: build OOF meta-features ---
        folds = make_folds(train_ids, N_FOLDS, seed)
        oof_meta = {name: {} for name in BASE_NAMES}  # name -> case -> pred array
        for k in range(N_FOLDS):
            held_out = folds[k]
            if not held_out:
                continue
            fold_train_ids = [c for c in train_ids if c not in held_out]
            fold_train_seqs = [feats[c] for c in fold_train_ids]
            fold_train_vb = [all_cases[c]["vb"] for c in fold_train_ids]
            for name in BASE_NAMES:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for tc in held_out:
                        pred = fit_predict_base(name, fold_train_seqs, fold_train_vb, feats[tc], device, seed, epochs)
                        oof_meta[name][tc] = pred

        # --- meta-model training data: OOF 4-dim features -> true VB (observed rows only) ---
        X_meta, y_meta = [], []
        for c in train_ids:
            omask = obs_mask(c, all_cases[c]["runs"])
            row_feats = np.stack([oof_meta[name][c] for name in BASE_NAMES], axis=1)  # [L,4]
            X_meta.append(row_feats[omask])
            y_meta.append(all_cases[c]["vb"][omask])
        X_meta = np.concatenate(X_meta, axis=0)
        y_meta = np.concatenate(y_meta, axis=0)
        meta_model = AdaBoostRegressor(estimator=Ridge(), n_estimators=26, random_state=seed).fit(X_meta, y_meta)

        # --- final base models trained on ALL train cases, applied to test cases ---
        final_train_seqs = [feats[c] for c in train_ids]
        final_train_vb = [all_cases[c]["vb"] for c in train_ids]
        test_base_preds = {name: {} for name in BASE_NAMES}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in BASE_NAMES:
                for tc in test_ids:
                    pred = fit_predict_base(name, final_train_seqs, final_train_vb, feats[tc], device, seed, epochs)
                    test_base_preds[name][tc] = pred

        case_rmses = {"S_DNN_stacked": [], **{f"{n}_alone": [] for n in BASE_NAMES}}
        for tc in test_ids:
            runs = all_cases[tc]["runs"]
            omask = obs_mask(tc, runs)
            vb_true = all_cases[tc]["vb"]
            test_meta_X = np.stack([test_base_preds[name][tc] for name in BASE_NAMES], axis=1)
            stacked_pred = np.clip(meta_model.predict(test_meta_X), 0.0, None)
            collect(pred_rows, "S_DNN_stacked", seed, tc, runs, vb_true, stacked_pred, NON_OBSERVED_RUNS)
            if omask.sum():
                case_rmses["S_DNN_stacked"].append(float(np.sqrt(mean_squared_error(vb_true[omask], stacked_pred[omask]))))
            for name in BASE_NAMES:
                p = test_base_preds[name][tc]
                collect(pred_rows, f"{name}_alone", seed, tc, runs, vb_true, p, NON_OBSERVED_RUNS)
                if omask.sum():
                    case_rmses[f"{name}_alone"].append(float(np.sqrt(mean_squared_error(vb_true[omask], p[omask]))))

        for key in seed_results:
            seed_results[key].append(float(np.mean(case_rmses[key])))
        log(f"  seed={seed}  " + "  ".join(f"{k}={seed_results[k][-1]:.6f}" for k in seed_results))

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="E7_S4: Mo2023 S-DNN Stacking VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY ===")
    results = {}
    for key, vals in seed_results.items():
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        results[key] = {"mean": mu, "std": sd, "seed_rmses": vals}
        log(f"  {key:<18} RMSE={mu:.6f}±{sd:.6f}")
    log(f"  Paper's own LSTM-alone reference (same fixed split) = {REF_LSTM_RMSE:.6f}")
    log(f"  Our LSTM_alone vs paper: {(results['LSTM_alone']['mean']-REF_LSTM_RMSE)/REF_LSTM_RMSE*100:+.2f}%")

    summary = {
        "experiment": "E7_S4_mo2023_sdnn_stacking",
        "protocol": "fixed_split", "test_cases": test_ids, "n_folds": N_FOLDS,
        "seeds": seeds, "epochs": epochs,
        "results": results, "paper_reference_lstm_rmse": REF_LSTM_RMSE,
        "elapsed_s": round(time_mod.time() - t0, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
