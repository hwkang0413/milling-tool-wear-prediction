#!/usr/bin/env python3
"""E7_S3: "A Reproducible Benchmark for Tool Wear Prediction Using NASA Milling
Dataset" (AAIML 2026) — ExtraTrees-imputation + MI-feature-selection + LSTM.

Reuses this project's fixed 4-sensor Delta+Meta 3-stat 15-dim representation (paper's
own 72-feature/6-sensor description has an internal arithmetic inconsistency per
research pass — see configs/techniques/benchmark2026_extratrees_lstm.yaml) and applies
their two distinguishing techniques on top:
  1. MI (mutual_info_regression) SelectKBest(k=10) feature subset, fit on observed-VB
     train rows only.
  2. ExtraTrees-based imputation of NON_OBSERVED_RUNS labels for TRAIN cases (fit
     ExtraTreesRegressor(features -> VB) on observed train rows, predict onto the
     project's own NON_OBSERVED_RUNS positions) instead of this project's usual
     linear-interpolation fill.

Protocol: paper's own FIXED single split (train=11 cases, test={11,12,15,16}), not
this project's LOCV-15 — see scripts/_fixed_split_protocol.py. Evaluation is
observed-VB-only on the 4 test cases (per this project's standing policy), 5-seed
(paper used 15-seed).

Output: experiments/executions/class_E/E7/S3/{timestamp}_benchmark2026_extratrees_lstm/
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
import torch.nn as nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_regression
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
from _configs import load_technique_config  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
GRAD_CLIP = 1.0

_cfg = load_technique_config("benchmark2026_extratrees_lstm")
_hp = _cfg["hyperparameters"]
MI_TOP_K = int(_hp["mi_top_k"])
HIDDEN_SIZE = int(_hp["hidden_size"])
HEAD_HIDDEN = int(_hp["head_hidden"])
LR = float(_hp["lr"])
DROPOUT = float(_hp["dropout"])
REF_RMSE = 0.0968  # paper's own fixed-split, 15-seed


class ExtraTreesLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, head_hidden: int, dropout: float) -> None:
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_size, num_layers=2, batch_first=True,
                           dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden_size, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


def build_mi_and_impute(train_cases: dict) -> tuple[np.ndarray, ExtraTreesRegressor, dict]:
    """MI top-k feature indices (fit on observed rows) + ExtraTrees imputer (fit on
    observed rows) + imputed vb per train case (NON_OBSERVED_RUNS positions replaced)."""
    X_obs, y_obs = [], []
    all_feats = {}
    for c, info in train_cases.items():
        feats = raw_to_delta_meta(info["raw"], info["meta"])
        all_feats[c] = feats
        omask = obs_mask(c, info["runs"])
        X_obs.append(feats[omask])
        y_obs.append(info["vb"][omask])
    X_obs = np.concatenate(X_obs, axis=0)
    y_obs = np.concatenate(y_obs, axis=0)

    mi_selector = SelectKBest(mutual_info_regression, k=MI_TOP_K).fit(X_obs, y_obs)
    top_idx = np.argsort(mi_selector.scores_)[::-1][:MI_TOP_K]
    top_idx = np.sort(top_idx)

    et = ExtraTreesRegressor(n_estimators=200, random_state=0, n_jobs=4).fit(X_obs, y_obs)

    imputed_vb = {}
    for c, info in train_cases.items():
        vb = info["vb"].copy()
        omask = obs_mask(c, info["runs"])
        if (~omask).any():
            vb[~omask] = et.predict(all_feats[c][~omask])
        imputed_vb[c] = vb
    return top_idx, et, imputed_vb


def fit_predict_fold(train_cases: dict, test_cases: dict, device: torch.device, seed: int, epochs: int):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    top_idx, et, imputed_vb = build_mi_and_impute(train_cases)

    train_ids = list(train_cases)
    all_vb = np.concatenate([imputed_vb[c] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = ExtraTreesLSTM(MI_TOP_K, HIDDEN_SIZE, HEAD_HIDDEN, DROPOUT).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"])[:, top_idx] for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
    tgts = [torch.tensor((imputed_vb[c] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _epoch in range(epochs):
        opt.zero_grad()
        pred = model(x, lengths)
        loss = ((pred[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    preds = {}
    for tc, info in test_cases.items():
        test_seq = raw_to_delta_meta(info["raw"], info["meta"])[:, top_idx]
        xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
        lt = torch.tensor([info["n_runs"]])
        with torch.no_grad():
            pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
        preds[tc] = np.clip(pred, 0.0, None)
    return preds


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fixed_split", action="store_true",
                    help="Use the paper's own fixed train(11)/test({11,12,15,16}) split instead of LOCV-15 (default)")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS
    protocol = "fixed_split" if args.fixed_split else "locv15"

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    _proto_tag = "_fixed_split" if args.fixed_split else ""
    out_dir = ROOT / "experiments/executions/class_E/E7/S3" / f"{ts}_benchmark2026_extratrees_lstm{_proto_tag}{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E7_S3: benchmark2026 ExtraTrees-LSTM ===")
    log(f"protocol={protocol} mi_top_k={MI_TOP_K} seeds={seeds} epochs={epochs}")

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
    seed_rmses = []
    t0 = time_mod.time()
    if args.fixed_split:
        train_ids = fixed_split_train_cases(CASE_SCOPE)
        train_cases = {c: all_cases[c] for c in train_ids if c in all_cases}
        test_cases_fixed = {c: all_cases[c] for c in FIXED_SPLIT_TEST_CASES if c in all_cases}
        log(f"train_cases={sorted(train_cases)} ({len(train_cases)})  test_cases={sorted(test_cases_fixed)}")
        for seed in seeds:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                preds = fit_predict_fold(train_cases, test_cases_fixed, device, seed, epochs)
            case_rmses = []
            for tc, pred in preds.items():
                runs = all_cases[tc]["runs"]
                collect(pred_rows, "ExtraTrees_LSTM", seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                omask = obs_mask(tc, runs)
                if omask.sum():
                    case_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(case_rmses))
            seed_rmses.append(seed_rmse)
            log(f"  seed={seed}  macro-RMSE(4 test cases)={seed_rmse:.6f}")
    else:
        for seed in seeds:
            fold_rmses = []
            for tc in CASE_SCOPE:
                if tc not in all_cases:
                    continue
                train_cases = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    preds = fit_predict_fold(train_cases, {tc: all_cases[tc]}, device, seed, epochs)
                pred = preds[tc]
                runs = all_cases[tc]["runs"]
                collect(pred_rows, "ExtraTrees_LSTM", seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                omask = obs_mask(tc, runs)
                if omask.sum():
                    fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(fold_rmses))
            seed_rmses.append(seed_rmse)
            log(f"  seed={seed}  RMSE(15-fold LOCV)={seed_rmse:.6f}")

    mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="E7_S3: benchmark2026 ExtraTrees-LSTM VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY ===")
    log(f"  Our ExtraTrees-LSTM ({protocol}, 4-sensor 15-dim+MI-k10, {len(seeds)}-seed) = {mu:.6f}±{sd:.6f}")
    log(f"  Paper's own reported value (fixed-split, 15-seed)                          = {REF_RMSE:.6f}")
    log(f"  Delta: {(mu-REF_RMSE)/REF_RMSE*100:+.2f}%")

    summary = {
        "experiment": "E7_S3_benchmark2026_extratrees_lstm",
        "protocol": protocol, "test_cases": FIXED_SPLIT_TEST_CASES if args.fixed_split else CASE_SCOPE,
        "mi_top_k": MI_TOP_K, "seeds": seeds, "epochs": epochs,
        "our_result": {"mean": mu, "std": sd, "seed_rmses": seed_rmses},
        "paper_reference_rmse": REF_RMSE,
        "elapsed_s": round(time_mod.time() - t0, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
