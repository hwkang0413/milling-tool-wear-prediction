#!/usr/bin/env python3
"""E7_S6: Our own FeatLSTM/FeatGRU under the papers' fixed-split protocol.

Control experiment: E7_S3(benchmark2026)/E7_S4(cumdesc2023) evaluate their methods
under a single fixed train(11 cases)/test({11,12,15,16}) split, not this project's
LOCV-15. Before concluding those methods "underperform" our reimplementation of them,
we need to know how much of the RMSE gap is protocol difficulty (fewer/less diverse
train cases, single split variance) rather than method quality. This runs our own
official DeltaMetaRNN (FeatLSTM/FeatGRU, I8-HPO-best hyperparameters, no noise-aug for
a clean architecture-only reading) under the exact same fixed split.

Output: experiments/executions/class_E/E7/S6/{timestamp}_ours_under_fixed_split/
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
from _i8_hpo_runner import DeltaMetaRNNParam, FeatTCNParam  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
GRAD_CLIP = 1.0

MODEL_PARAMS = {
    "FeatLSTM": dict(kind="rnn", hidden_size=64, num_layers=4, dropout=0.19817977374853749,
                     head_hidden=128, lr=0.003310704753633179, weight_decay=0.0005849744274292497),
    "FeatGRU": dict(kind="rnn", hidden_size=128, num_layers=2, dropout=0.10250332782519057,
                    head_hidden=32, lr=0.0010802651928861684, weight_decay=1.584086778692536e-05),
    "FeatTCN": dict(kind="tcn", n_layers=5, channels=32, kernel_size=7, dropout=0.07249571668026032,
                    lr=0.0009913742383539253, weight_decay=6.335982905058639e-05),
}
REF_LOCV15 = {"FeatLSTM": 0.086826, "FeatGRU": 0.089260, "FeatTCN": 0.101128}  # I8_S5, our own LOCV-15


def fit_predict(model_name: str, train_cases: dict, test_case: dict, p: dict, device, seed, epochs):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)
    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    if p["kind"] == "rnn":
        model = DeltaMetaRNNParam(INPUT_DIM, model_name, p["hidden_size"], p["num_layers"],
                                  p["dropout"], p["head_hidden"]).to(device)
    else:
        model = FeatTCNParam(INPUT_DIM, p["n_layers"], p["channels"], p["kernel_size"], p["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    if p["kind"] == "rnn":
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
    else:
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)

    model.train()
    for _epoch in range(epochs):
        opt.zero_grad()
        pred = model(x, lengths) if p["kind"] == "rnn" else model(x)
        loss = ((pred[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    if p["kind"] == "rnn":
        xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
        lt = torch.tensor([test_case["n_runs"]])
        with torch.no_grad():
            pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    else:
        xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
        with torch.no_grad():
            pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_E/E7/S6" / f"{ts}_ours_under_fixed_split{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E7_S6: our FeatLSTM/FeatGRU (I8-HPO, no noise-aug) under papers' fixed-split ===")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)

    train_ids = fixed_split_train_cases(CASE_SCOPE)
    test_ids = [c for c in FIXED_SPLIT_TEST_CASES if c in all_cases]
    train_cases = {c: all_cases[c] for c in train_ids if c in all_cases}
    log(f"train_cases={sorted(train_cases)} ({len(train_cases)})  test_cases={sorted(test_ids)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows = []
    results = {}
    t0 = time_mod.time()
    for model_name, p in MODEL_PARAMS.items():
        seed_rmses = []
        for seed in seeds:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                case_rmses = []
                for tc in test_ids:
                    pred = fit_predict(model_name, train_cases, all_cases[tc], p, device, seed, epochs)
                    runs = all_cases[tc]["runs"]
                    collect(pred_rows, model_name, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                    omask = obs_mask(tc, runs)
                    if omask.sum():
                        case_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(case_rmses))
            seed_rmses.append(seed_rmse)
            log(f"  {model_name:<10} seed={seed}  RMSE={seed_rmse:.6f}")
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[model_name] = {"mean": mu, "std": sd, "seed_rmses": seed_rmses}
        log(f"  -> {model_name:<10} fixed-split RMSE={mu:.6f}±{sd:.6f}  (our LOCV-15={REF_LOCV15[model_name]:.6f})")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="E7_S6: Ours under fixed-split VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY ===")
    for m in MODEL_PARAMS:
        gap_pct = (results[m]["mean"] - REF_LOCV15[m]) / REF_LOCV15[m] * 100
        log(f"  {m:<10} fixed-split={results[m]['mean']:.6f}±{results[m]['std']:.6f}  "
            f"LOCV-15={REF_LOCV15[m]:.6f}  protocol-gap={gap_pct:+.1f}%")

    summary = {
        "experiment": "E7_S6_ours_under_fixed_split",
        "seeds": seeds, "epochs": epochs, "train_cases": sorted(train_cases), "test_cases": test_ids,
        "results": results, "reference_locv15": REF_LOCV15,
        "elapsed_s": round(time_mod.time() - t0, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
