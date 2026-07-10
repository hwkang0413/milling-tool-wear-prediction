#!/usr/bin/env python3
"""E7_S2: Otic et al. (2025) Factored-LSTM cell — accuracy + efficiency comparison.

Paper claims a combined-gate + low-rank-factorized LSTM cell reaches "no worse"
accuracy than standard LSTM with ~40% fewer parameters (architecture-only claim, no
quantitative RMSE given, no optimizer/lr/rank specified — see
configs/techniques/otic2025_factored_lstm.yaml). We isolate the cell-mechanism effect
with a single-variable comparison, both trained under our standard protocol
(3-stat+C7R8 Delta+Meta 15-dim, LOCV-15, 5-seed, MSE, Adam, 200 epochs, no noise-aug
to keep this a clean architecture-only comparison):

  - standard_1layer : nn.LSTM(hidden=256, num_layers=1) + same head  (control)
  - factored_1layer  : FactoredLSTMLayer(hidden=256, rank=32) + same head (paper's cell)

Reference (not re-run): official 3-layer FeatLSTM baseline = 0.093037 (B1_S12).

Output: experiments/executions/class_E/E7/S2/{timestamp}_otic2025_factored_lstm/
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
from _otic2025_factored_lstm import DeltaMetaFactoredLSTM, count_params  # noqa: E402
from _configs import load_technique_config  # noqa: E402
from _fixed_split_protocol import FIXED_SPLIT_TEST_CASES, fixed_split_train_cases  # noqa: E402
from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions, inference_timer,
)

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
HIDDEN_SIZE = 256
HEAD_HIDDEN = 32
REF_OFFICIAL_3LAYER = 0.093037  # B1_S12, not re-run

_cfg = load_technique_config("otic2025_factored_lstm")
RANK = int(_cfg["hyperparameters"]["rank_r"])


class StandardLSTM1Layer(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, head_hidden: int) -> None:
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


def fit_predict(arm: str, train_cases: dict, test_case: dict, device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)
    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    if arm == "standard_1layer":
        model = StandardLSTM1Layer(INPUT_DIM, HIDDEN_SIZE, HEAD_HIDDEN).to(device)
    else:
        model = DeltaMetaFactoredLSTM(INPUT_DIM, HIDDEN_SIZE, RANK, HEAD_HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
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
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])

    N_TIMING_REPS = 30
    if device.type == "cuda":
        torch.cuda.synchronize()
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu   # warm-up + actual prediction
        timing = {}
        with inference_timer(timing, "ms_total"):
            for _ in range(N_TIMING_REPS):
                _ = model(xt, lt)
            if device.type == "cuda":
                torch.cuda.synchronize()
    infer_ms_per_call = timing["ms_total"] / N_TIMING_REPS
    return np.clip(pred, 0.0, None), model, infer_ms_per_call


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fixed_split", action="store_true",
                    help="Use the papers' fixed train(11)/test({11,12,15,16}) split instead of LOCV-15")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS
    protocol = "fixed_split" if args.fixed_split else "locv15"

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    _proto_tag = "_fixed_split" if args.fixed_split else ""
    out_dir = ROOT / "experiments/executions/class_E/E7/S2" / f"{ts}_otic2025_factored_lstm{_proto_tag}{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E7_S2: Otic 2025 Factored-LSTM vs standard 1-layer LSTM (accuracy + efficiency) ===")
    log(f"protocol={protocol} rank={RANK} hidden={HIDDEN_SIZE} seeds={seeds} epochs={epochs}")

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
    param_counts = {}
    infer_ms = {"standard_1layer": [], "factored_1layer": []}
    t_total = time_mod.time()
    for arm in ["standard_1layer", "factored_1layer"]:
        t0 = time_mod.time()
        seed_rmses = []
        test_cases_this_run = FIXED_SPLIT_TEST_CASES if args.fixed_split else CASE_SCOPE
        for seed in seeds:
            fold_rmses = []
            for tc in test_cases_this_run:
                if tc not in all_cases:
                    continue
                if args.fixed_split:
                    train = {c: all_cases[c] for c in fixed_split_train_cases(CASE_SCOPE) if c in all_cases}
                else:
                    train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred, model, infer_ms_per_call = fit_predict(arm, train, all_cases[tc], device, seed, epochs)
                    infer_ms[arm].append(infer_ms_per_call)
                if seed == seeds[0] and tc == test_cases_this_run[0]:
                    param_counts[arm] = count_params(model)
                runs = all_cases[tc]["runs"]
                collect(pred_rows, arm, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                omask = obs_mask(tc, runs)
                if omask.sum():
                    fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
            seed_rmses.append(seed_rmse)
            log(f"  {arm:<18} seed={seed}  RMSE={seed_rmse:.6f}")
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[arm] = {"mean": mu, "std": sd, "seed_rmses": seed_rmses}
        log(f"  -> {arm:<18} RMSE={mu:.6f}±{sd:.6f}  params={param_counts[arm]:,}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="E7_S2: Standard vs Factored-LSTM VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    param_reduction_pct = (1 - param_counts["factored_1layer"] / param_counts["standard_1layer"]) * 100
    rmse_delta_pct = (results["factored_1layer"]["mean"] - results["standard_1layer"]["mean"]) / results["standard_1layer"]["mean"] * 100

    log("\n=== SUMMARY ===")
    log(f"  official 3-layer FeatLSTM (reference, not re-run) = {REF_OFFICIAL_3LAYER:.6f}")
    log(f"  standard_1layer  RMSE={results['standard_1layer']['mean']:.6f}±{results['standard_1layer']['std']:.6f}  "
        f"params={param_counts['standard_1layer']:,}  avg_infer_ms={np.mean(infer_ms['standard_1layer']):.4f}")
    log(f"  factored_1layer  RMSE={results['factored_1layer']['mean']:.6f}±{results['factored_1layer']['std']:.6f}  "
        f"params={param_counts['factored_1layer']:,}  avg_infer_ms={np.mean(infer_ms['factored_1layer']):.4f}")
    log(f"  Param reduction (factored vs standard): {param_reduction_pct:.1f}%")
    log(f"  RMSE delta (factored vs standard):      {rmse_delta_pct:+.2f}%")

    summary = {
        "experiment": "E7_S2_otic2025_factored_lstm",
        "protocol": protocol,
        "rank": RANK, "hidden_size": HIDDEN_SIZE, "seeds": seeds, "epochs": epochs,
        "reference_official_3layer": REF_OFFICIAL_3LAYER,
        "results": results, "param_counts": param_counts,
        "avg_inference_ms": {k: float(np.mean(v)) for k, v in infer_ms.items()},
        "param_reduction_pct": param_reduction_pct, "rmse_delta_pct": rmse_delta_pct,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
