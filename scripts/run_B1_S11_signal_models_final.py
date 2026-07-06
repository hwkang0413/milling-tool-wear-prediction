#!/usr/bin/env python3
"""B1_S11: SignalCNN / SignalGRU / SignalLSTM under the official B1 baseline protocol.

Run-independent raw-signal temporal-encoding models: each run's raw 4-sensor signal is
encoded (CNN or GRU/LSTM) and mapped directly to that run's VB — no cross-run sequence
layer (unlike ReprGRU/ReprLSTM/WDCNN, which encode the same raw signal but then feed it
through a run-axis GRU/LSTM). These serve as the "representation learning alone, without
sequence modeling" counterfactual.

SignalCNN/SignalGRU were already implemented in B1_S4 (2026-06-25) but run under a STALE
protocol (pre-EXTRAPOLATED_RUNS, 2026-07-02): SignalCNN=0.184502, SignalGRU=0.258053 — not
comparable to the current official B1 baseline table (B1_S7). This script re-runs both
under the official protocol (mask=45 4-sensor, EXTRAPOLATED_RUNS, MSE, LOCV-15
observed-VB-only, 5-seed) and adds **SignalLSTM** (new — same architecture as SignalGRU,
cell swapped to LSTM, following the same GRU->LSTM cell-generalization pattern used
elsewhere in this project, e.g. I3_S6).

Architecture/training hyperparameters unchanged from B1_S4 (mini-batch SGD, batch=32) —
this was already empirically fast (SignalCNN 245s, SignalGRU 810s for 5-seed/15-fold) with
a much smaller hidden size (64x2) than cai2020_hybridLSTM's 256x3, so no full-batch
"optimization" is applied here (that changed nothing helpful for cai2020's larger model).

Hyperparameters: configs/models/{signalcnn,signalgru,signallstm}.yaml.

Output: experiments/executions/class_B/B1/S11/{timestamp}_signal_models_final/
"""
from __future__ import annotations

import json
import sys
import time as time_mod
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from _configs import load_model_config  # noqa: E402
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS_4, EXCLUDED_RUNS, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    THRESH, SEEDS as _SEEDS_SHARED, preprocess, obs_mask, parse_signal,
)

SEEDS = list(_SEEDS_SHARED)

_CNN_CFG = load_model_config("signalcnn")
_GRU_CFG = load_model_config("signalgru")
_LSTM_CFG = load_model_config("signallstm")

CNN_CHANNELS = list(_CNN_CFG["architecture"]["channels"])
CNN_HEAD_HIDDEN = _CNN_CFG["architecture"]["head_hidden"]
CNN_EPOCHS = _CNN_CFG["training"]["epochs"]
CNN_LR = _CNN_CFG["training"]["lr"]
CNN_BATCH = _CNN_CFG["training"]["batch_size"]

GRU_HIDDEN = _GRU_CFG["architecture"]["hidden_size"]
GRU_LAYERS = _GRU_CFG["architecture"]["num_layers"]
GRU_DROPOUT = _GRU_CFG["architecture"]["dropout"]
GRU_HEAD_HIDDEN = _GRU_CFG["architecture"]["head_hidden"]
GRU_DOWNSAMPLE = _GRU_CFG["downsample"]
GRU_EPOCHS = _GRU_CFG["training"]["epochs"]
GRU_LR = _GRU_CFG["training"]["lr"]
GRU_BATCH = _GRU_CFG["training"]["batch_size"]

LSTM_HIDDEN = _LSTM_CFG["architecture"]["hidden_size"]
LSTM_LAYERS = _LSTM_CFG["architecture"]["num_layers"]
LSTM_DROPOUT = _LSTM_CFG["architecture"]["dropout"]
LSTM_HEAD_HIDDEN = _LSTM_CFG["architecture"]["head_hidden"]
LSTM_DOWNSAMPLE = _LSTM_CFG["downsample"]
LSTM_EPOCHS = _LSTM_CFG["training"]["epochs"]
LSTM_LR = _LSTM_CFG["training"]["lr"]
LSTM_BATCH = _LSTM_CFG["training"]["batch_size"]


class SignalCNN(nn.Module):
    def __init__(self, n_channels: int) -> None:
        super().__init__()
        chs = CNN_CHANNELS
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, chs[0], 7, padding=3), nn.BatchNorm1d(chs[0]), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(chs[0], chs[1], 5, padding=2), nn.BatchNorm1d(chs[1]), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(chs[1], chs[2], 3, padding=1), nn.BatchNorm1d(chs[2]), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(chs[2], CNN_HEAD_HIDDEN), nn.ReLU(),
                                   nn.Linear(CNN_HEAD_HIDDEN, 1))

    def forward(self, x):   # (B, C, T)
        return self.head(self.encoder(x)).squeeze(-1)


class SignalRNN(nn.Module):
    def __init__(self, n_channels: int, cell_type: str) -> None:
        super().__init__()
        if cell_type == "GRU":
            hidden, layers, dropout, head_hidden = GRU_HIDDEN, GRU_LAYERS, GRU_DROPOUT, GRU_HEAD_HIDDEN
            rnn_cls = nn.GRU
        else:
            hidden, layers, dropout, head_hidden = LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT, LSTM_HEAD_HIDDEN
            rnn_cls = nn.LSTM
        self.cell_type = cell_type
        self.rnn = rnn_cls(n_channels, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, x):   # (B, T, C)
        out, state = self.rnn(x)
        h = state[0] if self.cell_type == "LSTM" else state
        return self.head(h[-1]).squeeze(-1)


def compute_sig_len(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> int:
    lens = []
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrs = [parse_signal(sr[s]) for s in SENSORS_4]
        if any(np.abs(a).max() > THRESH for a in arrs):
            continue
        lens.append(min(len(a) for a in arrs))
    return int(np.percentile(lens, 10)) if lens else 1000


def build_signal_cache(signal_df: pd.DataFrame, proc_clean: pd.DataFrame, sig_len: int):
    cache = {}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrs = [parse_signal(sr[s]) for s in SENSORS_4]
        if any(np.abs(a).max() > THRESH for a in arrs):
            continue
        stacked = np.zeros((sig_len, len(SENSORS_4)), dtype=np.float32)
        for j, a in enumerate(arrs):
            a = a[:sig_len].astype(np.float32)
            stacked[: len(a), j] = a
        cache[(cid, rid)] = stacked
    return cache


def signal_locv_seed(sig_cache, proc_clean, model_name, mode, downsample, epochs, lr, batch,
                      device, seed, collector):
    n_ch = len(SENSORS_4)
    rmses = []
    for tc in CASE_SCOPE:
        tr_rows = proc_clean[proc_clean["case"] != tc]
        te_rows = proc_clean[proc_clean["case"] == tc].sort_values("run")

        def gather(rows):
            sigs, vbs, runs = [], [], []
            for row in rows.itertuples(index=False):
                k = (int(row.case), int(row.run))
                if k not in sig_cache:
                    continue
                sigs.append(sig_cache[k])
                vbs.append(float(row.VB))
                runs.append(int(row.run))
            if not sigs:
                return None
            return np.stack(sigs), np.array(vbs, np.float32), np.array(runs, int)

        tr, te = gather(tr_rows), gather(te_rows)
        if tr is None or te is None:
            continue
        X_tr, y_tr, _ = tr
        X_te, y_te, runs_te = te

        L = X_tr.shape[1]
        scaler = StandardScaler().fit(X_tr.reshape(-1, n_ch))
        X_tr = scaler.transform(X_tr.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)
        X_te = scaler.transform(X_te.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)
        if downsample > 1:
            X_tr = X_tr[:, ::downsample, :]
            X_te = X_te[:, ::downsample, :]

        if mode == "cnn":
            X_tr_t = torch.tensor(X_tr.transpose(0, 2, 1)).to(device)
            X_te_t = torch.tensor(X_te.transpose(0, 2, 1)).to(device)
        else:
            X_tr_t = torch.tensor(X_tr).to(device)
            X_te_t = torch.tensor(X_te).to(device)

        y_mean, y_std = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)
        y_tr_t = torch.tensor((y_tr - y_mean) / y_std).to(device)

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = (SignalCNN(n_ch) if mode == "cnn" else SignalRNN(n_ch, mode.upper())).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n_train = len(X_tr_t)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_train)
            for i in range(0, n_train, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = ((model(X_tr_t[idx]) - y_tr_t[idx]) ** 2).mean()
                loss.backward()
                opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            y_pred = model(X_te_t).cpu().numpy() * y_std + y_mean
        y_pred = np.clip(y_pred, 0.0, None)

        collect(collector, model_name, seed, tc, runs_te, y_te, y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs_te)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global SEEDS, CNN_EPOCHS, GRU_EPOCHS, LSTM_EPOCHS
    if args.smoke:
        SEEDS = [0]
        CNN_EPOCHS = GRU_EPOCHS = LSTM_EPOCHS = 3

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_B/B1/S11" / f"{ts}_signal_models_final{_suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines = []

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B1_S11: SignalCNN / SignalGRU / SignalLSTM, official baseline protocol ===")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    sig_len = compute_sig_len(signal_df, proc_clean)
    log(f"sig_len (10th pct, pre-downsample) = {sig_len}")
    sig_cache = build_signal_cache(signal_df, proc_clean, sig_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    arms = [
        ("SignalCNN", "cnn", 1, CNN_EPOCHS, CNN_LR, CNN_BATCH),
        ("SignalGRU", "gru", GRU_DOWNSAMPLE, GRU_EPOCHS, GRU_LR, GRU_BATCH),
        ("SignalLSTM", "lstm", LSTM_DOWNSAMPLE, LSTM_EPOCHS, LSTM_LR, LSTM_BATCH),
    ]

    results = {}
    pred_rows = []
    t_total = time_mod.time()
    for name, mode, ds, epochs, lr, batch in arms:
        t0 = time_mod.time()
        seed_rmses = []
        for seed in SEEDS:
            rmse = signal_locv_seed(sig_cache, proc_clean, name, mode, ds, epochs, lr, batch,
                                     device, seed, pred_rows)
            seed_rmses.append(rmse)
        mean_, std_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[name] = {"mean": mean_, "std": std_, "seed_rmses": seed_rmses, "n_seed": len(seed_rmses),
                          "downsample": ds, "seq_len": sig_len // ds}
        log(f"  {name:<12} mean={mean_:.6f}  std={std_:.6f}  n_seed={len(seed_rmses)}  [{time_mod.time()-t0:.0f}s]")
        pd.DataFrame([{"model": m, "mean": r["mean"], "std": r["std"], "n_seed": r["n_seed"]}
                      for m, r in results.items()]).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
        save_predictions(pred_rows, out_dir / "metrics")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures",
                            title="B1_S11: SignalCNN/GRU/LSTM, Case-wise VB Trajectory")

    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(results.keys())
    means = [results[m]["mean"] for m in names]
    stds = [results[m]["std"] for m in names]
    ax.bar(names, means, yerr=stds, capsize=4, color="#1f77b4")
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("B1_S11: Signal models (run-independent)")
    fig.savefig(str(out_dir / "figures" / "signal_models.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    log("\n=== SUMMARY ===")
    for m, r in sorted(results.items(), key=lambda kv: kv[1]["mean"]):
        log(f"  {m:<12} RMSE={r['mean']:.6f} ± {r['std']:.6f}  n_seed={r['n_seed']}  seq_len={r['seq_len']}")

    summary = {
        "experiment": "B1_S11_signal_models_final",
        "mask": 45, "segment": "Full", "extrapolated_runs": {"7_8": 0.477404},
        "sig_len_pre_downsample": sig_len, "seeds": SEEDS, "results": results,
        "execution_dir": str(out_dir), "total_elapsed_s": time_mod.time() - t_total,
        "note": "SignalCNN/SignalGRU re-run under B1_S7 official protocol (4-sensor, EXTRAPOLATED_RUNS); "
                "SignalLSTM new (SignalGRU with cell swapped to LSTM). Run-independent (no cross-run "
                "sequence layer) counterfactual to ReprGRU/ReprLSTM/WDCNN.",
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
