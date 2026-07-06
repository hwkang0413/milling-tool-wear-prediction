#!/usr/bin/env python3
"""B1_S9: cai2020_hybridLSTM under the current official B1 baseline protocol.

Cai et al. (2020), "A hybrid information model based on long short-term memory
network for tool condition monitoring". A stacked LSTM encodes the downsampled raw
multi-sensor run signal (last hidden state); this is concatenated with a process
vector [case_id, DOC, feed, material] and passed through an FC(32,8) regression head
to predict VB.

This model was previously run once under a STALE protocol (B3, 2026-06-18): 3 sensors
(AC+vT+vS, pre-A3), no EXTRAPOLATED_RUNS (pre-2026-07-02), use_prev_vb=True, reported
RMSE=0.062582 — not comparable to the current official B1 baseline table (B1_S7). This
script re-runs it under the official B1_S7 protocol: mask=45 (AC+vT+vS+aS, A3),
EXTRAPOLATED_RUNS (Case7 Run8=0.477404), MSE loss, LOCV-15 observed-VB-only, 5-seed —
**and drops prev-run VB from the process vector** (2026-07-06, user instruction): feeding
the true previous-run VB as an input conflicts with this project's observed-VB-only /
no-label-reinjection discipline, even though the original paper's own "with prev-VB"
variant is the one it reports as best. This is a deliberate, documented deviation from
the paper's preferred configuration, analogous to the B3 "Cai2020_noPVB" ablation arm.

Hyperparameters: configs/models/cai2020_hybridlstm.yaml (loaded via scripts/_configs.py).
Sensor set is upgraded from the paper's/B3's 3 sensors to the current 4-sensor A3 policy
for direct comparability with ReprGRU/ReprLSTM/WDCNN (same "raw-signal representation,
A5 exception" treatment).

Output: experiments/executions/class_B/B1/S9/{timestamp}_cai2020_hybridlstm/
"""
from __future__ import annotations

import json
import sys
import time as time_mod
import warnings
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
    META_FEATURES, THRESH, SEEDS as _SEEDS_SHARED, preprocess, obs_mask, parse_signal,
)

SEEDS = list(_SEEDS_SHARED)

_CFG = load_model_config("cai2020_hybridlstm")
HIDDEN = _CFG["architecture"]["hidden_size"]
LAYERS = _CFG["architecture"]["num_layers"]
LSTM_DROPOUT = _CFG["architecture"]["lstm_dropout"]
HEAD_HID = tuple(_CFG["architecture"]["head_hidden"])
HEAD_DROPOUT = _CFG["architecture"]["head_dropout"]
DOWNSAMPLE = _CFG["downsample"]
LR = _CFG["training"]["lr"]
EPOCHS = _CFG["training"]["epochs"]
N_PROCESS = 4   # [case_id, DOC, feed, material] — prev_run_VB 제외(2026-07-06)


class HybridLSTMModel(nn.Module):
    def __init__(self, n_channels: int, n_process: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_channels, HIDDEN, LAYERS, batch_first=True,
                             dropout=LSTM_DROPOUT if LAYERS > 1 else 0.0)
        h1, h2 = HEAD_HID
        self.head = nn.Sequential(
            nn.Linear(HIDDEN + n_process, h1), nn.ReLU(), nn.Dropout(HEAD_DROPOUT),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(HEAD_DROPOUT),
            nn.Linear(h2, 1),
        )

    def forward(self, signal: torch.Tensor, process: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(signal)
        temporal = h[-1]
        return self.head(torch.cat([temporal, process], dim=1)).squeeze(-1)


def compute_sig_len(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> int:
    """10th-percentile of per-run minimum signal lengths across SENSORS_4 (pre-downsample)."""
    lengths = []
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = [parse_signal(sr[s]) for s in SENSORS_4]
        if any(np.abs(a).max() > THRESH for a in arrays):
            continue
        lengths.append(min(len(a) for a in arrays))
    return int(np.percentile(lengths, 10)) if lengths else 1000


def build_signal_cache(signal_df: pd.DataFrame, proc_clean: pd.DataFrame, sig_len: int):
    cache = {}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = [parse_signal(sr[s]) for s in SENSORS_4]
        if any(np.abs(a).max() > THRESH for a in arrays):
            continue
        stacked = np.zeros((sig_len, len(SENSORS_4)), dtype=np.float32)
        for ch, arr in enumerate(arrays):
            arr = arr[:sig_len].astype(np.float32)
            stacked[: len(arr), ch] = arr
        cache[(cid, rid)] = stacked
    return cache


def build_process_cache(proc_clean: pd.DataFrame):
    """(case, run) -> [case_id, DOC, feed, material].

    2026-07-06(사용자 지시): prev-run VB는 입력에서 제외 — 원 논문의 use_prev_vb=True
    변형은 채택하지 않는다(observed-VB-only 정책과 상충하는 라벨 재유입 성격).
    """
    cache = {}
    for case_id, grp in proc_clean.groupby("case"):
        grp = grp.sort_values("run")
        for row in grp.itertuples(index=False):
            feats = [float(case_id), float(row.DOC), float(row.feed), float(row.material)]
            cache[(int(case_id), int(row.run))] = np.array(feats, dtype=np.float32)
    return cache


def run_cai2020_locv_seed(sig_cache, proc_cache, proc_clean, device, seed, collector):
    n_ch = len(SENSORS_4)
    rmses = []
    for tc in CASE_SCOPE:
        tr_rows = proc_clean[proc_clean["case"] != tc]
        te_rows = proc_clean[proc_clean["case"] == tc].sort_values("run")
        if tr_rows.empty or te_rows.empty:
            continue

        def gather(rows):
            sigs, procs, vbs, runs = [], [], [], []
            for row in rows.itertuples(index=False):
                key = (int(row.case), int(row.run))
                if key not in sig_cache or key not in proc_cache:
                    continue
                sigs.append(sig_cache[key])
                procs.append(proc_cache[key])
                vbs.append(float(row.VB))
                runs.append(int(row.run))
            if not sigs:
                return None
            return (np.stack(sigs), np.stack(procs), np.array(vbs, np.float32), np.array(runs))

        tr, te = gather(tr_rows), gather(te_rows)
        if tr is None or te is None:
            continue
        X_tr, P_tr, y_tr, _ = tr
        X_te, P_te, y_te, runs_te = te

        X_tr = X_tr[:, ::DOWNSAMPLE, :]
        X_te = X_te[:, ::DOWNSAMPLE, :]
        L = X_tr.shape[1]
        sig_scaler = StandardScaler().fit(X_tr.reshape(-1, n_ch))
        X_tr = sig_scaler.transform(X_tr.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)
        X_te = sig_scaler.transform(X_te.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)

        proc_scaler = StandardScaler().fit(P_tr)
        P_tr = proc_scaler.transform(P_tr).astype(np.float32)
        P_te = proc_scaler.transform(P_te).astype(np.float32)

        y_mean, y_std = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = HybridLSTMModel(n_ch, N_PROCESS).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

        Xtr_t = torch.tensor(X_tr).to(device)
        Ptr_t = torch.tensor(P_tr).to(device)
        ytr_t = torch.tensor((y_tr - y_mean) / y_std).to(device)

        # Full-batch gradient descent per epoch (matches every other model in B1_S7) —
        # the raw-signal LSTM unroll (thousands of timesteps) is the true bottleneck,
        # not batch size; mini-batching only multiplies the number of sequential
        # forward/backward passes without changing per-pass cost, so it is dropped
        # here for tractable runtime. Model definition (architecture/loss) unchanged.
        model.train()
        for _ in range(EPOCHS):
            opt.zero_grad()
            loss = ((model(Xtr_t, Ptr_t) - ytr_t) ** 2).mean()
            loss.backward()
            opt.step()
            sch.step()

        model.eval()
        with torch.no_grad():
            y_pred = (model(torch.tensor(X_te).to(device), torch.tensor(P_te).to(device)).cpu().numpy()
                      * y_std + y_mean)
        y_pred = np.clip(y_pred, 0.0, None)

        collect(collector, "cai2020_hybridLSTM", seed, tc, runs_te, y_te, y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs_te)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global EPOCHS, SEEDS
    if args.smoke:
        SEEDS = [0]
        EPOCHS = 3

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments" / "executions" / "class_B" / "B1" / "S9" / f"{ts}_cai2020_hybridlstm{_suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines = []

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B1_S9: cai2020_hybridLSTM, official baseline protocol (4-sensor, EXTRAPOLATED_RUNS) ===")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    sig_len = compute_sig_len(signal_df, proc_clean)
    log(f"sig_len (10th pct, pre-downsample) = {sig_len}")
    sig_cache = build_signal_cache(signal_df, proc_clean, sig_len)
    proc_cache = build_process_cache(proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows = []
    seed_rmses = []
    t0 = time_mod.time()
    for seed in SEEDS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rmse = run_cai2020_locv_seed(sig_cache, proc_cache, proc_clean, device, seed, pred_rows)
        seed_rmses.append(rmse)
        log(f"  seed={seed}  rmse={rmse:.6f}  [{time_mod.time()-t0:.0f}s elapsed]")

    mean_, std_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
    log(f"cai2020_hybridLSTM  mean={mean_:.6f}  std={std_:.6f}  n_seed={len(seed_rmses)}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures",
                            title="B1_S9: cai2020_hybridLSTM, Case-wise VB Trajectory")

    agg = pd.DataFrame([{"model": "cai2020_hybridLSTM", "mean": mean_, "std": std_, "n_seed": len(seed_rmses)}])
    agg.to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
    seed_rows = [{"model": "cai2020_hybridLSTM", "seed_idx": i, "rmse": v} for i, v in enumerate(seed_rmses)]
    pd.DataFrame(seed_rows).to_csv(out_dir / "metrics" / "seed_detail.csv", index=False)

    fig, ax = plt.subplots(figsize=(3, 4))
    ax.bar(["cai2020_hybridLSTM"], [mean_], yerr=[std_], capsize=5, color="#1f77b4")
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("B1_S9: cai2020_hybridLSTM")
    fig.savefig(str(out_dir / "figures" / "cai2020_hybridlstm.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "experiment": "B1_S9_cai2020_hybridlstm",
        "mask": 45, "segment": "Full", "extrapolated_runs": {"7_8": 0.477404},
        "sig_len_pre_downsample": sig_len, "downsample": DOWNSAMPLE,
        "seeds": SEEDS, "mean_rmse": mean_, "std_rmse": std_,
        "execution_dir": str(out_dir), "total_elapsed_s": time_mod.time() - t0,
        "note": "cai2020_hybridLSTM re-run under B1_S7 official protocol (4-sensor A3, EXTRAPOLATED_RUNS). "
                "Sensor set upgraded from paper's/B3's 3 sensors to current 4-sensor policy for comparability "
                "with ReprGRU/ReprLSTM/WDCNN (raw-signal representation, A5 exception).",
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
