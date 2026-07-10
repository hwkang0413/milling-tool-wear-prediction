#!/usr/bin/env python3
"""B1_S13: SignalMLP (new) + re-run SignalCNN/SignalGRU under the official B1 protocol.

SignalMLP is a new run-independent raw-signal baseline: the downsampled raw 4-sensor
signal is flattened and fed directly into an MLP (no conv, no recurrence) -> VB for that
run. It completes the "how much do SignalCNN/SignalGRU's encoders actually buy" picture
alongside the existing SignalCNN (conv encoder) / SignalGRU (recurrent encoder) run-
independent raw-signal baselines (B1_S11). SignalLSTM is intentionally excluded from
this pass (user specified SignalMLP/SignalCNN/SignalGRU only).

SignalCNN/SignalGRU are re-run here (identical architecture/hyperparameters as B1_S11)
so all three land in one execution/comparison table together with SignalMLP, under the
same official protocol (mask=45 4-sensor, EXTRAPOLATED_RUNS/C7R8, MSE, LOCV-15
observed-VB-only, 5-seed). A5 (feature-dim control) does not apply to these raw-signal
models (same A5-exception status as ReprGRU/ReprLSTM/WDCNN).

Hyperparameters: configs/models/{signalmlp,signalcnn,signalgru}.yaml.

Output: experiments/executions/class_B/B1/S13/{timestamp}_signalmlp_and_rerun/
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
    CASE_SCOPE, SENSORS_4, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    SEEDS as _SEEDS_SHARED, preprocess, obs_mask,
)
from run_B1_S11_signal_models_final import (  # noqa: E402
    SignalCNN, SignalRNN, compute_sig_len, build_signal_cache,
)

SEEDS = list(_SEEDS_SHARED)

_MLP_CFG = load_model_config("signalmlp")
_CNN_CFG = load_model_config("signalcnn")
_GRU_CFG = load_model_config("signalgru")

MLP_HIDDEN_DIMS = list(_MLP_CFG["architecture"]["hidden_dims"])
MLP_DROPOUT = _MLP_CFG["architecture"]["dropout"]
MLP_DOWNSAMPLE = _MLP_CFG["downsample"]
MLP_EPOCHS = _MLP_CFG["training"]["epochs"]
MLP_LR = _MLP_CFG["training"]["lr"]
MLP_BATCH = _MLP_CFG["training"]["batch_size"]

CNN_EPOCHS = _CNN_CFG["training"]["epochs"]
CNN_LR = _CNN_CFG["training"]["lr"]
CNN_BATCH = _CNN_CFG["training"]["batch_size"]

GRU_DOWNSAMPLE = _GRU_CFG["downsample"]
GRU_EPOCHS = _GRU_CFG["training"]["epochs"]
GRU_LR = _GRU_CFG["training"]["lr"]
GRU_BATCH = _GRU_CFG["training"]["batch_size"]


class SignalMLP(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in MLP_HIDDEN_DIMS:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(MLP_DROPOUT)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):   # x: (B, T, C) -> flatten
        return self.net(x.reshape(x.shape[0], -1)).squeeze(-1)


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
        if mode == "cnn":
            model = SignalCNN(n_ch).to(device)
        elif mode == "mlp":
            model = SignalMLP(X_tr_t.shape[1] * n_ch).to(device)
        else:
            model = SignalRNN(n_ch, mode.upper()).to(device)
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
    global SEEDS, MLP_EPOCHS, CNN_EPOCHS, GRU_EPOCHS
    if args.smoke:
        SEEDS = [0]
        MLP_EPOCHS = CNN_EPOCHS = GRU_EPOCHS = 3

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_B/B1/S13" / f"{ts}_signalmlp_and_rerun{_suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines = []

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B1_S13: SignalMLP (new) + SignalCNN/SignalGRU re-run, official baseline protocol ===")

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
        ("SignalMLP", "mlp", MLP_DOWNSAMPLE, MLP_EPOCHS, MLP_LR, MLP_BATCH),
        ("SignalCNN", "cnn", 1, CNN_EPOCHS, CNN_LR, CNN_BATCH),
        ("SignalGRU", "gru", GRU_DOWNSAMPLE, GRU_EPOCHS, GRU_LR, GRU_BATCH),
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
                            title="B1_S13: SignalMLP/CNN/GRU, Case-wise VB Trajectory")

    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(results.keys())
    means = [results[m]["mean"] for m in names]
    stds = [results[m]["std"] for m in names]
    ax.bar(names, means, yerr=stds, capsize=4, color="#1f77b4")
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("B1_S13: Signal models (run-independent)")
    fig.savefig(str(out_dir / "figures" / "signal_models.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    log("\n=== SUMMARY ===")
    for m, r in sorted(results.items(), key=lambda kv: kv[1]["mean"]):
        log(f"  {m:<12} RMSE={r['mean']:.6f} ± {r['std']:.6f}  n_seed={r['n_seed']}  seq_len={r['seq_len']}")

    summary = {
        "experiment": "B1_S13_signalmlp_and_rerun",
        "mask": 45, "segment": "Full", "extrapolated_runs": {"7_8": 0.477404},
        "sig_len_pre_downsample": sig_len, "seeds": SEEDS, "results": results,
        "execution_dir": str(out_dir), "total_elapsed_s": time_mod.time() - t_total,
        "note": "SignalMLP new (flatten+MLP, no encoder); SignalCNN/SignalGRU re-run "
                "(identical to B1_S11) for a unified 3-model comparison table. SignalLSTM "
                "intentionally excluded from this pass.",
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
