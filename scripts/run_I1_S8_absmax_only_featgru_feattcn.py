#!/usr/bin/env python3
"""I1_S8: Does the Absmax-only win generalize beyond FeatLSTM? (+FeatGRU, +FeatTCN)

I1_S7 found that, among {mean,rms,std,absmax}-only Delta+Meta (7-dim) conditions,
FeatLSTM's best is Absmax-only (0.086069, beating both the 3-stat_nomean 15-dim
official baseline 0.093037 and the 4-stat 19-dim baseline 0.094252) while XGBoost's
best is a different stat (RMS-only, 0.112495). This script checks whether the
Absmax-only advantage is FeatLSTM-specific or generalizes to the other two
run-sequence models in the B1 roster: FeatGRU and FeatTCN. Only the Absmax-only
condition is run here (not the full 4-stat sweep) — this is a targeted follow-up,
not a full ablation.

No noise augmentation, no other I4/I5-style technique is applied — plain LOCV
training with MSE loss, same as I1_S7/B1_S7/B1_S12 (confirmed: this script and I1_S7
share no augmentation code path).

Controls fixed as in I1_S7/B1_S12: A1 LOCV-15 observed-VB-only, A2 EXTRAPOLATED_RUNS,
A3 4-sensor AC+vT+vS+aS, A4 Full segment, A6 meta{DOC,feed,material}, A8 MSE loss,
5-seed (both FeatGRU/FeatTCN are stochastic). Feature = Delta(absmax only, 4-dim) +
Meta(3-dim) = 7-dim, identical structure to I1_S7. Hyperparameters loaded from
configs/models/{featgru,feattcn}.yaml.

Reference anchors (not rerun): FeatLSTM Absmax-only (I1_S7) = 0.086069±0.003001;
FeatGRU/FeatTCN 3-stat_nomean(15-dim, B1_S12) = 0.096631 / 0.108679; 4-stat(19-dim,
B1_S7) = 0.100995 / 0.112825.

Output: experiments/executions/class_I/I1/S8/{timestamp}_absmax_only_featgru_feattcn/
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

from _artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from _configs import load_model_config  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock  # noqa: E402
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS_4, EXCLUDED_RUNS, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    META_FEATURES, THRESH, SEEDS as _SEEDS_SHARED, preprocess, obs_mask, parse_signal,
)
from run_I1_S7_single_stat_ablation import (  # noqa: E402
    STAT_NAMES_4, build_raw_cache, build_sequences, cases_to_df,
)

SEEDS = list(_SEEDS_SHARED)
MODELS = ["FeatGRU", "FeatTCN"]
STAT_CONDITIONS = [("Absmax-only", 3)]   # only the single condition of interest

_featgru_cfg = load_model_config("featgru")   # RNN_CFG shared verbatim by FeatGRU/FeatLSTM
RNN_CFG = dict(hidden_size=_featgru_cfg["architecture"]["hidden_size"],
               num_layers=_featgru_cfg["architecture"]["num_layers"],
               dropout=_featgru_cfg["architecture"]["dropout"],
               head_hidden=_featgru_cfg["architecture"]["head_hidden"],
               lr=_featgru_cfg["training"]["lr"],
               weight_decay=_featgru_cfg["training"]["weight_decay"],
               epochs=_featgru_cfg["training"]["epochs"],
               grad_clip=_featgru_cfg["training"]["grad_clip"])
_feattcn_cfg = load_model_config("feattcn")
TCN_FEAT_CFG = dict(channels=tuple(_feattcn_cfg["architecture"]["channels"]),
                     kernel_size=_feattcn_cfg["architecture"]["kernel_size"],
                     dropout=_feattcn_cfg["architecture"]["dropout"])


class DeltaMetaRNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        cfg = RNN_CFG
        self.rnn = nn.GRU(input_dim, cfg["hidden_size"], cfg["num_layers"],
                          batch_first=True, dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(cfg["hidden_size"], cfg["head_hidden"]),
                                  nn.ReLU(), nn.Linear(cfg["head_hidden"], 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        return self.head(out).squeeze(-1)


def fit_predict_gru(train_cases, test_cases, input_dim, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = DeltaMetaRNN(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=RNN_CFG["epochs"])
    train_seqs = [info["seq"] for info in train_cases.values()]
    train_vbs = [info["vb"] for info in train_cases.values()]
    all_vb = np.concatenate(train_vbs)
    y_mean, y_std = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)
    tensors = [torch.tensor(s, dtype=torch.float32) for s in train_seqs]
    lengths = torch.tensor([len(s) for s in train_seqs])
    x_train = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0).to(device)
    tgt = [torch.tensor((t - y_mean) / y_std, dtype=torch.float32) for t in train_vbs]
    y_train = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=float("nan")).to(device)
    mask_tr = ~torch.isnan(y_train)
    model.train()
    for _ in range(RNN_CFG["epochs"]):
        optimizer.zero_grad()
        pred = model(x_train, lengths)
        loss = ((pred[mask_tr] - y_train[mask_tr]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        return {cid: (model(torch.tensor(info["seq"], dtype=torch.float32).unsqueeze(0).to(device),
                            torch.tensor([info["n_runs"]])).squeeze(0).cpu().numpy() * y_std + y_mean)
                for cid, info in test_cases.items()}


def run_gru_locv_seed(all_cases, input_dim, device, seed, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_gru(train, {tc: all_cases[tc]}, input_dim, device, seed)
        runs = all_cases[tc]["runs"]
        collect(collector, model_name, seed, tc, runs, all_cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][obs], preds[tc][obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


class FeatTCN(nn.Module):
    def __init__(self, input_dim, channels=(64, 64, 64), kernel_size=3, dropout=0.1):
        super().__init__()
        blocks, cin = [], int(input_dim)
        for i, c in enumerate(channels):
            blocks.append(TCNBlock(cin, c, kernel_size, dilation=2 ** i, dropout=dropout))
            cin = c
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(self, x):
        return self.head(self.tcn(x)).squeeze(1)


def fit_predict_tcn(all_cases, train_ids, test_id, input_dim, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = FeatTCN(input_dim, **TCN_FEAT_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    train = [all_cases[c] for c in train_ids]
    vbs = [info["vb"] for info in train]
    ymu, ysd = float(np.concatenate(vbs).mean()), max(float(np.concatenate(vbs).std()), 1e-8)
    tensors = [torch.tensor(info["seq"], dtype=torch.float32) for info in train]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
    tgt = [torch.tensor((v - ymu) / ysd, dtype=torch.float32) for v in vbs]
    y = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)
    model.train()
    for _ in range(RNN_CFG["epochs"]):
        opt.zero_grad()
        loss = ((model(x)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step()
        sched.step()
    model.eval()
    info = all_cases[test_id]
    xt = torch.tensor(info["seq"], dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        return model(xt).squeeze(0).cpu().numpy() * ysd + ymu


def run_tcn_locv_seed(all_cases, input_dim, device, seed, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_tcn(all_cases, train_ids, tc, input_dim, device, seed)
        runs, vb = all_cases[tc]["runs"], all_cases[tc]["vb"]
        collect(collector, model_name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global SEEDS
    if args.smoke:
        SEEDS = [0]
        RNN_CFG["epochs"] = 3

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I1/S8" / f"{ts}_absmax_only_featgru_feattcn{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I1_S8: Absmax-only generalization check (FeatGRU, FeatTCN) ===")
    log(f"Sensors=AC+vT+vS+aS, segment=Full, Models={MODELS}, Seeds={SEEDS}")
    log("No noise augmentation applied (plain LOCV, MSE loss) — same as I1_S7.")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8), device={device}")

    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)

    results = {m: {} for m in MODELS}
    pred_rows = []
    t_total = time_mod.time()
    for cond_name, stat_idx in STAT_CONDITIONS:
        input_dim = len(SENSORS_4) + len(META_FEATURES)   # 4 + 3 = 7
        log(f"\n=== Condition: {cond_name}  (stat={STAT_NAMES_4[stat_idx]}, input_dim={input_dim}) ===")
        all_cases = build_sequences(raw_cache, first_run, proc_clean, stat_idx)
        for model_type in MODELS:
            t0 = time_mod.time()
            name = f"{model_type}::{cond_name}"
            seed_rmses = []
            for seed in SEEDS:
                if model_type == "FeatGRU":
                    rmse = run_gru_locv_seed(all_cases, input_dim, device, seed, pred_rows, name)
                else:
                    rmse = run_tcn_locv_seed(all_cases, input_dim, device, seed, pred_rows, name)
                seed_rmses.append(rmse)
            results[model_type][cond_name] = {"mean": float(np.mean(seed_rmses)),
                                              "std": float(np.std(seed_rmses)),
                                              "seed_rmses": seed_rmses, "n_seed": len(SEEDS)}
            log(f"  {model_type:<10} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"n_seed={len(SEEDS)}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I1_S8: Absmax-only — FeatGRU/FeatTCN Case-wise VB Trajectory")

    met = locv_metrics_from_predictions(pred_df)
    met[["model_type", "condition"]] = met["model"].str.split("::", expand=True)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    cond_names = [c[0] for c in STAT_CONDITIONS]
    agg = [{"model": m, "condition": cn, **{k: r[k] for k in ("mean", "std", "n_seed")}}
           for m in MODELS for cn, r in results[m].items()]
    pd.DataFrame(agg).to_csv(out_dir / "metrics" / "aggregate_rmse.csv", index=False)

    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15) ===")
    log(f"{'Model':<10}{'condition':<14}{'RMSE':>10}{'R2':>9}{'MAE':>9}")
    log("-" * 55)
    rows = met.set_index(["model_type", "condition"])
    for m in MODELS:
        for cn in cond_names:
            r = rows.loc[(m, cn)]
            log(f"{m:<10}{cn:<14}{r['rmse_mean']:>10.4f}{r['r2_mean']:>9.3f}{r['mae_mean']:>9.4f}")

    log("\n=== Reference anchors (not rerun) ===")
    log("  FeatLSTM Absmax-only (I1_S7)          = 0.086069±0.003001")
    log("  FeatGRU  3stat_nomean(15d,B1_S12)      = 0.096631 | 4stat(19d,B1_S7) = 0.100995")
    log("  FeatTCN  3stat_nomean(15d,B1_S12)      = 0.108679 | 4stat(19d,B1_S7) = 0.112825")

    summary = {"experiment": "I1_S8_absmax_only_featgru_feattcn",
               "conditions": cond_names, "sensors": SENSORS_4, "segment": "Full",
               "extrapolated_runs": {"7_8": 0.477404},
               "models": MODELS, "seeds": SEEDS, "noise_augmentation": False,
               "reference_anchors": {
                   "FeatLSTM_Absmax_only_I1_S7": 0.086069,
                   "FeatGRU": {"3stat_nomean_15dim_B1_S12": 0.096631, "4stat_19dim_B1_S7": 0.100995},
                   "FeatTCN": {"3stat_nomean_15dim_B1_S12": 0.108679, "4stat_19dim_B1_S7": 0.112825},
               },
               "elapsed_s": round(time_mod.time() - t_total, 1),
               "metrics": met[["model_type", "condition", "rmse_mean", "rmse_std",
                               "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
