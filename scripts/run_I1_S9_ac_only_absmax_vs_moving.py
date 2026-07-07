#!/usr/bin/env python3
"""I1_S9: AC-only, Absmax vs Moving-Absmax — 5-model comparison.

Two threads converge here:
  1. I1_S7/S8 found that Absmax-only (4 sensors, 7-dim Delta+Meta) beats the official
     multi-stat baseline for all 3 sequence models (FeatLSTM/FeatGRU/FeatTCN, -6.9%
     to -9.5%) but hurts XGBoost (+18.1%).
  2. The moving-absmax-mean trajectory EDA (window=3000, stride=1000) showed AC's
     absmax-family features track VB visibly better across cases than vT/vS/aS —
     consistent with the earlier Spearman-vs-VB ranking where AC dominates the top
     of the list (std/rms/spec_energy/absmax all >0.6) while vT never appears.

This script isolates AC as the single sensor (dropping vT/vS/aS entirely) and
compares two stat definitions for it:
  Absmax        : single point, np.abs(arr).max() over the full 9000-sample run signal
  Moving-Absmax : mean of abs-max over 7 sliding windows (size=3000, stride=1000)

Feature = Delta(AC, 1 stat, 1-dim) + Meta(3-dim) = 4-dim total — the most aggressive
dimensionality cut in this line of experiments (vs 7-dim for I1_S7/S8's 4-sensor
single-stat, 15-dim official 3-stat_nomean).

Models: FeatLSTM, FeatGRU, FeatTCN, XGBoost, RandomForest (5, matching I1_S6's roster
+ FeatTCN). Controls fixed as in I1_S7/S8/B1_S12: A1 LOCV-15 observed-VB-only, A2
EXTRAPOLATED_RUNS, A4 Full segment, A6 meta{DOC,feed,material}, A8 MSE loss +
FeatLSTM/FeatGRU/FeatTCN/RandomForest 5-seed, XGBoost 1-seed. A3 is deliberately
narrowed to AC only (not the fixed 4-sensor policy) — this is an I-class exploration
of whether AC alone suffices, not a B-class controlled comparison. No noise
augmentation. Hyperparameters loaded from
configs/models/{featlstm,featgru,feattcn,xgboost,random_forest}.yaml.

Reference anchors (not rerun, 4-sensor absmax-only from I1_S7/S8): FeatLSTM 0.086069,
FeatGRU 0.087448, FeatTCN 0.101161, XGBoost(absmax) 0.136998. Official 3-stat_nomean
(15-dim, B1_S12): FeatLSTM 0.093037, FeatGRU 0.096631, FeatTCN 0.108679, XGBoost
0.115984, RandomForest 0.121971.

Output: experiments/executions/class_I/I1/S9/{timestamp}_ac_only_absmax_vs_moving/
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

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
    CASE_SCOPE, EXCLUDED_RUNS, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    META_FEATURES, THRESH, SEEDS as _SEEDS_SHARED, preprocess, obs_mask, parse_signal,
)
from run_moving_absmax_feature_trajectory import mean_moving_absmax  # noqa: E402

AC_SENSOR = "smcAC"
SEEDS = list(_SEEDS_SHARED)
MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN", "XGBoost", "RandomForest"]
STOCHASTIC = {"FeatGRU", "FeatLSTM", "FeatTCN", "RandomForest"}

STAT_NAMES_2 = ["absmax", "moving_absmax"]
STAT_CONDITIONS = [("Absmax", 0), ("Moving-Absmax", 1)]

_featlstm_cfg = load_model_config("featlstm")   # RNN_CFG shared verbatim across cell types
RNN_CFG = dict(hidden_size=_featlstm_cfg["architecture"]["hidden_size"],
               num_layers=_featlstm_cfg["architecture"]["num_layers"],
               dropout=_featlstm_cfg["architecture"]["dropout"],
               head_hidden=_featlstm_cfg["architecture"]["head_hidden"],
               lr=_featlstm_cfg["training"]["lr"],
               weight_decay=_featlstm_cfg["training"]["weight_decay"],
               epochs=_featlstm_cfg["training"]["epochs"],
               grad_clip=_featlstm_cfg["training"]["grad_clip"])
_feattcn_cfg = load_model_config("feattcn")
TCN_FEAT_CFG = dict(channels=tuple(_feattcn_cfg["architecture"]["channels"]),
                     kernel_size=_feattcn_cfg["architecture"]["kernel_size"],
                     dropout=_feattcn_cfg["architecture"]["dropout"])
_xgb_cfg = load_model_config("xgboost")["hyperparameters"]
XGB_CFG = dict(learning_rate=_xgb_cfg["learning_rate"], n_estimators=_xgb_cfg["n_estimators"],
               max_depth=_xgb_cfg["max_depth"], min_child_weight=_xgb_cfg["min_child_weight"],
               subsample=_xgb_cfg["subsample"], colsample_bytree=_xgb_cfg["colsample_bytree"],
               gamma=_xgb_cfg["gamma"], reg_alpha=_xgb_cfg["reg_alpha"],
               reg_lambda=_xgb_cfg["reg_lambda"], n_jobs=_xgb_cfg["n_jobs"])
_rf_cfg = load_model_config("random_forest")["hyperparameters"]
RF_CFG = dict(n_estimators=_rf_cfg["n_estimators"], max_depth=_rf_cfg["max_depth"],
              n_jobs=_rf_cfg["n_jobs"])


def extract_ac_features(arr: np.ndarray) -> np.ndarray:
    """AC-only, 2-dim: [absmax, moving_absmax_mean]."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([np.abs(arr).max(), mean_moving_absmax(arr)], dtype=np.float64)


def build_raw_cache(signal_df, proc_clean):
    """(case, run) -> [absmax, moving_absmax_mean] for AC only, 2-dim."""
    cache = {}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arr = parse_signal(sr[AC_SENSOR])
        if np.abs(arr).max() > THRESH:
            continue
        cache[(c, r)] = extract_ac_features(arr)
    first_run = {}
    for c in proc_clean["case"].unique():
        runs = sorted(rr for (cc, rr) in cache if cc == c)
        if runs:
            first_run[int(c)] = runs[0]
    return cache, first_run


def build_sequences(raw_cache, first_run, proc_clean, stat_idx):
    """Delta(AC, 1 stat, 1-dim) + Meta(3-dim) = 4-dim sequences."""
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        key = (c, r)
        if key not in raw_cache:
            continue
        raw_val = raw_cache[key][stat_idx]
        ref_val = raw_cache.get((c, first_run.get(c, r)), np.zeros(2))[stat_idx]
        delta_val = raw_val - ref_val
        if not np.isfinite(delta_val):
            delta_val = 0.0
        meta_vec = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES])
        feat = np.concatenate([[delta_val], meta_vec]).astype(np.float32)
        vb = float(row.VB) if not pd.isna(row.VB) else 0.0
        case_rows[c].append({"feat": feat, "vb": vb, "run": r})
    cases = {}
    for c, rows in case_rows.items():
        if not rows:
            continue
        rs = sorted(rows, key=lambda x: x["run"])
        cases[c] = {"seq": np.stack([x["feat"] for x in rs]),
                    "vb": np.array([x["vb"] for x in rs], dtype=np.float32),
                    "runs": np.array([x["run"] for x in rs], dtype=int),
                    "n_runs": len(rs)}
    return cases


def cases_to_df(cases):
    rows = []
    for c, info in cases.items():
        for i in range(info["n_runs"]):
            rec = {"case_id": c, "run": int(info["runs"][i]), "VB": float(info["vb"][i])}
            for k, v in enumerate(info["seq"][i]):
                rec[f"f{k}"] = float(v)
            rows.append(rec)
    return pd.DataFrame(rows)


class DeltaMetaRNN(nn.Module):
    def __init__(self, input_dim, cell_type):
        super().__init__()
        cfg = RNN_CFG
        rnn_cls = nn.GRU if cell_type == "FeatGRU" else nn.LSTM
        self.rnn = rnn_cls(input_dim, cfg["hidden_size"], cfg["num_layers"],
                           batch_first=True, dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(cfg["hidden_size"], cfg["head_hidden"]),
                                  nn.ReLU(), nn.Linear(cfg["head_hidden"], 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        return self.head(out).squeeze(-1)


def fit_predict_rnn(train_cases, test_cases, input_dim, cell_type, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = DeltaMetaRNN(input_dim, cell_type).to(device)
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


def run_rnn_locv_seed(all_cases, input_dim, cell_type, device, seed, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_rnn(train, {tc: all_cases[tc]}, input_dim, cell_type, device, seed)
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


def run_tabular_locv(feat_df, feature_cols, model_type, seed, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        model = (XGBRegressor(**XGB_CFG, random_state=seed, verbosity=0) if model_type == "XGBoost"
                 else RandomForestRegressor(**RF_CFG, random_state=seed))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train_df[feature_cols], train_df["VB"])
            y_pred = model.predict(test_df[feature_cols])
        collect(collector, model_name, seed, tc, test_df["run"].to_numpy(int),
                test_df["VB"].to_numpy(float), y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(test_df["VB"].to_numpy(float)[obs], y_pred[obs]))))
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
    out_dir = ROOT / "experiments/executions/class_I/I1/S9" / f"{ts}_ac_only_absmax_vs_moving{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I1_S9: AC-only, Absmax vs Moving-Absmax (5 models) ===")
    log(f"Sensor=AC only, segment=Full, Models={MODELS}, Seeds={SEEDS}")
    log("No noise augmentation applied (plain LOCV, MSE loss).")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run", AC_SENSOR])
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
        input_dim = 1 + len(META_FEATURES)   # 1 (AC delta) + 3 (meta) = 4
        feature_cols = [f"f{k}" for k in range(input_dim)]
        log(f"\n=== Condition: {cond_name}  (stat={STAT_NAMES_2[stat_idx]}, input_dim={input_dim}) ===")
        all_cases = build_sequences(raw_cache, first_run, proc_clean, stat_idx)
        feat_df = cases_to_df(all_cases)
        for model_type in MODELS:
            t0 = time_mod.time()
            seeds_to_run = SEEDS if model_type in STOCHASTIC else [0]
            name = f"{model_type}::{cond_name}"
            seed_rmses = []
            for seed in seeds_to_run:
                if model_type in ("FeatGRU", "FeatLSTM"):
                    rmse = run_rnn_locv_seed(all_cases, input_dim, model_type, device, seed, pred_rows, name)
                elif model_type == "FeatTCN":
                    rmse = run_tcn_locv_seed(all_cases, input_dim, device, seed, pred_rows, name)
                else:
                    rmse = run_tabular_locv(feat_df, feature_cols, model_type, seed, pred_rows, name)
                seed_rmses.append(rmse)
            results[model_type][cond_name] = {"mean": float(np.mean(seed_rmses)),
                                              "std": float(np.std(seed_rmses)),
                                              "seed_rmses": seed_rmses, "n_seed": len(seeds_to_run)}
            log(f"  {model_type:<13} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"n_seed={len(seeds_to_run)}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I1_S9: AC-only Absmax vs Moving-Absmax — Case-wise VB Trajectory")

    met = locv_metrics_from_predictions(pred_df)
    met[["model_type", "condition"]] = met["model"].str.split("::", expand=True)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    cond_names = [c[0] for c in STAT_CONDITIONS]
    agg = [{"model": m, "condition": cn, **{k: r[k] for k in ("mean", "std", "n_seed")}}
           for m in MODELS for cn, r in results[m].items()]
    pd.DataFrame(agg).to_csv(out_dir / "metrics" / "aggregate_rmse.csv", index=False)

    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15) ===")
    log(f"{'Model':<13}{'condition':<16}{'RMSE':>10}{'R2':>9}{'MAE':>9}")
    log("-" * 58)
    rows = met.set_index(["model_type", "condition"])
    for m in MODELS:
        for cn in cond_names:
            r = rows.loc[(m, cn)]
            log(f"{m:<13}{cn:<16}{r['rmse_mean']:>10.4f}{r['r2_mean']:>9.3f}{r['mae_mean']:>9.4f}")
        best_cond = min(cond_names, key=lambda cn: rows.loc[(m, cn)]["rmse_mean"])
        log(f"  -> best for {m}: {best_cond} ({rows.loc[(m, best_cond)]['rmse_mean']:.6f})")

    log("\n=== Reference anchors (not rerun) ===")
    log("  4-sensor Absmax-only (I1_S7/S8): FeatLSTM=0.086069 FeatGRU=0.087448 FeatTCN=0.101161 XGBoost=0.136998")
    log("  Official 3stat_nomean(15d,B1_S12): FeatLSTM=0.093037 FeatGRU=0.096631 FeatTCN=0.108679 "
        "XGBoost=0.115984 RandomForest=0.121971")

    summary = {"experiment": "I1_S9_ac_only_absmax_vs_moving",
               "sensor": AC_SENSOR, "conditions": cond_names, "segment": "Full",
               "extrapolated_runs": {"7_8": 0.477404},
               "models": MODELS, "seeds": SEEDS, "noise_augmentation": False,
               "moving_window": {"window": 3000, "stride": 1000, "n_windows": 7},
               "reference_anchors": {
                   "4sensor_absmax_only": {"FeatLSTM": 0.086069, "FeatGRU": 0.087448,
                                            "FeatTCN": 0.101161, "XGBoost": 0.136998},
                   "official_3stat_nomean_15dim_B1_S12": {"FeatLSTM": 0.093037, "FeatGRU": 0.096631,
                                                           "FeatTCN": 0.108679, "XGBoost": 0.115984,
                                                           "RandomForest": 0.121971},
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
