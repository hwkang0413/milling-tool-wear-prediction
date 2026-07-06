#!/usr/bin/env python3
"""I1_S6: Feature Component Ablation (6 conditions) with the 3-stat_nomean stat-set.

I1_S5(2026-07-06) re-ran the 6 feature-composition conditions (Raw/Delta/Raw+Delta/
Raw+Meta/Delta+Meta/Raw+Delta+Meta) under EXTRAPOLATED_RUNS but used the full 4-stat
[mean,rms,std,absmax] block throughout — it never combined the S4 finding (mean stat is
redundant with rms for vT/vS/aS, r=0.996-0.998 per I17_S1, and removing it improves
FeatLSTM/FeatGRU) with the feature-component axis. This script re-runs all 6 conditions
using the 3-stat_nomean [rms,std,absmax] block instead, same 4 models
(FeatLSTM/FeatGRU/XGBoost/RandomForest), 4-sensor AC+vT+vS+aS, EXTRAPOLATED_RUNS included,
5-seed. The Delta+Meta row here should reproduce I1_S4's 3stat_nomean numbers exactly
(sanity check).

Conditions (3-stat [rms,std,absmax] x 4 sensors = 12-dim raw-feature block):
  Raw            : 12-dim (no delta, no meta)
  Delta          : 12-dim (no raw, no meta)
  Raw+Delta      : 24-dim (no meta)
  Raw+Meta       : 15-dim (no delta)
  Delta+Meta     : 15-dim (= I1_S4's "3stat_nomean" condition, sanity anchor)
  Raw+Delta+Meta : 27-dim

Hyperparameters loaded from configs/models/{featlstm,featgru,xgboost,random_forest}.yaml.

Output: experiments/executions/class_I/I1/S6/{timestamp}_feature_component_3stat/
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
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS_4, EXCLUDED_RUNS, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    META_FEATURES, THRESH, SEEDS as _SEEDS_SHARED, preprocess, obs_mask, parse_signal,
)

SEEDS = list(_SEEDS_SHARED)
MODELS = ["FeatLSTM", "FeatGRU", "XGBoost", "RandomForest"]
STOCHASTIC = {"FeatGRU", "FeatLSTM", "RandomForest"}

# (name, use_raw, use_delta, use_meta) — matches I1_S1's FEAT_CONDITIONS exactly
FEAT_CONDITIONS = [
    ("Raw",             True,  False, False),
    ("Delta",           False, True,  False),
    ("Raw+Delta",       True,  True,  False),
    ("Raw+Meta",        True,  False, True),
    ("Delta+Meta",      False, True,  True),   # current adopted (= I1_S4 "4stat")
    ("Raw+Delta+Meta",  True,  True,  True),
]

_featlstm_cfg = load_model_config("featlstm")   # RNN_CFG shared verbatim by FeatGRU/FeatLSTM
RNN_CFG = dict(hidden_size=_featlstm_cfg["architecture"]["hidden_size"],
               num_layers=_featlstm_cfg["architecture"]["num_layers"],
               dropout=_featlstm_cfg["architecture"]["dropout"],
               head_hidden=_featlstm_cfg["architecture"]["head_hidden"],
               lr=_featlstm_cfg["training"]["lr"],
               weight_decay=_featlstm_cfg["training"]["weight_decay"],
               epochs=_featlstm_cfg["training"]["epochs"],
               grad_clip=_featlstm_cfg["training"]["grad_clip"])
_xgb_cfg = load_model_config("xgboost")["hyperparameters"]
XGB_CFG = dict(learning_rate=_xgb_cfg["learning_rate"], n_estimators=_xgb_cfg["n_estimators"],
               max_depth=_xgb_cfg["max_depth"], min_child_weight=_xgb_cfg["min_child_weight"],
               subsample=_xgb_cfg["subsample"], colsample_bytree=_xgb_cfg["colsample_bytree"],
               gamma=_xgb_cfg["gamma"], reg_alpha=_xgb_cfg["reg_alpha"],
               reg_lambda=_xgb_cfg["reg_lambda"], n_jobs=_xgb_cfg["n_jobs"])
_rf_cfg = load_model_config("random_forest")["hyperparameters"]
RF_CFG = dict(n_estimators=_rf_cfg["n_estimators"], max_depth=_rf_cfg["max_depth"],
              n_jobs=_rf_cfg["n_jobs"])


def extract_features(arr: np.ndarray) -> np.ndarray:
    """3-stat_nomean: [rms, std, absmax] — mean dropped (redundant w/ rms, I17_S1/I1_S4)."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([np.sqrt(np.mean(arr ** 2)), np.std(arr), np.abs(arr).max()],
                     dtype=np.float64)


def build_raw_cache(signal_df, proc_clean):
    """(case, run) -> raw 3-stat vector for the 4 sensors, 12-dim."""
    cache = {}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS_4}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        cache[(c, r)] = np.concatenate([extract_features(arrays[s]) for s in SENSORS_4])
    first_run = {}
    for c in proc_clean["case"].unique():
        runs = sorted(rr for (cc, rr) in cache if cc == c)
        if runs:
            first_run[int(c)] = runs[0]
    return cache, first_run


def build_sequences(raw_cache, first_run, proc_clean, use_raw, use_delta, use_meta):
    n_sensor_feats = 3 * len(SENSORS_4)   # 12
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        key = (c, r)
        if key not in raw_cache:
            continue
        raw_vec = raw_cache[key]
        ref_vec = raw_cache.get((c, first_run.get(c, r)), np.zeros(n_sensor_feats))
        delta_vec = raw_vec - ref_vec
        if not np.all(np.isfinite(delta_vec)):
            delta_vec = np.where(np.isfinite(delta_vec), delta_vec, 0.0)
        parts = []
        if use_raw:
            parts.append(raw_vec)
        if use_delta:
            parts.append(delta_vec)
        if use_meta:
            parts.append(np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES]))
        feat = np.concatenate(parts).astype(np.float32)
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
    out_dir = ROOT / "experiments/executions/class_I/I1/S6" / f"{ts}_feature_component_3stat{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I1_S6: Feature component ablation, 3stat_nomean + EXTRAPOLATED_RUNS ===")
    log(f"Sensors=AC+vT+vS+aS, segment=Full, Models={MODELS}, Seeds={SEEDS}")
    log(f"Conditions: {[c[0] for c in FEAT_CONDITIONS]}")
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
    for cond_name, use_raw, use_delta, use_meta in FEAT_CONDITIONS:
        n_sensor_feats = 3 * len(SENSORS_4)
        input_dim = (n_sensor_feats if use_raw else 0) + (n_sensor_feats if use_delta else 0) + \
                    (len(META_FEATURES) if use_meta else 0)
        feature_cols = [f"f{k}" for k in range(input_dim)]
        log(f"\n=== Condition: {cond_name}  (input_dim={input_dim}) ===")
        all_cases = build_sequences(raw_cache, first_run, proc_clean, use_raw, use_delta, use_meta)
        feat_df = cases_to_df(all_cases)
        for model_type in MODELS:
            t0 = time_mod.time()
            seeds_to_run = SEEDS if model_type in STOCHASTIC else [0]
            name = f"{model_type}::{cond_name}"
            seed_rmses = []
            for seed in seeds_to_run:
                if model_type in ("FeatGRU", "FeatLSTM"):
                    rmse = run_rnn_locv_seed(all_cases, input_dim, model_type, device, seed, pred_rows, name)
                else:
                    rmse = run_tabular_locv(feat_df, feature_cols, model_type, seed, pred_rows, name)
                seed_rmses.append(rmse)
            results[model_type][cond_name] = {"mean": float(np.mean(seed_rmses)),
                                              "std": float(np.std(seed_rmses)),
                                              "seed_rmses": seed_rmses, "n_seed": len(seeds_to_run)}
            log(f"  {model_type:<14} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"n_seed={len(seeds_to_run)}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I1_S6: Feature component ablation (3stat_nomean) — Case-wise VB Trajectory")

    met = locv_metrics_from_predictions(pred_df)
    met[["model_type", "condition"]] = met["model"].str.split("::", expand=True)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    cond_names = [c[0] for c in FEAT_CONDITIONS]
    agg = [{"model": m, "condition": cn, **{k: r[k] for k in ("mean", "std", "n_seed")}}
           for m in MODELS for cn, r in results[m].items()]
    pd.DataFrame(agg).to_csv(out_dir / "metrics" / "aggregate_rmse.csv", index=False)

    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15) ===")
    log(f"{'Model':<13}{'condition':<18}{'RMSE':>10}{'R2':>9}{'MAE':>9}")
    log("-" * 60)
    rows = met.set_index(["model_type", "condition"])
    for m in MODELS:
        for cn in cond_names:
            r = rows.loc[(m, cn)]
            log(f"{m:<13}{cn:<18}{r['rmse_mean']:>10.4f}{r['r2_mean']:>9.3f}{r['mae_mean']:>9.4f}")
        best_cond = min(cond_names, key=lambda cn: rows.loc[(m, cn)]["rmse_mean"])
        log(f"  -> best for {m}: {best_cond} ({rows.loc[(m, best_cond)]['rmse_mean']:.6f})")

    summary = {"experiment": "I1_S6_feature_component_3stat",
               "conditions": [c[0] for c in FEAT_CONDITIONS], "sensors": SENSORS_4, "segment": "Full",
               "extrapolated_runs": {"7_8": 0.477404},
               "models": MODELS, "seeds": SEEDS,
               "elapsed_s": round(time_mod.time() - t_total, 1),
               "metrics": met[["model_type", "condition", "rmse_mean", "rmse_std",
                               "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
