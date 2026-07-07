#!/usr/bin/env python3
"""I1_S7: Single-Stat Ablation — keep only 1 of {mean, rms, std, absmax} in Delta+Meta.

I1_S3/S4/S6 established that dropping mean from the 4-stat block [mean,rms,std,absmax]
is (near-)lossless or even beneficial (mean is redundant with rms, r=0.996-0.998 per
I17_S1) — the current official A5 is the resulting 3-stat_nomean [rms,std,absmax],
confirmed at 16-model scale by B1_S12 (FeatLSTM 0.093037, XGBoost 0.115984). This
script pushes the same axis to its extreme: what if only a *single* stat is kept?

A 2026-07-07 EDA (vS vs the other 3 sensors, Spearman rho per stat) showed vS's
correlation structure flips depending on which stat you look at: vS ties loosely to
vT on mean/rms (rho~0.39) but to AC/aS on std/absmax (rho~0.30-0.39) — while AC-aS
are strongly correlated (rho~0.66-0.73) on every stat. This means the 4 stats are not
interchangeable proxies of "the same" cross-sensor structure; collapsing to 1 stat may
implicitly keep or discard vS's independent contribution depending on which stat is
picked. This experiment tests that directly.

Conditions (Delta+Meta structure kept, only the stat block changes — 4 sensors x 1 stat
+ 3 meta = 7-dim, vs current official 3-stat_nomean 15-dim / pre-A5-change 4-stat 19-dim):
  Mean-only     : 4 sensors x mean   + meta3  (7-dim)
  RMS-only      : 4 sensors x rms    + meta3  (7-dim)
  STD-only      : 4 sensors x std    + meta3  (7-dim)
  Absmax-only   : 4 sensors x absmax + meta3  (7-dim)

Models: FeatLSTM, XGBoost only (per user request — not the full B1/I1 model roster).
Controls fixed as in B1_S12/I1_S6: A1 LOCV-15 observed-VB-only, A2 EXTRAPOLATED_RUNS,
A3 4-sensor AC+vT+vS+aS, A4 Full segment, A6 meta{DOC,feed,material}, A8 MSE loss +
FeatLSTM 5-seed / XGBoost 1-seed. Hyperparameters loaded from
configs/models/{featlstm,xgboost}.yaml.

Reference anchors (not rerun here): 4-stat(19-dim, B1_S7) FeatLSTM 0.094252/XGBoost
0.115710; 3-stat_nomean(15-dim, B1_S12/I1_S6) FeatLSTM 0.093037/XGBoost 0.115984.

Output: experiments/executions/class_I/I1/S7/{timestamp}_single_stat_ablation/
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
MODELS = ["FeatLSTM", "XGBoost"]
STOCHASTIC = {"FeatLSTM"}

# (name, stat_index) — index into the 4-stat block [mean, rms, std, absmax]
STAT_NAMES_4 = ["mean", "rms", "std", "absmax"]
STAT_CONDITIONS = [("Mean-only", 0), ("RMS-only", 1), ("STD-only", 2), ("Absmax-only", 3)]

_featlstm_cfg = load_model_config("featlstm")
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


def extract_features_all4(arr: np.ndarray) -> np.ndarray:
    """Full 4-stat block [mean, rms, std, absmax] — single computation, sliced per condition."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([arr.mean(), np.sqrt(np.mean(arr ** 2)), np.std(arr), np.abs(arr).max()],
                     dtype=np.float64)


def build_raw_cache(signal_df, proc_clean):
    """(case, run) -> raw 4-stat vector for the 4 sensors, 16-dim (sensor-major, stat-minor)."""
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
        cache[(c, r)] = np.concatenate([extract_features_all4(arrays[s]) for s in SENSORS_4])
    first_run = {}
    for c in proc_clean["case"].unique():
        runs = sorted(rr for (cc, rr) in cache if cc == c)
        if runs:
            first_run[int(c)] = runs[0]
    return cache, first_run


def build_sequences(raw_cache, first_run, proc_clean, stat_idx):
    """Delta(single stat, 4-dim) + Meta(3-dim) = 7-dim sequences."""
    n_sensors = len(SENSORS_4)
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        key = (c, r)
        if key not in raw_cache:
            continue
        raw_full = raw_cache[key].reshape(n_sensors, 4)          # [sensor, stat]
        ref_full = raw_cache.get((c, first_run.get(c, r)),
                                  np.zeros(n_sensors * 4)).reshape(n_sensors, 4)
        raw_vec = raw_full[:, stat_idx]
        ref_vec = ref_full[:, stat_idx]
        delta_vec = raw_vec - ref_vec
        if not np.all(np.isfinite(delta_vec)):
            delta_vec = np.where(np.isfinite(delta_vec), delta_vec, 0.0)
        meta_vec = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES])
        feat = np.concatenate([delta_vec, meta_vec]).astype(np.float32)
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
    def __init__(self, input_dim):
        super().__init__()
        cfg = RNN_CFG
        self.rnn = nn.LSTM(input_dim, cfg["hidden_size"], cfg["num_layers"],
                            batch_first=True, dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(cfg["hidden_size"], cfg["head_hidden"]),
                                  nn.ReLU(), nn.Linear(cfg["head_hidden"], 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        return self.head(out).squeeze(-1)


def fit_predict_rnn(train_cases, test_cases, input_dim, device, seed):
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


def run_rnn_locv_seed(all_cases, input_dim, device, seed, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_rnn(train, {tc: all_cases[tc]}, input_dim, device, seed)
        runs = all_cases[tc]["runs"]
        collect(collector, model_name, seed, tc, runs, all_cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][obs], preds[tc][obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def run_xgb_locv(feat_df, feature_cols, seed, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        model = XGBRegressor(**XGB_CFG, random_state=seed, verbosity=0)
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
    out_dir = ROOT / "experiments/executions/class_I/I1/S7" / f"{ts}_single_stat_ablation{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I1_S7: Single-stat ablation (Delta+Meta, 1 of {mean,rms,std,absmax}) ===")
    log(f"Sensors=AC+vT+vS+aS, segment=Full, Models={MODELS}, Seeds={SEEDS}")
    log(f"Conditions: {[c[0] for c in STAT_CONDITIONS]}")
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
        feature_cols = [f"f{k}" for k in range(input_dim)]
        log(f"\n=== Condition: {cond_name}  (stat={STAT_NAMES_4[stat_idx]}, input_dim={input_dim}) ===")
        all_cases = build_sequences(raw_cache, first_run, proc_clean, stat_idx)
        feat_df = cases_to_df(all_cases)
        for model_type in MODELS:
            t0 = time_mod.time()
            seeds_to_run = SEEDS if model_type in STOCHASTIC else [0]
            name = f"{model_type}::{cond_name}"
            seed_rmses = []
            for seed in seeds_to_run:
                if model_type == "FeatLSTM":
                    rmse = run_rnn_locv_seed(all_cases, input_dim, device, seed, pred_rows, name)
                else:
                    rmse = run_xgb_locv(feat_df, feature_cols, seed, pred_rows, name)
                seed_rmses.append(rmse)
            results[model_type][cond_name] = {"mean": float(np.mean(seed_rmses)),
                                              "std": float(np.std(seed_rmses)),
                                              "seed_rmses": seed_rmses, "n_seed": len(seeds_to_run)}
            log(f"  {model_type:<10} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"n_seed={len(seeds_to_run)}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I1_S7: Single-stat ablation — Case-wise VB Trajectory")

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
        best_cond = min(cond_names, key=lambda cn: rows.loc[(m, cn)]["rmse_mean"])
        log(f"  -> best for {m}: {best_cond} ({rows.loc[(m, best_cond)]['rmse_mean']:.6f})")

    log("\n=== Reference anchors (not rerun) ===")
    log("  FeatLSTM 4-stat(19-dim, B1_S7)=0.094252 | 3-stat_nomean(15-dim, B1_S12)=0.093037")
    log("  XGBoost  4-stat(19-dim, B1_S7)=0.115710 | 3-stat_nomean(15-dim, B1_S12)=0.115984")

    summary = {"experiment": "I1_S7_single_stat_ablation",
               "conditions": [c[0] for c in STAT_CONDITIONS], "sensors": SENSORS_4, "segment": "Full",
               "extrapolated_runs": {"7_8": 0.477404},
               "models": MODELS, "seeds": SEEDS,
               "reference_anchors": {
                   "FeatLSTM": {"4stat_19dim_B1_S7": 0.094252, "3stat_nomean_15dim_B1_S12": 0.093037},
                   "XGBoost": {"4stat_19dim_B1_S7": 0.115710, "3stat_nomean_15dim_B1_S12": 0.115984},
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
