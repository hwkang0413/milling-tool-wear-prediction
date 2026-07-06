#!/usr/bin/env python3
"""I1_S3: Stat-set ablation — drop 'mean' (RMS+STD+absmax) vs baseline 4-stat.

Control Variable: B2_S1과 동일 조건(4센서 AC+vT+vS+aS, segment=Full, Delta+Meta,
LOCV-15 observed-VB, MSE, 5-seed[RF 포함]/XGB 1-seed). **stat 집합만** 단일변수로 변동.
  - 4stat        : [mean, rms, std, absmax]  → 4×4센서+3meta = 19-dim  (= B2 Full 재현)
  - 3stat_nomean : [rms, std, absmax]        → 3×4센서+3meta = 15-dim

4모델(FeatLSTM/FeatGRU/XGBoost/RandomForest)에 대해 두 stat-set의 RMSE/R²/MAE 비교.
산출물 정책: per-run predictions.csv + case별 vb_trajectories.
exec: experiments/executions/I1/S3/<ts>_stat_ablation_nomean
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
sys.path.insert(0, str(ROOT / "scripts"))
from _artifacts import (collect, save_predictions, plot_case_trajectories,  # noqa: E402
                        locv_metrics_from_predictions)

CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1, 2), (1, 3), (1, 5), (1, 16), (2, 6), (8, 4), (11, 7), (11, 14), (11, 17),
    (12, 4), (12, 10), (13, 1), (13, 2), (14, 1), (14, 5), (15, 1), (16, 1), (16, 2), (16, 4),
}
SENSORS = ["smcAC", "vib_table", "vib_spindle", "AE_spindle"]   # 4센서 AC+vT+vS+aS (고정센서 정책)
META_FEATURES = ["DOC", "feed", "material"]
SEEDS = [0, 1, 2, 3, 4]
THRESH = 1e6
MODELS = ["FeatLSTM", "FeatGRU", "XGBoost", "RandomForest"]
STOCHASTIC = {"FeatGRU", "FeatLSTM", "RandomForest"}

STAT_SETS = {
    "4stat": ["mean", "rms", "std", "absmax"],
    "3stat_nomean": ["rms", "std", "absmax"],
}

RNN_CFG = dict(hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
               lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0)
XGB_CFG = dict(learning_rate=0.03, n_estimators=600, max_depth=3, min_child_weight=8,
               subsample=0.8, colsample_bytree=0.9, gamma=0.0, reg_alpha=0.0,
               reg_lambda=1.0, n_jobs=4)
RF_CFG = dict(n_estimators=200, max_depth=None, n_jobs=4)

_STAT_FN = {
    "mean": lambda a: np.mean(a),
    "rms": lambda a: np.sqrt(np.mean(a ** 2)),
    "std": lambda a: np.std(a),
    "absmax": lambda a: np.abs(a).max(),
}


def parse_signal(value: object) -> np.ndarray:
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr: np.ndarray, stats: list[str]) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([_STAT_FN[s](arr) for s in stats], dtype=np.float64)


def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def build_raw_cache(signal_df, proc_clean, stats):
    cache = {}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        cache[(c, r)] = np.concatenate([extract_features(arrays[s], stats) for s in SENSORS])
    first_run = {}
    for c in proc_clean["case"].unique():
        runs = sorted(rr for (cc, rr) in cache if cc == c)
        if runs:
            first_run[int(c)] = runs[0]
    return cache, first_run


def build_delta_meta(raw_cache, first_run, proc_clean, n_sensor_feats):
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        if (c, r) not in raw_cache:
            continue
        raw_vec = raw_cache[(c, r)]
        ref = raw_cache.get((c, first_run.get(c, r)), np.zeros(n_sensor_feats))
        delta = raw_vec - ref
        if not np.all(np.isfinite(delta)):
            delta = np.where(np.isfinite(delta), delta, 0.0)
        meta = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES])
        feat = np.concatenate([delta, meta]).astype(np.float32)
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
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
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
        obs = test_df.apply(lambda r: (int(r["case_id"]), int(r["run"])) not in NON_OBSERVED_RUNS, axis=1).to_numpy()
        if obs.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(test_df["VB"].to_numpy(float)[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/I1/S3" / f"{ts}_stat_ablation_nomean"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []
    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True); log_lines.append(line)

    log("=== I1_S3: Stat-set ablation (drop mean) ===")
    log(f"Sensors=AC+vT+vS+aS, segment=Full, Models={MODELS}, Seeds={SEEDS}")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Clean runs: {len(proc_clean)}, device={device}")

    results = {m: {} for m in MODELS}
    pred_rows = []
    t_total = time_mod.time()
    for set_name, stats in STAT_SETS.items():
        n_sensor_feats = len(stats) * len(SENSORS)
        input_dim = n_sensor_feats + len(META_FEATURES)
        feature_cols = [f"f{k}" for k in range(input_dim)]
        log(f"\n=== Stat-set: {set_name} = {stats}  (input_dim={input_dim}) ===")
        raw_cache, first_run = build_raw_cache(signal_df, proc_clean, stats)
        all_cases = build_delta_meta(raw_cache, first_run, proc_clean, n_sensor_feats)
        feat_df = cases_to_df(all_cases)
        for model_type in MODELS:
            t0 = time_mod.time()
            seeds_to_run = SEEDS if model_type in STOCHASTIC else [0]
            name = f"{model_type}::{set_name}"
            seed_rmses = []
            for seed in seeds_to_run:
                if model_type in ("FeatGRU", "FeatLSTM"):
                    rmse = run_rnn_locv_seed(all_cases, input_dim, model_type, device, seed, pred_rows, name)
                else:
                    rmse = run_tabular_locv(feat_df, feature_cols, model_type, seed, pred_rows, name)
                seed_rmses.append(rmse)
            results[model_type][set_name] = {"mean": float(np.mean(seed_rmses)),
                                             "std": float(np.std(seed_rmses)),
                                             "seed_rmses": seed_rmses, "n_seed": len(seeds_to_run)}
            log(f"  {model_type:<14} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"n_seed={len(seeds_to_run)}  [{time_mod.time()-t0:.0f}s]")

    # ── 산출물 정책 ──
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I1_S3: Stat ablation — Case-wise VB Trajectory")

    # ── 공통 지표 RMSE+R²+MAE (locv) ──
    met = locv_metrics_from_predictions(pred_df)
    met[["model_type", "stat_set"]] = met["model"].str.split("::", expand=True)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    # aggregate RMSE
    agg = [{"model": m, "stat_set": s, **{k: r[k] for k in ("mean", "std", "n_seed")}}
           for m in MODELS for s, r in results[m].items()]
    pd.DataFrame(agg).to_csv(out_dir / "metrics" / "aggregate_rmse.csv", index=False)

    # ── Summary ──
    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15) ===")
    log(f"{'Model':<13}{'set':<14}{'RMSE':>10}{'R2':>9}{'MAE':>9}")
    log("-" * 55)
    rows = met.set_index(["model_type", "stat_set"])
    for m in MODELS:
        for s in STAT_SETS:
            r = rows.loc[(m, s)]
            log(f"{m:<13}{s:<14}{r['rmse_mean']:>10.4f}{r['r2_mean']:>9.3f}{r['mae_mean']:>9.4f}")
    log("\nΔ (3stat_nomean − 4stat):")
    log(f"{'Model':<13}{'dRMSE':>10}{'dR2':>9}")
    for m in MODELS:
        r4 = rows.loc[(m, "4stat")]; r3 = rows.loc[(m, "3stat_nomean")]
        log(f"{m:<13}{r3['rmse_mean']-r4['rmse_mean']:>+10.4f}{r3['r2_mean']-r4['r2_mean']:>+9.3f}")

    summary = {"experiment": "I1_S3_stat_ablation_nomean",
               "stat_sets": STAT_SETS, "sensors": SENSORS, "segment": "Full",
               "models": MODELS, "seeds": SEEDS,
               "elapsed_s": round(time_mod.time() - t_total, 1),
               "metrics": met[["model_type", "stat_set", "rmse_mean", "rmse_std",
                               "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")


if __name__ == "__main__":
    main()
