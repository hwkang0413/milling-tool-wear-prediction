#!/usr/bin/env python3
"""I1_S11: Feature Component Ablation (6 conditions), extended to the remaining 9 models.

I1_S6(2026-07-06) ran the 6 feature-composition conditions (Raw/Delta/Raw+Delta/
Raw+Meta/Delta+Meta/Raw+Delta+Meta, 3-stat_nomean, EXTRAPOLATED_RUNS) for a 4-model
scope only: FeatLSTM/FeatGRU/XGBoost/RandomForest. This extends the same 6 conditions,
same data pipeline (imported verbatim from I1_S6), to the remaining 9 models in the
B1/I5 pool: Ridge/SVR/Lasso/ElasticNet/PLSR/GPR (ML, 1-seed) + FeatureMLP/BNN (DL-Tab,
5-seed) + FeatTCN (DL-Seq, 5-seed) — completing 13/13 model coverage.

Reuses verbatim: FEAT_CONDITIONS/build_raw_cache/build_sequences/cases_to_df/
extract_features from run_I1_S6_feature_component_3stat.py (identical 3-stat_nomean
12-dim raw-feature block + condition definitions — guarantees the Delta+Meta row here
reproduces I1_S6/B1_S12's official numbers exactly, sanity check); make_sklearn_model/
_NEEDS_SCALE/FeatMLP/BNNMlp/FeatTCN/MLP_LR/MLP_EPOCHS/BNN_CFG from
run_I5_S2_noise_aug_all_b1_3stat.py (same architectures/hyperparameters as the official
13-model pool, just re-pointed at each condition's input_dim instead of the fixed
Delta+Meta 15-dim).

Output: experiments/executions/class_I/I1/S11/{timestamp}_feature_component_9models_3stat/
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS_4, NON_OBSERVED_RUNS, META_FEATURES,
    SEEDS as _SEEDS_SHARED, preprocess, obs_mask,
)
from run_I1_S6_feature_component_3stat import (  # noqa: E402
    FEAT_CONDITIONS, build_raw_cache, build_sequences, cases_to_df,
)
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    make_sklearn_model, _NEEDS_SCALE, FeatMLP, BNNMlp, FeatTCN,
    MLP_LR, MLP_EPOCHS, BNN_CFG, TCN_CFG, RNN_CFG,
)

SEEDS = list(_SEEDS_SHARED)

ML_MODELS = ["Ridge", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR"]           # 1-seed (deterministic, A8)
DL_TAB_MODELS = ["FeatureMLP", "BNN"]                                        # 5-seed
DL_SEQ_MODELS = ["FeatTCN"]                                                  # 5-seed
MODELS = ML_MODELS + DL_TAB_MODELS + DL_SEQ_MODELS                          # 9
STOCHASTIC = set(DL_TAB_MODELS + DL_SEQ_MODELS)


# ─── Tabular ML (Ridge/SVR/Lasso/ElasticNet/PLSR/GPR) ────────────────────────
def run_ml_locv(feat_df, feature_cols, model_name, seed, collector, out_name):
    rmses = []
    for tc in CASE_SCOPE:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        X_tr, y_tr = train_df[feature_cols].to_numpy(np.float32), train_df["VB"].to_numpy(np.float32)
        X_te = test_df[feature_cols].to_numpy(np.float32)
        if model_name in _NEEDS_SCALE:
            scaler = StandardScaler().fit(X_tr)
            X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)
        model = make_sklearn_model(model_name, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_tr, y_tr)
            y_pred = np.clip(np.asarray(model.predict(X_te)).ravel(), 0.0, None)
        collect(collector, out_name, seed, tc, test_df["run"].to_numpy(int),
                test_df["VB"].to_numpy(float), y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(test_df["VB"].to_numpy(float)[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── DL-Tab (FeatureMLP/BNN), flat run-independent ───────────────────────────
def run_mlp_locv(feat_df, feature_cols, input_dim, device, seed, epochs, collector, out_name):
    rmses = []
    for tc in CASE_SCOPE:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        X_tr = train_df[feature_cols].to_numpy(np.float32)
        y_tr = train_df["VB"].to_numpy(np.float32)
        scaler = StandardScaler().fit(X_tr)
        X_tr_t = torch.tensor(scaler.transform(X_tr), dtype=torch.float32).to(device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32).to(device)
        X_te_t = torch.tensor(scaler.transform(test_df[feature_cols].to_numpy(np.float32)),
                              dtype=torch.float32).to(device)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = FeatMLP(input_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            ((model(X_tr_t) - y_tr_t) ** 2).mean().backward()
            opt.step(); sch.step()
        model.eval()
        with torch.no_grad():
            y_pred = np.clip(model(X_te_t).cpu().numpy(), 0.0, None)
        collect(collector, out_name, seed, tc, test_df["run"].to_numpy(int),
                test_df["VB"].to_numpy(float), y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(test_df["VB"].to_numpy(float)[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def run_bnn_locv(feat_df, feature_cols, input_dim, device, seed, epochs, collector, out_name):
    rmses = []
    for tc in CASE_SCOPE:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        X_tr = train_df[feature_cols].to_numpy(np.float32)
        y_tr = train_df["VB"].to_numpy(np.float32)
        scaler = StandardScaler().fit(X_tr)
        X_tr_t = torch.tensor(scaler.transform(X_tr), dtype=torch.float32).to(device)
        X_te_t = torch.tensor(scaler.transform(test_df[feature_cols].to_numpy(np.float32)),
                              dtype=torch.float32).to(device)
        ymu, ysd = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)
        y_tr_t = torch.tensor((y_tr - ymu) / ysd, dtype=torch.float32).to(device)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = BNNMlp(input_dim, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            ((model(X_tr_t) - y_tr_t) ** 2).mean().backward()
            opt.step()
        model.train()  # MC dropout
        with torch.no_grad():
            preds = torch.stack([model(X_te_t) for _ in range(BNN_CFG["mc"])], 0).mean(0)
        y_pred = np.clip(preds.cpu().numpy() * ysd + ymu, 0.0, None)
        collect(collector, out_name, seed, tc, test_df["run"].to_numpy(int),
                test_df["VB"].to_numpy(float), y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(test_df["VB"].to_numpy(float)[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── DL-Seq (FeatTCN), case-level sequence ───────────────────────────────────
def run_tcn_locv(all_cases, input_dim, device, seed, epochs, collector, out_name):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_cases = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        train_ids = list(train_cases)
        all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
        ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = FeatTCN(input_dim, **TCN_CFG).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        tensors = [torch.tensor(train_cases[c]["seq"], dtype=torch.float32) for c in train_ids]
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((model(x)[mask] - y[mask]) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()

        model.eval()
        test_case = all_cases[tc]
        xt = torch.tensor(test_case["seq"], dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
        with torch.no_grad():
            pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
        pred = np.clip(pred, 0.0, None)

        runs = test_case["runs"]
        collect(collector, out_name, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global SEEDS
    seeds_stochastic = [0] if args.smoke else SEEDS
    epochs_mlp = 3 if args.smoke else MLP_EPOCHS
    epochs_bnn = 5 if args.smoke else BNN_CFG["epochs"]
    epochs_tcn = 3 if args.smoke else RNN_CFG["epochs"]

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I1/S11" / f"{ts}_feature_component_9models_3stat{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I1_S11: Feature component ablation, remaining 9 models, 3stat_nomean + EXTRAPOLATED_RUNS ===")
    log(f"Sensors=AC+vT+vS+aS, segment=Full, Models={MODELS}")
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

        for model_name in MODELS:
            t0 = time_mod.time()
            seeds = seeds_stochastic if model_name in STOCHASTIC else [0]
            out_name = f"{model_name}::{cond_name}"
            seed_rmses = []
            for seed in seeds:
                if model_name in ML_MODELS:
                    rmse = run_ml_locv(feat_df, feature_cols, model_name, seed, pred_rows, out_name)
                elif model_name == "FeatureMLP":
                    rmse = run_mlp_locv(feat_df, feature_cols, input_dim, device, seed, epochs_mlp,
                                        pred_rows, out_name)
                elif model_name == "BNN":
                    rmse = run_bnn_locv(feat_df, feature_cols, input_dim, device, seed, epochs_bnn,
                                        pred_rows, out_name)
                elif model_name == "FeatTCN":
                    rmse = run_tcn_locv(all_cases, input_dim, device, seed, epochs_tcn, pred_rows, out_name)
                else:
                    raise ValueError(model_name)
                seed_rmses.append(rmse)
            results[model_name][cond_name] = {"mean": float(np.mean(seed_rmses)),
                                              "std": float(np.std(seed_rmses)),
                                              "seed_rmses": seed_rmses, "n_seed": len(seeds)}
            log(f"  {model_name:<12} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"n_seed={len(seeds)}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I1_S11: Feature component ablation (remaining 9 models) — Case-wise VB Trajectory")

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

    summary = {"experiment": "I1_S11_feature_component_9models_3stat",
               "conditions": [c[0] for c in FEAT_CONDITIONS], "sensors": SENSORS_4, "segment": "Full",
               "extrapolated_runs": {"7_8": 0.477404},
               "models": MODELS, "seeds_stochastic": seeds_stochastic,
               "elapsed_s": round(time_mod.time() - t_total, 1),
               "metrics": met[["model_type", "condition", "rmse_mean", "rmse_std",
                               "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
