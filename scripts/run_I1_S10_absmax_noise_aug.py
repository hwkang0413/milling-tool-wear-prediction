#!/usr/bin/env python3
"""I1_S10: Feature Noise Augmentation on top of Absmax-only (FeatLSTM, FeatGRU).

I1_S7/S8 found Absmax-only (4 sensors x absmax + meta, 7-dim Delta+Meta) beats the
official multi-stat baseline for all 3 sequence models (FeatLSTM 0.086069, FeatGRU
0.087448, FeatTCN 0.101161). Separately, I4_S2/S3 found that Gaussian noise
augmentation on the raw feature block (sensor-measurement-noise simulation,
sigma_d = alpha * std(feature_d over train), added every training epoch, clean at
test) improved the *old* 19-dim Delta+Meta feature for FeatLSTM (best NoiseAug_a15,
alpha=0.15, RMSE 0.088379, -7.9% vs its baseline). This script combines the two:
apply the same noise-augmentation technique directly to the 4-dim absmax raw block
(before delta), for FeatLSTM and FeatGRU only (per user request — not FeatTCN/XGBoost
this time).

Noise mechanics (identical to I4_S2/S3): sigma_d = alpha * std(raw_d over train-fold
runs), independent Gaussian noise added to the raw absmax value of every run
(including the case's reference/first run, since delta = (raw_j+eps_j) - (raw_1+eps_1))
at every training epoch; test time uses clean (noise-free) features. Meta
(DOC/feed/material) is never noised.

Alpha conditions: [0.05, 0.10, 0.15, 0.20] bracketing I4_S2/S3's best (0.15) on the
old feature set, + Baseline (no noise, = I1_S7's Absmax-only number, sanity anchor).

Controls fixed as in I1_S7: A1 LOCV-15 observed-VB-only, A2 EXTRAPOLATED_RUNS, A3
4-sensor AC+vT+vS+aS, A4 Full segment, A6 meta, A8 MSE loss, 5-seed. Hyperparameters
loaded from configs/models/{featlstm,featgru}.yaml.

Reference anchors (not rerun): FeatLSTM Absmax-only baseline (I1_S7) = 0.086069;
FeatGRU Absmax-only baseline (I1_S8) = 0.087448.

Output: experiments/executions/class_I/I1/S10/{timestamp}_absmax_noise_aug/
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
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS_4, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    META_FEATURES, THRESH, SEEDS as _SEEDS_SHARED, preprocess, obs_mask, parse_signal,
)

SEEDS = list(_SEEDS_SHARED)
MODELS = ["FeatLSTM", "FeatGRU"]
ALPHA_CONDITIONS = [0.05, 0.10, 0.15, 0.20]   # brackets I4_S2/S3's best (0.15) on the old feature set
ARM_NAMES = ["Baseline"] + [f"NoiseAug_a{int(a*100):02d}" for a in ALPHA_CONDITIONS]
ARM_ALPHAS = [None] + ALPHA_CONDITIONS

_featlstm_cfg = load_model_config("featlstm")   # RNN_CFG shared verbatim by FeatGRU/FeatLSTM
RNN_CFG = dict(hidden_size=_featlstm_cfg["architecture"]["hidden_size"],
               num_layers=_featlstm_cfg["architecture"]["num_layers"],
               dropout=_featlstm_cfg["architecture"]["dropout"],
               head_hidden=_featlstm_cfg["architecture"]["head_hidden"],
               lr=_featlstm_cfg["training"]["lr"],
               weight_decay=_featlstm_cfg["training"]["weight_decay"],
               epochs=_featlstm_cfg["training"]["epochs"],
               grad_clip=_featlstm_cfg["training"]["grad_clip"])


def extract_absmax4(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return float(np.abs(arr).max())


def build_cases(signal_df, proc_clean):
    """case -> {raw:[n_runs,4] absmax per sensor, meta:[n_runs,3], vb, runs, n_runs}."""
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS_4}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        raw_vec = np.array([extract_absmax4(arrays[s]) for s in SENSORS_4], dtype=np.float32)
        meta_vec = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
        vb = float(row.VB) if not pd.isna(row.VB) else 0.0
        case_rows[c].append({"raw": raw_vec, "meta": meta_vec, "vb": vb, "run": r})
    cases = {}
    for c, rows in case_rows.items():
        if not rows:
            continue
        rs = sorted(rows, key=lambda x: x["run"])
        cases[c] = {"raw": np.stack([x["raw"] for x in rs]),
                    "meta": np.stack([x["meta"] for x in rs]),
                    "vb": np.array([x["vb"] for x in rs], dtype=np.float32),
                    "runs": np.array([x["run"] for x in rs], dtype=int),
                    "n_runs": len(rs)}
    return cases


def raw_to_feat(raw_mat: np.ndarray, meta_mat: np.ndarray) -> np.ndarray:
    delta = raw_mat - raw_mat[0]
    delta = np.where(np.isfinite(delta), delta, 0.0)
    return np.concatenate([delta, meta_mat], axis=1).astype(np.float32)   # [L, 4+3=7]


def compute_noise_sigma(cases, train_ids, alpha) -> np.ndarray:
    all_raw = np.concatenate([cases[c]["raw"] for c in train_ids], axis=0)
    sigma = alpha * np.std(all_raw, axis=0, ddof=1)
    return np.maximum(sigma, 1e-8).astype(np.float32)


def add_noise(raw_mat, sigma, rng) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, size=raw_mat.shape).astype(np.float32)
    return raw_mat + noise * sigma[np.newaxis, :]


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


def fit_predict(train_cases, test_cases, input_dim, cell_type, device, seed, alpha):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    train_ids = list(train_cases.keys())
    sigma = compute_noise_sigma(train_cases, train_ids, alpha) if alpha is not None else None

    all_vb = np.concatenate([info["vb"] for info in train_cases.values()])
    y_mean, y_std = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNN(input_dim, cell_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=RNN_CFG["epochs"])

    model.train()
    for _ in range(RNN_CFG["epochs"]):
        feats = []
        for c in train_ids:
            raw = train_cases[c]["raw"]
            if sigma is not None:
                raw = add_noise(raw, sigma, rng)
            feats.append(raw_to_feat(raw, train_cases[c]["meta"]))
        tensors = [torch.tensor(f, dtype=torch.float32) for f in feats]
        lengths = torch.tensor([len(f) for f in feats])
        x_train = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0).to(device)
        tgt = [torch.tensor((train_cases[c]["vb"] - y_mean) / y_std, dtype=torch.float32) for c in train_ids]
        y_train = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=float("nan")).to(device)
        mask_tr = ~torch.isnan(y_train)

        optimizer.zero_grad()
        pred = model(x_train, lengths)
        loss = ((pred[mask_tr] - y_train[mask_tr]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        optimizer.step()
        scheduler.step()

    model.eval()
    out = {}
    with torch.no_grad():
        for cid, info in test_cases.items():
            feat = raw_to_feat(info["raw"], info["meta"])   # clean, no noise at test
            x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)
            lengths = torch.tensor([info["n_runs"]])
            p = model(x, lengths).squeeze(0).cpu().numpy()
            out[cid] = p * y_std + y_mean
    return out


def run_locv_seed(all_cases, input_dim, cell_type, device, seed, alpha, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict(train, {tc: all_cases[tc]}, input_dim, cell_type, device, seed, alpha)
        runs = all_cases[tc]["runs"]
        collect(collector, model_name, seed, tc, runs, all_cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][obs], preds[tc][obs]))))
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
    out_dir = ROOT / "experiments/executions/class_I/I1/S10" / f"{ts}_absmax_noise_aug{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I1_S10: Absmax-only + Feature Noise Augmentation (FeatLSTM, FeatGRU) ===")
    log(f"Sensors=AC+vT+vS+aS, segment=Full, Models={MODELS}, Seeds={SEEDS}")
    log(f"Arms: {ARM_NAMES}")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8), device={device}")

    all_cases = build_cases(signal_df, proc_clean)
    input_dim = len(SENSORS_4) + len(META_FEATURES)   # 4 + 3 = 7

    results = {m: {} for m in MODELS}
    pred_rows = []
    t_total = time_mod.time()
    for arm_name, alpha in zip(ARM_NAMES, ARM_ALPHAS):
        log(f"\n=== Arm: {arm_name}  (alpha={alpha}) ===")
        for model_type in MODELS:
            t0 = time_mod.time()
            name = f"{model_type}::{arm_name}"
            seed_rmses = []
            for seed in SEEDS:
                rmse = run_locv_seed(all_cases, input_dim, model_type, device, seed, alpha, pred_rows, name)
                seed_rmses.append(rmse)
            results[model_type][arm_name] = {"mean": float(np.mean(seed_rmses)),
                                             "std": float(np.std(seed_rmses)),
                                             "seed_rmses": seed_rmses, "n_seed": len(SEEDS)}
            log(f"  {model_type:<10} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"n_seed={len(SEEDS)}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I1_S10: Absmax-only + Noise Augmentation — Case-wise VB Trajectory")

    met = locv_metrics_from_predictions(pred_df)
    met[["model_type", "arm"]] = met["model"].str.split("::", expand=True)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    agg = [{"model": m, "arm": an, **{k: r[k] for k in ("mean", "std", "n_seed")}}
           for m in MODELS for an, r in results[m].items()]
    pd.DataFrame(agg).to_csv(out_dir / "metrics" / "aggregate_rmse.csv", index=False)

    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15) ===")
    log(f"{'Model':<10}{'arm':<16}{'RMSE':>10}{'R2':>9}{'MAE':>9}")
    log("-" * 55)
    rows = met.set_index(["model_type", "arm"])
    for m in MODELS:
        for an in ARM_NAMES:
            r = rows.loc[(m, an)]
            log(f"{m:<10}{an:<16}{r['rmse_mean']:>10.4f}{r['r2_mean']:>9.3f}{r['mae_mean']:>9.4f}")
        best_arm = min(ARM_NAMES, key=lambda an: rows.loc[(m, an)]["rmse_mean"])
        log(f"  -> best for {m}: {best_arm} ({rows.loc[(m, best_arm)]['rmse_mean']:.6f})")

    log("\n=== Reference anchors (not rerun) ===")
    log("  FeatLSTM Absmax-only baseline (I1_S7) = 0.086069±0.003001 (should match Baseline arm here)")
    log("  FeatGRU  Absmax-only baseline (I1_S8) = 0.087448±0.002018 (should match Baseline arm here)")

    summary = {"experiment": "I1_S10_absmax_noise_aug",
               "arms": ARM_NAMES, "alphas": ARM_ALPHAS, "sensors": SENSORS_4, "segment": "Full",
               "extrapolated_runs": {"7_8": 0.477404},
               "models": MODELS, "seeds": SEEDS,
               "reference_anchors": {"FeatLSTM_Absmax_only_I1_S7": 0.086069,
                                     "FeatGRU_Absmax_only_I1_S8": 0.087448},
               "elapsed_s": round(time_mod.time() - t_total, 1),
               "metrics": met[["model_type", "arm", "rmse_mean", "rmse_std",
                               "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
