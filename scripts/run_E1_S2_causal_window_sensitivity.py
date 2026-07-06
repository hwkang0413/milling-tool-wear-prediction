#!/usr/bin/env python3
"""E1_S2: Causal sliding-window sensitivity — '예측에 직전 몇 개 run을 보는 게 좋은가'.

S1(꼬리 truncation)의 의도와 다른 설계를 교정한 재실험. 핵심:
  - run T의 VB 예측 입력 = **직전 N개(현재 T 포함) run의 Delta+Meta 윈도우** [T-N+1 .. T].
    N=1 → 현재 run만(이력 無), N=all → [first..T](전체 인과 이력).
  - **평가는 N과 무관하게 모든 observed run에 대해 동일**하게 수행 → S1의 'subset 교란' 제거.
  - 모델 2종 FeatGRU + FeatLSTM 모두 실험.

통제변수: 4센서 AC+vT+vS+aS(mask=45)·Delta+Meta 19-dim·Full·MSE·LOCV-15 observed-VB·5-seed.
하이퍼파라미터·정규화는 B1/E1_S1과 동일. 산출물: predictions.csv + vb_trajectories.
출력: experiments/executions/E1/S2/<ts>_causal_window_sensitivity/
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
sys.path.insert(0, str(ROOT / "scripts"))
from _artifacts import (collect, save_predictions, plot_case_trajectories,  # noqa: E402
                        locv_metrics_from_predictions)

CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1, 2), (1, 3), (1, 5), (1, 16), (2, 6), (8, 4), (11, 7), (11, 14), (11, 17),
    (12, 4), (12, 10), (13, 1), (13, 2), (14, 1), (14, 5), (15, 1), (16, 1), (16, 2), (16, 4),
}
SENSORS = ["smcAC", "vib_table", "vib_spindle", "AE_spindle"]   # 4센서 AC+vT+vS+aS
META_FEATURES = ["DOC", "feed", "material"]
SEEDS = [0, 1, 2, 3, 4]
THRESH = 1e6
MODELS = ["FeatGRU", "FeatLSTM"]
N_CONDS = [("N=1", 1), ("N=2", 2), ("N=3", 3), ("N=5", 5), ("N=10", 10), ("N=all", None)]
RNN_CFG = dict(hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
               lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0)


def parse_signal(value):
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([np.mean(arr), np.sqrt(np.mean(arr ** 2)), np.std(arr), np.abs(arr).max()])


def preprocess(process):
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def build_case_feats(signal_df, proc_clean):
    """case별 [run 순서] Delta+Meta(19-dim) 행렬. delta 기준 = case 첫 run."""
    raw = {}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        raw[(c, r)] = np.concatenate([extract_features(arrays[s]) for s in SENSORS])
    cases = {}
    for c in CASE_SCOPE:
        rows = sorted([(int(row.run), float(row.VB)) for row in
                       proc_clean[proc_clean["case"] == c].itertuples(index=False)
                       if (c, int(row.run)) in raw], key=lambda x: x[0])
        if not rows:
            continue
        ref = raw[(c, rows[0][0])]
        meta_lkp = {int(row.run): np.array([float(getattr(row, m, 0.0)) for m in META_FEATURES])
                    for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)}
        feats, vbs, runs = [], [], []
        for run_id, vb in rows:
            delta = raw[(c, run_id)] - ref
            delta = np.where(np.isfinite(delta), delta, 0.0)
            feats.append(np.concatenate([delta, meta_lkp[run_id]]).astype(np.float32))
            vbs.append(vb); runs.append(run_id)
        cases[c] = {"feat": np.stack(feats), "vb": np.array(vbs, np.float32),
                    "runs": np.array(runs, int)}
    return cases


def make_windows(cases, case_ids, n_limit):
    """각 run T → 윈도우 [max(0,t-N+1)..t] (현재 포함). returns list of (window[L,19], vb_T, case, run)."""
    samples = []
    for c in case_ids:
        info = cases[c]
        F, V, R = info["feat"], info["vb"], info["runs"]
        for t in range(len(R)):
            lo = 0 if n_limit is None else max(0, t - n_limit + 1)
            samples.append((F[lo:t + 1], float(V[t]), c, int(R[t])))
    return samples


class DeltaMetaRNN(nn.Module):
    def __init__(self, input_dim, cell):
        super().__init__()
        rnn = nn.GRU if cell == "FeatGRU" else nn.LSTM
        self.rnn = rnn(input_dim, RNN_CFG["hidden_size"], RNN_CFG["num_layers"],
                       batch_first=True, dropout=RNN_CFG["dropout"])
        self.head = nn.Sequential(nn.Linear(RNN_CFG["hidden_size"], RNN_CFG["head_hidden"]),
                                  nn.ReLU(), nn.Linear(RNN_CFG["head_hidden"], 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        last = out[torch.arange(out.size(0)), lengths - 1]   # 마지막 유효 timestep
        return self.head(last).squeeze(-1)


def pad_batch(windows, device):
    lengths = torch.tensor([len(w) for w in windows])
    x = nn.utils.rnn.pad_sequence([torch.tensor(w, dtype=torch.float32) for w in windows],
                                  batch_first=True)
    return x.to(device), lengths


def fit_predict(train_s, test_s, cell, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = DeltaMetaRNN(19, cell).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    y = np.array([s[1] for s in train_s], np.float32)
    ymu, ysd = float(y.mean()), max(float(y.std()), 1e-8)
    Xw = [s[0] for s in train_s]
    x_all, len_all = pad_batch(Xw, device)
    y_all = torch.tensor((y - ymu) / ysd, dtype=torch.float32).to(device)
    n = len(train_s); bs = 64
    model.train()
    for _ in range(RNN_CFG["epochs"]):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            pred = model(x_all[idx], len_all[idx])
            loss = ((pred - y_all[idx]) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
            opt.step()
        sch.step()
    model.eval()
    xt, lent = pad_batch([s[0] for s in test_s], device)
    with torch.no_grad():
        pred = model(xt, lent).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def run_locv(cases, cell, n_limit, seed, collector, model_name):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in cases]
        train_s = make_windows(cases, train_ids, n_limit)
        test_s = make_windows(cases, [tc], n_limit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = fit_predict(train_s, test_s, cell, device_g, seed)
        runs = np.array([s[3] for s in test_s], int)
        vb_true = np.array([s[1] for s in test_s], np.float32)
        collect(collector, model_name, seed, tc, runs, vb_true, pred, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(vb_true[obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


device_g = None


def main():
    global device_g
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        RNN_CFG["epochs"] = 2

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/E1/S2" / f"{ts}_causal_window_sensitivity{'_smoke' if args.smoke else ''}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []
    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True); log_lines.append(line)

    log("=== E1_S2: Causal sliding-window sensitivity (FeatGRU + FeatLSTM) ===")
    log("N=window length ending at T (현재 포함). 평가=전 observed run 고정.")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    cases = build_case_feats(signal_df, proc_clean)
    device_g = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"cases={len(cases)}, runs={sum(len(v['runs']) for v in cases.values())}, device={device_g}")

    conds = N_CONDS[:2] if args.smoke else N_CONDS
    models = MODELS[:1] if args.smoke else MODELS
    seeds = SEEDS[:1] if args.smoke else SEEDS

    results = {m: {} for m in models}
    pred_rows = []
    t0 = time_mod.time()
    for cell in models:
        for nlabel, nlim in conds:
            tc0 = time_mod.time()
            srm = []
            for seed in seeds:
                rmse = run_locv(cases, cell, nlim, seed, pred_rows, f"{cell}::{nlabel}")
                srm.append(rmse)
            results[cell][nlabel] = {"mean": float(np.mean(srm)), "std": float(np.std(srm))}
            log(f"  {cell:<9} {nlabel:<6} RMSE={np.mean(srm):.6f}±{np.std(srm):.6f}  [{time_mod.time()-tc0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="E1_S2: Causal window — Case-wise VB Trajectory")
    met = locv_metrics_from_predictions(pred_df)
    met[["model_cell", "n_cond"]] = met["model"].str.split("::", expand=True)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15, 평가 subset 고정) ===")
    rows = met.set_index(["model_cell", "n_cond"])
    for cell in models:
        log(f"-- {cell} --")
        for nlabel, _ in conds:
            r = rows.loc[(cell, nlabel)]
            log(f"   {nlabel:<6} RMSE={r['rmse_mean']:.4f}  R2={r['r2_mean']:+.3f}  MAE={r['mae_mean']:.4f}")
    summary = {"experiment": "E1_S2_causal_window_sensitivity",
               "definition": "N = causal window length ending at and including target run T; eval=all observed runs (fixed across N)",
               "models": models, "n_conditions": [c[0] for c in conds], "seeds": seeds,
               "sensors": SENSORS, "elapsed_s": round(time_mod.time() - t0, 1),
               "metrics": met[["model_cell", "n_cond", "rmse_mean", "rmse_std", "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")


if __name__ == "__main__":
    main()
