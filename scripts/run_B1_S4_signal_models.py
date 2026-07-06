#!/usr/bin/env python3
"""B1_S4: Raw-signal models — SignalCNN & SignalGRU(downsampled).

B1 통제변수에 맞춘 raw-signal end-to-end 비교(입력표현만 단일변수 변동):
  센서 AC+vT+vS+aS(4) raw 신호 · segment=Full(전체 run, 9000 timesteps) · 손실 MSE ·
  LOCV-15 observed-VB-only · 5-seed · no leakage(prev-VB 미사용).
  - SignalCNN : Conv1d(7→5→3)+BN+MaxPool → GAP → FC(64,1)  (전체 길이)
  - SignalGRU : GRU(64×2) over raw, **Cai2020식 1/2 downsample(::2)** → FC(32,1)

하이퍼파라미터는 구 B3 신호모델과 동일. 산출물 정책: predictions.csv + vb_trajectories.
출력: experiments/executions/B1/S4/<ts>_signal_models/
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
sys.path.insert(0, str(ROOT / "scripts"))
from _artifacts import (collect, save_predictions, plot_case_trajectories,  # noqa: E402
                        locv_metrics_from_predictions)

CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1, 2), (1, 3), (1, 5), (1, 16), (2, 6), (8, 4), (11, 7), (11, 14), (11, 17),
    (12, 4), (12, 10), (13, 1), (13, 2), (14, 1), (14, 5), (15, 1), (16, 1), (16, 2), (16, 4),
}
SIGNAL_SENSORS = ["smcAC", "vib_table", "vib_spindle", "AE_spindle"]   # AC+vT+vS+aS (4, 정책)
SEEDS = [0, 1, 2, 3, 4]
THRESH = 1e6
SIG_EPOCHS = 150
SIG_LR = 1e-3
SIG_BATCH = 32
SIG_CNN_CH = [32, 64, 128]
SIG_GRU_HID = 64
SIG_GRU_LAY = 2
GRU_DOWNSAMPLE = 2   # Cai2020식 1/2 downsampling — SignalGRU에만 적용


def parse_signal(value: object) -> np.ndarray:
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def compute_sig_len(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> int:
    lens = []
    for row in proc_clean.itertuples(index=False):
        sr = signal_df[(signal_df["case"] == int(row.case)) & (signal_df["run"] == int(row.run))]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrs = [parse_signal(sr[s]) for s in SIGNAL_SENSORS]
        lens.append(min(len(a) for a in arrs))
    return int(np.percentile(lens, 10)) if lens else 0


def build_signal_cache(signal_df, proc_clean, sig_len):
    cache = {}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrs = [parse_signal(sr[s]) for s in SIGNAL_SENSORS]
        if any(np.abs(a).max() > THRESH for a in arrs):
            continue
        stacked = np.zeros((sig_len, len(SIGNAL_SENSORS)), dtype=np.float32)
        for j, a in enumerate(arrs):
            a = a[:sig_len].astype(np.float32)
            stacked[:len(a), j] = a
        cache[(c, r)] = stacked
    return cache


class SignalCNN(nn.Module):
    def __init__(self, n_channels: int) -> None:
        super().__init__()
        chs = SIG_CNN_CH
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, chs[0], 7, padding=3), nn.BatchNorm1d(chs[0]), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(chs[0], chs[1], 5, padding=2), nn.BatchNorm1d(chs[1]), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(chs[1], chs[2], 3, padding=1), nn.BatchNorm1d(chs[2]), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(chs[2], 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):                       # (B, C, T)
        return self.head(self.encoder(x)).squeeze(-1)


class SignalGRUModel(nn.Module):
    def __init__(self, n_channels: int) -> None:
        super().__init__()
        self.gru = nn.GRU(n_channels, SIG_GRU_HID, SIG_GRU_LAY, batch_first=True,
                          dropout=0.1 if SIG_GRU_LAY > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(SIG_GRU_HID, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                       # (B, T, C)
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


def signal_locv_seed(sig_cache, proc_clean, model_name, is_cnn, downsample, device, seed,
                     collector):
    n_ch = len(SIGNAL_SENSORS)
    rmses = []
    for tc in CASE_SCOPE:
        tr_rows = proc_clean[proc_clean["case"] != tc]
        te_rows = proc_clean[proc_clean["case"] == tc].sort_values("run")

        def get(rows):
            sigs, vbs, runs = [], [], []
            for row in rows.itertuples(index=False):
                k = (int(row.case), int(row.run))
                if k not in sig_cache:
                    continue
                sigs.append(sig_cache[k]); vbs.append(float(row.VB)); runs.append(int(row.run))
            return np.stack(sigs), np.array(vbs, np.float32), np.array(runs, int)

        X_tr, y_tr, _ = get(tr_rows)
        X_te, y_te, runs_te = get(te_rows)
        if len(X_tr) == 0 or len(X_te) == 0:
            continue

        L = X_tr.shape[1]
        scaler = StandardScaler().fit(X_tr.reshape(-1, n_ch))
        X_tr = scaler.transform(X_tr.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)
        X_te = scaler.transform(X_te.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)
        if downsample > 1:
            X_tr = X_tr[:, ::downsample, :]
            X_te = X_te[:, ::downsample, :]

        if is_cnn:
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
        model = (SignalCNN(n_ch) if is_cnn else SignalGRUModel(n_ch)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=SIG_LR)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SIG_EPOCHS)
        n_train = len(X_tr_t)
        model.train()
        for _ in range(SIG_EPOCHS):
            perm = torch.randperm(n_train)
            for i in range(0, n_train, SIG_BATCH):
                idx = perm[i:i + SIG_BATCH]
                opt.zero_grad()
                loss = ((model(X_tr_t[idx]) - y_tr_t[idx]) ** 2).mean()
                loss.backward(); opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            y_pred = (model(X_te_t).cpu().numpy() * y_std + y_mean)
        y_pred = np.clip(y_pred, 0.0, None)

        collect(collector, model_name, seed, tc, runs_te, y_te, y_pred, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs_te])
        if obs.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(y_te[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/B1/S4" / f"{ts}_signal_models"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []
    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True); log_lines.append(line)

    log("=== B1_S4: Raw-signal models (SignalCNN, SignalGRU-downsampled) ===")
    log(f"Sensors={SIGNAL_SENSORS}, MSE, LOCV-15 observed-VB, seeds={SEEDS}, no-leakage")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                            usecols=["case", "run"] + SIGNAL_SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    sig_len = compute_sig_len(signal_df, proc_clean)
    sig_cache = build_signal_cache(signal_df, proc_clean, sig_len)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Clean runs: {len(proc_clean)}, sig_len={sig_len}, cache={len(sig_cache)}, device={device}")

    MODELS = [
        ("SignalCNN", True, 1),
        ("SignalGRU", False, GRU_DOWNSAMPLE),
    ]
    results = {}
    pred_rows = []
    t_total = time_mod.time()
    for name, is_cnn, ds in MODELS:
        t0 = time_mod.time()
        seed_rmses = []
        for seed in SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rmse = signal_locv_seed(sig_cache, proc_clean, name, is_cnn, ds, device, seed, pred_rows)
            seed_rmses.append(rmse)
        results[name] = {"mean": float(np.mean(seed_rmses)), "std": float(np.std(seed_rmses)),
                         "seed_rmses": seed_rmses, "downsample": ds, "seq_len": sig_len // ds}
        log(f"  {name:<11} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
            f"ds={ds} seqlen={sig_len // ds}  [{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="B1_S4: Raw-signal models — Case-wise VB Trajectory")
    met = locv_metrics_from_predictions(pred_df)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)
    pd.DataFrame([{"model": k, **{kk: v[kk] for kk in ("mean", "std", "downsample", "seq_len")}}
                  for k, v in results.items()]).to_csv(out_dir / "metrics" / "aggregate_rmse.csv", index=False)

    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15) ===")
    rows = met.set_index("model")
    log(f"{'Model':<12}{'RMSE':>10}{'R2':>9}{'MAE':>9}")
    for name, _, _ in MODELS:
        r = rows.loc[name]
        log(f"{name:<12}{r['rmse_mean']:>10.4f}{r['r2_mean']:>9.3f}{r['mae_mean']:>9.4f}")
    log("\nAnchor B1_S1: FeatLSTM 0.095934 / FeatGRU 0.103496")

    summary = {"experiment": "B1_S4_signal_models", "sensors": SIGNAL_SENSORS,
               "sig_len": sig_len, "gru_downsample": GRU_DOWNSAMPLE, "seeds": SEEDS,
               "elapsed_s": round(time_mod.time() - t_total, 1),
               "metrics": met[["model", "rmse_mean", "rmse_std", "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")


if __name__ == "__main__":
    main()
