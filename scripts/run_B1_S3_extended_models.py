#!/usr/bin/env python3
"""B1_S3: Extended feature-model comparison — FeatTCN, Lasso, ElasticNet, PLSR, GPR, BNN.

B1_S1(8 모델)에 6 모델 추가. 입력·통제 전부 B1과 동일(4센서 Delta+Meta 19-dim/Full/MSE/
LOCV-15 observed-VB), 모델만 추가:
  FeatTCN     : run-축 dilated causal 1-D TCN (FeatGRU/LSTM의 TCN 짝, 시퀀스 모델)
  Lasso       : LassoCV (L1)                  run-independent
  ElasticNet  : ElasticNetCV (L1+L2)          run-independent
  PLSR        : Partial Least Squares (10 comp) run-independent
  GPR         : Gaussian Process (Matern+White) run-independent
  BNN         : Bayesian NN = MC-dropout MLP (T=30)  run-independent

run-independent 모델은 표준화 후 run-feature→VB 회귀(LOCV by case). 비교기준 anchor:
FeatLSTM 0.095934 / FeatGRU 0.103496 (B1_S1). 지표 RMSE+R²+MAE.
Output: experiments/executions/B1/S3/{timestamp}_extended_models/
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNetCV, LassoCV
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from scripts.run_B1_S1_comparison_feature_based import (  # noqa: E402
    CASE_SCOPE, MASK, META_FEATURES, NON_OBSERVED_RUNS, N_STAT, RNN_CFG, SENSORS,
    build_delta_meta, build_raw_cache, cases_to_df, obs_mask, preprocess,
)
from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock  # noqa: E402

INPUT_DIM = bin(MASK).count("1") * N_STAT + len(META_FEATURES)   # 4stat→19, 3stat→15
SEEDS = [0, 1, 2, 3, 4]
ANCHOR = {"FeatLSTM(B1)": 0.095934, "FeatGRU(B1)": 0.103496}
MODELS = ["FeatTCN", "Lasso", "ElasticNet", "PLSR", "GPR", "BNN"]
STOCHASTIC = {"FeatTCN", "BNN"}
TCN_CFG = dict(channels=(64, 64, 64), kernel_size=3, dropout=0.1)
BNN_CFG = dict(hidden=(128, 64), p=0.2, epochs=300, lr=1e-3, wd=1e-4, mc=30)


# ─── FeatTCN (run-axis TCN over features) ──────────────────────────────────────
class FeatTCN(nn.Module):
    def __init__(self, input_dim, channels=(64, 64, 64), kernel_size=3, dropout=0.1):
        super().__init__()
        blocks, cin = [], int(input_dim)
        for i, c in enumerate(channels):
            blocks.append(TCNBlock(cin, c, kernel_size, dilation=2 ** i, dropout=dropout))
            cin = c
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(self, x):                       # [B, C, T]
        return self.head(self.tcn(x)).squeeze(1)


def fit_predict_feattcn(all_cases, train_ids, test_id, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = FeatTCN(INPUT_DIM, **TCN_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    train = [all_cases[c] for c in train_ids]
    vbs = [info["vb"] for info in train]
    ymu = float(np.concatenate(vbs).mean()); ysd = max(float(np.concatenate(vbs).std()), 1e-8)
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
        opt.step(); sched.step()
    model.eval()
    info = all_cases[test_id]
    xt = torch.tensor(info["seq"], dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        return model(xt).squeeze(0).cpu().numpy() * ysd + ymu


# ─── BNN = MC-dropout MLP ──────────────────────────────────────────────────────
class BNNMlp(nn.Module):
    def __init__(self, d_in, hidden=(128, 64), p=0.2):
        super().__init__()
        layers, prev = [], int(d_in)
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(float(p))]; prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_predict_bnn(Xtr, ytr, Xte, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    ymu, ysd = float(ytr.mean()), max(float(ytr.std()), 1e-8)
    xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
    yt = torch.tensor((ytr - ymu) / ysd, dtype=torch.float32, device=device)
    model = BNNMlp(Xtr.shape[1], BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])
    model.train()
    for _ in range(BNN_CFG["epochs"]):
        opt.zero_grad()
        loss = ((model(xt) - yt) ** 2).mean()
        loss.backward(); opt.step()
    # MC-dropout: keep dropout active, average T stochastic forward passes
    model.train()
    xe = torch.tensor(Xte, dtype=torch.float32, device=device)
    with torch.no_grad():
        samples = torch.stack([model(xe) for _ in range(BNN_CFG["mc"])], 0).mean(0)
    return np.clip(samples.cpu().numpy() * ysd + ymu, 0.0, None)


# ─── run-independent LOCV (sklearn + BNN) ──────────────────────────────────────
def make_sklearn(name, seed):
    if name == "Lasso":
        return LassoCV(alphas=None, cv=5, max_iter=10000, random_state=seed)
    if name == "ElasticNet":
        return ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1.0], cv=5, max_iter=10000, random_state=seed)
    if name == "PLSR":
        return PLSRegression(n_components=10, scale=False)   # 외부에서 표준화함
    if name == "GPR":
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-2)
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
    raise ValueError(name)


def run_locv(all_cases, feat_df, cols, name, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        if name == "FeatTCN":
            train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
            preds = fit_predict_feattcn(all_cases, train_ids, tc, device, seed)
            runs = all_cases[tc]["runs"]; vb = all_cases[tc]["vb"]
        else:
            test_df = feat_df[feat_df.case_id == tc].sort_values("run")
            train_df = feat_df[feat_df.case_id != tc]
            if test_df.empty or train_df.empty:
                continue
            sc = StandardScaler()
            Xtr = sc.fit_transform(train_df[cols].values); Xte = sc.transform(test_df[cols].values)
            ytr = train_df["VB"].values
            if name == "BNN":
                preds = fit_predict_bnn(Xtr, ytr, Xte, device, seed)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = make_sklearn(name, seed); m.fit(Xtr, ytr)
                    preds = np.clip(np.asarray(m.predict(Xte)).ravel(), 0.0, None)
            runs = test_df["run"].to_numpy(int); vb = test_df["VB"].to_numpy(float)
        collect(collector, name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(np.mean((vb[obs] - preds[obs]) ** 2))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    if args.smoke:
        RNN_CFG["epochs"] = args.epochs or 20; BNN_CFG["epochs"] = 30
    elif args.epochs:
        RNN_CFG["epochs"] = args.epochs

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _nstat_suffix = "" if N_STAT == 4 else f"_nstat{N_STAT}"
    out = ROOT / "experiments" / "executions" / "B1" / "S3" / f"{ts}_extended_models{_nstat_suffix}{'_smoke' if args.smoke else ''}"
    for s in ["metrics", "figures", "logs"]:
        (out / s).mkdir(parents=True, exist_ok=True)
    log_lines = []
    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"; print(line, flush=True); log_lines.append(line)

    log("=== B1_S3: Extended feature-model comparison ===")
    log(f"models={MODELS}  seeds={seeds}  feattcn_epochs={RNN_CFG['epochs']}  input_dim={INPUT_DIM}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc = preprocess(process_df)
    raw_cache, first_run = build_raw_cache(signal_df, proc)
    all_cases = build_delta_meta(raw_cache, first_run, proc)
    feat_df = cases_to_df(all_cases)
    cols = [f"f{k}" for k in range(INPUT_DIM)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"cases={len(all_cases)}  rows={len(feat_df)}  device={device}")

    pred_rows = []; t0 = time_mod.time()
    for name in MODELS:
        ta = time_mod.time()
        ss = seeds if name in STOCHASTIC else [0]
        srm = [run_locv(all_cases, feat_df, cols, name, device, s, pred_rows) for s in ss]
        log(f"  {name:<11} RMSE={np.mean(srm):.6f} ±{np.std(srm):.6f}  n_seed={len(ss)}  [{time_mod.time()-ta:.0f}s]")

    pred_df = save_predictions(pred_rows, out / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out / "figures", title="B1_S3: Extended models Case-wise VB Trajectory")

    md = metric_df.set_index("model")
    order = sorted(MODELS, key=lambda m: float(md.loc[m, "rmse_mean"]))
    fig, ax = plt.subplots(figsize=(10, 5))
    names = order + list(ANCHOR)
    vals = [float(md.loc[m, "rmse_mean"]) for m in order] + list(ANCHOR.values())
    errs = [float(md.loc[m, "rmse_std"]) for m in order] + [0.0] * len(ANCHOR)
    colors = ["#9467bd" if m in STOCHASTIC else "#1f77b4" for m in order] + ["#cccccc"] * len(ANCHOR)
    ax.bar(names, vals, yerr=errs, capsize=4, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Observed-VB RMSE"); ax.set_title("B1_S3: Extended feature-model comparison (+ B1 anchors)")
    ax.grid(axis="y", alpha=.3); fig.tight_layout()
    fig.savefig(out / "figures" / "extended_models_compare.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    log("\n=== SUMMARY (observed-VB, sorted by RMSE) ===")
    for m in order:
        r = md.loc[m]
        log(f"  {m:<11} RMSE={r.rmse_mean:.6f}±{r.rmse_std:.6f}  R2={r.r2_mean:+.4f}  MAE={r.mae_mean:.6f}")
    log(f"  anchors(B1): FeatLSTM={ANCHOR['FeatLSTM(B1)']:.6f}  FeatGRU={ANCHOR['FeatGRU(B1)']:.6f}")
    best = order[0]
    log(f"  best new model: {best} {float(md.loc[best,'rmse_mean']):.6f}")

    summary = {"experiment": "B1_S3_extended_models", "smoke": args.smoke, "models": MODELS, "seeds": seeds,
               "feattcn_epochs": RNN_CFG["epochs"], "tcn_cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in TCN_CFG.items()},
               "bnn_cfg": BNN_CFG, "locv_metrics": metric_df.to_dict("records"), "anchors": ANCHOR,
               "execution_dir": str(out), "elapsed_s": time_mod.time() - t0}
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {time_mod.time()-t0:.0f}s → {out}")


if __name__ == "__main__":
    main()
