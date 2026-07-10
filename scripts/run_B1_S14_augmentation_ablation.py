#!/usr/bin/env python3
"""B1_S14: Label-augmentation ablation — 선형 내삽(interpolation) vs 외삽(extrapolation).

Isolates the two VB label-completion mechanisms baked into the official preprocess()
(run_B1_S7_all16_official_baseline.preprocess / run_I5_S2's preprocess, identical logic):

  1. 외삽 (extrapolation): EXTRAPOLATED_RUNS — currently just Case7 Run8, filled via
     linear-trend extrapolation (2026-07-02 Baseline Protocol / C7R8).
  2. 내삽 (interpolation): interior-gap VB filled via `.interpolate(method="index",
     limit_area="inside")` across a case's run sequence (~19 rows, long-standing default).

Both are enabled in the current official protocol ("내삽+외삽", already computed —
see B1_S12/I5_S2, reused here as the 4th arm without re-running). This script adds the
three arms that were never isolated before:

  없음 (None)       : neither mechanism — those ~20 rows are dropped entirely (dropna).
  내삽만 (InterpOnly): interior interpolation only, Case7 Run8 dropped.
  외삽만 (ExtrapOnly): Case7 Run8 filled, interior gaps dropped.

Key invariant: the observed-VB RMSE evaluation set (NON_OBSERVED_RUNS-excluded, per
[[feedback_observed_vb_only_eval]]) is IDENTICAL across all 4 arms — genuinely-measured
VB points are never touched by either mechanism, so only the *training* set size/density
varies. This makes it a clean single-variable ablation on the A2 label-completion policy.

Models: same 13-model B1/I5 pool (ML(8) + DL-Tab(2) + DL-Seq(3) = FeatGRU/FeatLSTM/
FeatTCN), identical architectures/hyperparameters to I5_S2 — this script differs from
I5_S2 only in what varies (data completion instead of feature noise); no noise injection
here (sigma is always None).

출력: experiments/executions/class_B/B1/S14/<ts>_augmentation_ablation/
"""
from __future__ import annotations

import argparse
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
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock  # noqa: E402

# ─── Constants (identical to I5_S2 / B1_S12) ─────────────────────────────────
CASE_SCOPE    = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SENSORS       = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
EXCLUDED_RUNS    = {(2, 1), (12, 1)}
EXTRAPOLATED_RUNS = {(7, 8): 0.477404}   # C7R8, official Baseline Protocol
NON_OBSERVED_RUNS = {
    (1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
    (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4),
}
META_FEATURES = ["DOC", "feed", "material"]
SEEDS         = [0, 1, 2, 3, 4]
THRESH        = 1e6
N_SENSORS     = len(SENSORS)
MASK          = 45          # AC+vT+vS+aS
N_STAT        = 3           # rms / std / absmax (current official A5)
F_RAW         = bin(MASK).count("1") * N_STAT   # 12
INPUT_DIM     = F_RAW + len(META_FEATURES)        # 15

ML_MODELS     = ["Ridge", "RandomForest", "XGBoost", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR"]
DL_TAB_MODELS = ["FeatureMLP", "BNN"]
DL_SEQ_MODELS = ["FeatGRU", "FeatLSTM", "FeatTCN"]
ALL_MODELS    = ML_MODELS + DL_TAB_MODELS + DL_SEQ_MODELS   # 13

# Data-completion arms actually run here ("Both" reuses existing B1_S12/I5_S2 numbers)
ARM_FLAGS = {
    "None":       dict(fill_extrap=False, fill_interior=False),
    "InterpOnly": dict(fill_extrap=False, fill_interior=True),
    "ExtrapOnly": dict(fill_extrap=True,  fill_interior=False),
}

# HPs — I5_S2/B1_S12과 동일
RNN_CFG = dict(hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
               lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0)
XGB_CFG = dict(learning_rate=0.03, n_estimators=600, max_depth=3, min_child_weight=8,
               subsample=0.8, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, verbosity=0)
RF_CFG  = dict(n_estimators=200, n_jobs=4)
MLP_EPOCHS = 200; MLP_LR = 1e-3; MLP_HIDDEN = [128, 64]
BNN_CFG = dict(hidden=(128, 64), p=0.2, epochs=300, lr=1e-3, wd=1e-4, mc=30)
TCN_CFG = dict(channels=(64, 64, 64), kernel_size=3, dropout=0.1)


# ─── Utils ────────────────────────────────────────────────────────────────────
def parse_signal(value: object) -> np.ndarray:
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([np.sqrt((arr**2).mean()), arr.std(), np.abs(arr).max()], np.float64)


def preprocess(process: pd.DataFrame, fill_extrap: bool, fill_interior: bool) -> pd.DataFrame:
    """Ablation-parameterized variant of the official preprocess(): toggle 외삽/내삽 independently.

    fill_extrap=True, fill_interior=True  -> current official ("Both", not run here, reused).
    Both False -> only the structural run==min_run anchor (VB=0.0) survives; everything
    else that would need filling is dropped via dropna.
    """
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    if fill_extrap:
        for (c, r), vb in EXTRAPOLATED_RUNS.items():
            sel = (df["case"] == c) & (df["run"] == r)
            df.loc[sel & df["VB"].isna(), "VB"] = vb
    if fill_interior:
        df["VB"] = df.groupby("case")["VB"].transform(
            lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def obs_mask(case_id: int, runs: np.ndarray) -> np.ndarray:
    return np.array([(case_id, int(r)) not in NON_OBSERVED_RUNS for r in runs])


# ─── Raw feature cache (before delta), identical to I5_S2 ────────────────────
def build_raw_cases(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> dict[int, dict]:
    sensor_idx = [i * N_STAT + j for i in range(N_SENSORS) if (MASK >> i) & 1 for j in range(N_STAT)]
    raw_cache: dict[tuple[int, int], np.ndarray] = {}

    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        base_len = min(len(a) for a in arrays.values())
        full = np.concatenate([extract_features(arrays[s][:base_len]) for s in SENSORS])
        raw_cache[(c, r)] = full[sensor_idx]

    cases: dict[int, dict] = {}
    for c in CASE_SCOPE:
        rows = sorted(
            [(int(row.run), float(row.VB),
              np.array([float(getattr(row, m, 0.0)) for m in META_FEATURES], np.float32))
             for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
             if (c, int(row.run)) in raw_cache],
            key=lambda x: x[0])
        if not rows:
            continue
        raw_mat  = np.stack([raw_cache[(c, r)] for r, _, _ in rows]).astype(np.float32)
        vbs      = np.array([vb  for _, vb, _ in rows], np.float32)
        metas    = np.stack([m   for _, _, m in rows])
        run_ids  = np.array([r   for r, _, _ in rows], int)
        cases[c] = {"raw": raw_mat, "meta": metas, "vb": vbs, "runs": run_ids, "n_runs": len(rows)}
    return cases


def raw_to_delta_meta(raw_mat: np.ndarray, meta: np.ndarray) -> np.ndarray:
    delta = raw_mat - raw_mat[0]
    delta = np.where(np.isfinite(delta), delta, 0.0)
    return np.concatenate([delta, meta], axis=1).astype(np.float32)


def build_flat(train_cases: dict[int, dict]) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for info in train_cases.values():
        X.append(raw_to_delta_meta(info["raw"], info["meta"]))
        y.append(info["vb"])
    return np.vstack(X).astype(np.float32), np.concatenate(y).astype(np.float32)


# ─── Model classes (identical to I5_S2) ──────────────────────────────────────
class FeatMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, MLP_HIDDEN[0]), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1]), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(MLP_HIDDEN[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class BNNMlp(nn.Module):
    def __init__(self, d_in: int, hidden: tuple[int, ...] = (128, 64), p: float = 0.2) -> None:
        super().__init__()
        layers, prev = [], int(d_in)
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(float(p))]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DeltaMetaRNN(nn.Module):
    def __init__(self, input_dim: int, cell_type: str) -> None:
        super().__init__()
        cfg = RNN_CFG
        rnn_cls = nn.GRU if cell_type == "FeatGRU" else nn.LSTM
        self.rnn = rnn_cls(input_dim, cfg["hidden_size"], cfg["num_layers"],
                           batch_first=True,
                           dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(cfg["hidden_size"], cfg["head_hidden"]), nn.ReLU(),
            nn.Linear(cfg["head_hidden"], 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


class FeatTCN(nn.Module):
    def __init__(self, input_dim: int,
                 channels: tuple[int, ...] = (64, 64, 64),
                 kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        blocks, cin = [], int(input_dim)
        for i, c in enumerate(channels):
            blocks.append(TCNBlock(cin, c, kernel_size, dilation=2 ** i, dropout=dropout))
            cin = c
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.tcn(x)).squeeze(1)


# ─── ML ───────────────────────────────────────────────────────────────────────
def make_sklearn_model(name: str, seed: int):
    if name == "Ridge":
        return RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
    if name == "RandomForest":
        return RandomForestRegressor(**RF_CFG, random_state=seed)
    if name == "XGBoost":
        return XGBRegressor(**XGB_CFG, random_state=seed)
    if name == "SVR":
        return SVR(kernel="rbf", C=10.0, gamma="scale")
    if name == "Lasso":
        return LassoCV(alphas=None, cv=5, max_iter=10000, random_state=seed)
    if name == "ElasticNet":
        return ElasticNetCV(l1_ratio=[.1,.5,.7,.9,.95,.99,1.0], cv=5, max_iter=10000, random_state=seed)
    if name == "PLSR":
        return PLSRegression(n_components=10, scale=False)
    if name == "GPR":
        k = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-2)
        return GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=2,
                                        random_state=seed)
    raise ValueError(name)


_NEEDS_SCALE = frozenset(["Ridge", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR"])


def fit_predict_ml(name: str, train_cases: dict[int, dict], test_case: dict, seed: int) -> np.ndarray:
    X_tr, y_tr = build_flat(train_cases)
    X_te = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    scaler = StandardScaler()
    if name in _NEEDS_SCALE:
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
    m = make_sklearn_model(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X_tr, y_tr)
        pred = np.clip(np.asarray(m.predict(X_te)).ravel(), 0.0, None)
    return pred


def fit_predict_mlp(train_cases: dict[int, dict], test_case: dict,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    X_tr, y_tr = build_flat(train_cases)
    scaler = StandardScaler().fit(X_tr)
    X_tr_t = torch.tensor(scaler.transform(X_tr), dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).to(device)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)

    model = FeatMLP(INPUT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        ((model(X_tr_t) - y_tr_t) ** 2).mean().backward()
        opt.step(); sch.step()

    model.eval()
    with torch.no_grad():
        return np.clip(model(X_te).cpu().numpy(), 0.0, None)


def fit_predict_bnn(train_cases: dict[int, dict], test_case: dict,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    X_tr, y_tr = build_flat(train_cases)
    scaler = StandardScaler().fit(X_tr)
    X_tr_t = torch.tensor(scaler.transform(X_tr), dtype=torch.float32).to(device)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)

    ymu, ysd = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)
    y_tr_t = torch.tensor((y_tr - ymu) / ysd, dtype=torch.float32).to(device)

    model = BNNMlp(INPUT_DIM, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        ((model(X_tr_t) - y_tr_t) ** 2).mean().backward()
        opt.step()

    model.train()  # MC dropout
    with torch.no_grad():
        preds = torch.stack([model(X_te) for _ in range(BNN_CFG["mc"])], 0).mean(0)
    return np.clip(preds.cpu().numpy() * ysd + ymu, 0.0, None)


def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn(train_cases: dict[int, dict], test_case: dict, cell_type: str,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNN(INPUT_DIM, cell_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    x, lengths = _pad_seq_batch(seqs, device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn(train_cases: dict[int, dict], test_case: dict,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCN(INPUT_DIM, **TCN_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


# ─── LOCV runner ──────────────────────────────────────────────────────────────
def run_locv_model(cases: dict[int, dict], model_name: str, arm_name: str, seed: int,
                    collector: list[dict], device: torch.device,
                    epochs_rnn: int, epochs_mlp: int, epochs_bnn: int,
                    case_scope: list[int]) -> float:
    rmses: list[float] = []
    collect_key = f"{model_name}::{arm_name}"

    for tc in case_scope:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in case_scope if c != tc and c in cases}
        test_case = cases[tc]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_name in ML_MODELS:
                pred = fit_predict_ml(model_name, train, test_case, seed)
            elif model_name == "FeatureMLP":
                pred = fit_predict_mlp(train, test_case, device, seed, epochs_mlp)
            elif model_name == "BNN":
                pred = fit_predict_bnn(train, test_case, device, seed, epochs_bnn)
            elif model_name in ("FeatGRU", "FeatLSTM"):
                pred = fit_predict_rnn(train, test_case, model_name, device, seed, epochs_rnn)
            elif model_name == "FeatTCN":
                pred = fit_predict_tcn(train, test_case, device, seed, epochs_rnn)
            else:
                raise ValueError(model_name)

        runs = test_case["runs"]
        collect(collector, collect_key, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="B1_S14: Label-augmentation ablation (내삽/외삽/없음)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds      = [0] if args.smoke else SEEDS
    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    e_rnn      = 3   if args.smoke else RNN_CFG["epochs"]
    e_mlp      = 3   if args.smoke else MLP_EPOCHS
    e_bnn      = 5   if args.smoke else BNN_CFG["epochs"]
    tag        = "smoke_augmentation_ablation" if args.smoke else "augmentation_ablation"

    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_B" / "B1" / "S14" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== B1_S14: Label-augmentation ablation (없음/내삽만/외삽만; 내삽+외삽=기존 B1_S12/I5_S2 재사용) ===")
    log(f"smoke={args.smoke} | seeds={seeds} | cases={case_scope} | arms={list(ARM_FLAGS)}")
    log(f"models ({len(ALL_MODELS)}): {ALL_MODELS}")

    signal_df_full  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df_full = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")

    cases_by_arm: dict[str, dict[int, dict]] = {}
    for arm_name, flags in ARM_FLAGS.items():
        process_df = process_df_full[process_df_full["case"].isin(case_scope)].copy()
        signal_df  = signal_df_full[signal_df_full["case"].isin(case_scope)].copy()
        proc_clean = preprocess(process_df, **flags)
        cases = build_raw_cases(signal_df, proc_clean)
        cases_by_arm[arm_name] = cases
        log(f"Arm {arm_name:<12} clean_runs={len(proc_clean)}  cases_built={len(cases)}  "
            f"run_counts={ {c: cases[c]['n_runs'] for c in cases} }")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}, INPUT_DIM={INPUT_DIM}")

    pred_rows: list[dict] = []
    model_arm_results: dict[str, dict[str, float]] = {}
    t0 = time_mod.time()

    for model_name in ALL_MODELS:
        model_arm_results[model_name] = {}
        log(f"\n{'='*60}\nModel: {model_name}")
        t_model = time_mod.time()
        for arm_name in ARM_FLAGS:
            seed_rmses: list[float] = []
            for seed in seeds:
                rmse = run_locv_model(cases_by_arm[arm_name], model_name, arm_name, seed,
                                       pred_rows, device, e_rnn, e_mlp, e_bnn, case_scope)
                seed_rmses.append(rmse)
                log(f"  {arm_name:<12} seed={seed}  RMSE={rmse:.6f}")
            mu = float(np.mean(seed_rmses)); std = float(np.std(seed_rmses))
            model_arm_results[model_name][arm_name] = mu
            log(f"  -> {arm_name:<10} mean RMSE={mu:.6f} +-{std:.6f}")
        log(f"  [{model_name} done in {time_mod.time()-t_model:.0f}s]")
        pred_df = save_predictions(pred_rows, out_dir / "metrics")
        metrics = locv_metrics_from_predictions(pred_df)
        metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures",
                            title="B1_S14: Label-augmentation ablation (없음/내삽만/외삽만)",
                            models=[f"{m}::{a}" for m in ALL_MODELS for a in ARM_FLAGS])

    log("\n=== ARM x MODEL summary (new arms only; Both=existing B1_S12/I5_S2) ===")
    log(f"{'Model':<14}" + "".join(f"  {a:<12}" for a in ARM_FLAGS))
    for model_name in ALL_MODELS:
        row = f"{model_name:<14}"
        for arm in ARM_FLAGS:
            row += f"  {model_arm_results[model_name][arm]:.6f}  "
        log(row)

    summary = {
        "experiment": "B1_S14_augmentation_ablation",
        "smoke": args.smoke,
        "arms_run": list(ARM_FLAGS),
        "arm_flags": ARM_FLAGS,
        "models": ALL_MODELS,
        "seeds": seeds,
        "case_scope": case_scope,
        "epochs_rnn": e_rnn, "epochs_mlp": e_mlp, "epochs_bnn": e_bnn,
        "input_dim": INPUT_DIM,
        "note": "Both(내삽+외삽) arm not re-run — reuses existing B1_S12/I5_S2 numbers "
                "(identical models/hyperparameters, same 13-model pool).",
        "metrics": metrics.to_dict(orient="records"),
        "elapsed_sec": round(time_mod.time() - t0, 1),
        "timestamp": ts,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_sec']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
