#!/usr/bin/env python3
"""I5_S2: Feature Noise Augmentation — All Statistical B1 Models, current A5 + EXTRAPOLATED_RUNS.

I5_S1(2026-06-26) applied feature noise augmentation to all 13 statistical-feature B1
models under the *pre-A5-change* 4-stat/19-dim block, and *without* EXTRAPOLATED_RUNS
(Case7 Run8) — both since superseded by policy updates (A5->3-stat_nomean on 2026-07-06,
EXTRAPOLATED_RUNS adopted as official Baseline Protocol on 2026-07-02). This script is an
exact re-run of I5_S1 with **only those two protocol updates applied** — same 13 models,
same alpha sweep, same seeds, same hyperparameters, same noise-injection mechanics
(per-seed for ML, per-epoch for DL). Nothing else changes.

Diff vs I5_S1 (grep-able): N_STAT 4->3, extract_features drops mean (keeps
rms/std/absmax), EXTRAPOLATED_RUNS added and applied in preprocess() before interior
interpolation (matches run_B1_S12's preprocess exactly). INPUT_DIM 19->15.

대상 모델 (13종, 동일): ML(8): Ridge, RandomForest, XGBoost, SVR, Lasso, ElasticNet, PLSR,
GPR. DL-Tab(2): FeatureMLP, BNN. DL-Seq(3): FeatGRU, FeatLSTM, FeatTCN.
α ∈ {0.10, 0.15, 0.20, 0.25, 0.30} + Baseline = 6 arm (동일).

Reference anchors (I5_S1, pre-A5-change, no C7R8): FeatLSTM NoiseAug_a15=0.088379(best),
FeatGRU NoiseAug_a25=0.089xxx-scale(-13.5% vs baseline), FeatTCN NoiseAug_a30(-9.5%),
SVR uniquely hurt by noise. See experiments/ledger.yaml id=feature-noise-aug-all-b1 for
full I5_S1 table.

출력: experiments/executions/class_I/I5/S2/<ts>_noise_all_b1_3stat/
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

# ─── Constants ────────────────────────────────────────────────────────────────
CASE_SCOPE    = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SENSORS       = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
SENSOR_ABBR   = {"smcAC": "AC", "smcDC": "DC", "vib_table": "vT",
                 "vib_spindle": "vS", "AE_table": "aT", "AE_spindle": "aS"}
EXCLUDED_RUNS    = {(2, 1), (12, 1)}
EXTRAPOLATED_RUNS = {(7, 8): 0.477404}   # official Baseline Protocol, 2026-07-02
NON_OBSERVED_RUNS = {
    (1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
    (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4),
}
META_FEATURES = ["DOC", "feed", "material"]
SEEDS         = [0, 1, 2, 3, 4]
THRESH        = 1e6
N_SENSORS     = len(SENSORS)
MASK          = 45          # AC+vT+vS+aS
N_STAT        = 3           # rms / std / absmax (mean dropped, current official A5)
F_RAW         = bin(MASK).count("1") * N_STAT   # 12
INPUT_DIM     = F_RAW + len(META_FEATURES)        # 15

ALPHA_CONDITIONS = [0.10, 0.15, 0.20, 0.25, 0.30]

ML_MODELS     = ["Ridge", "RandomForest", "XGBoost", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR"]
DL_TAB_MODELS = ["FeatureMLP", "BNN"]
DL_SEQ_MODELS = ["FeatGRU", "FeatLSTM", "FeatTCN"]
ALL_MODELS    = ML_MODELS + DL_TAB_MODELS + DL_SEQ_MODELS   # 13

# HPs — I5_S1과 동일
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


def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    """Official baseline protocol (2026-07-02): +EXTRAPOLATED_RUNS before interior interpolate."""
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    for (c, r), vb in EXTRAPOLATED_RUNS.items():
        sel = (df["case"] == c) & (df["run"] == r)
        df.loc[sel & df["VB"].isna(), "VB"] = vb
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def obs_mask(case_id: int, runs: np.ndarray) -> np.ndarray:
    return np.array([(case_id, int(r)) not in NON_OBSERVED_RUNS for r in runs])


# ─── Raw feature cache (before delta) ────────────────────────────────────────
def build_raw_cases(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> dict[int, dict]:
    """케이스별 raw 통계 feature 행렬 [L, F_RAW] 저장 (delta 계산 전).

    cases[c] = {"raw": [L, F_RAW], "meta": [L, 3], "vb": [L], "runs": [L], "n_runs": int}
    """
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


# ─── Noise injection ──────────────────────────────────────────────────────────
def compute_sigma(train_cases: dict[int, dict], alpha: float) -> np.ndarray:
    all_raw = np.concatenate([info["raw"] for info in train_cases.values()], axis=0)
    return np.maximum(alpha * np.std(all_raw, axis=0, ddof=1), 1e-8).astype(np.float32)


def add_noise(raw_mat: np.ndarray, sigma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return raw_mat + rng.normal(0.0, 1.0, raw_mat.shape).astype(np.float32) * sigma


def raw_to_delta_meta(raw_mat: np.ndarray, meta: np.ndarray) -> np.ndarray:
    """raw → delta (기준=첫 run) + meta concat → [L, INPUT_DIM]."""
    delta = raw_mat - raw_mat[0]
    delta = np.where(np.isfinite(delta), delta, 0.0)
    return np.concatenate([delta, meta], axis=1).astype(np.float32)


def build_noisy_flat(
    train_cases: dict[int, dict],
    sigma: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """노이즈 추가 후 flat [N_runs, INPUT_DIM] 행렬 반환 (ML/DL-Tab 공통)."""
    X, y = [], []
    for info in train_cases.values():
        raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
        X.append(raw_to_delta_meta(raw, info["meta"]))
        y.append(info["vb"])
    return np.vstack(X).astype(np.float32), np.concatenate(y).astype(np.float32)


# ─── Model classes ────────────────────────────────────────────────────────────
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
    """Case-level seq2seq GRU/LSTM (I5_S1과 동일). forward → [B, T_max]."""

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
        return self.head(out).squeeze(-1)   # [B, T_max]


class FeatTCN(nn.Module):
    """Case-level dilated causal TCN (I5_S1과 동일). forward(x:[B,C,T]) → [B, T]."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: [B, C, T]
        return self.head(self.tcn(x)).squeeze(1)           # [B, T]


# ─── ML: one-shot noise per seed ─────────────────────────────────────────────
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


def fit_predict_ml(
    name: str, train_cases: dict[int, dict], test_case: dict,
    sigma: np.ndarray | None, seed: int, rng: np.random.Generator,
) -> np.ndarray:
    X_tr, y_tr = build_noisy_flat(train_cases, sigma, rng)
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


# ─── DL-Tab: per-epoch noise, run-independent ────────────────────────────────
def _fit_scaler_clean(train_cases: dict[int, dict]) -> StandardScaler:
    X = np.vstack([raw_to_delta_meta(info["raw"], info["meta"]) for info in train_cases.values()])
    return StandardScaler().fit(X)


def fit_predict_mlp(
    train_cases: dict[int, dict], test_case: dict,
    sigma: np.ndarray | None, device: torch.device, seed: int, epochs: int,
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)

    model = FeatMLP(INPUT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        X_raw, y_raw = build_noisy_flat(train_cases, sigma, rng)
        X_t = torch.tensor(scaler.transform(X_raw), dtype=torch.float32).to(device)
        y_t = torch.tensor(y_raw, dtype=torch.float32).to(device)
        opt.zero_grad()
        ((model(X_t) - y_t) ** 2).mean().backward()
        opt.step(); sch.step()

    model.eval()
    with torch.no_grad():
        return np.clip(model(X_te).cpu().numpy(), 0.0, None)


def fit_predict_bnn(
    train_cases: dict[int, dict], test_case: dict,
    sigma: np.ndarray | None, device: torch.device, seed: int, epochs: int,
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)

    # VB normalization (clean VB stats — noise가 VB에 영향 없음)
    all_vb = np.concatenate([info["vb"] for info in train_cases.values()])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = BNNMlp(INPUT_DIM, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])

    model.train()
    for _ in range(epochs):
        X_raw, y_raw = build_noisy_flat(train_cases, sigma, rng)
        X_t = torch.tensor(scaler.transform(X_raw), dtype=torch.float32).to(device)
        y_t = torch.tensor((y_raw - ymu) / ysd, dtype=torch.float32).to(device)
        opt.zero_grad()
        ((model(X_t) - y_t) ** 2).mean().backward()
        opt.step()

    model.train()  # MC dropout: keep dropout active
    with torch.no_grad():
        preds = torch.stack([model(X_te) for _ in range(BNN_CFG["mc"])], 0).mean(0)
    return np.clip(preds.cpu().numpy() * ysd + ymu, 0.0, None)


# ─── DL-Seq: per-epoch noise, case-level sequence ────────────────────────────
def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn(
    train_cases: dict[int, dict], test_case: dict, cell_type: str,
    sigma: np.ndarray | None, device: torch.device, seed: int, epochs: int,
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNN(INPUT_DIM, cell_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw  = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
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


def fit_predict_tcn(
    train_cases: dict[int, dict], test_case: dict,
    sigma: np.ndarray | None, device: torch.device, seed: int, epochs: int,
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCN(INPUT_DIM, **TCN_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw  = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        # TCN expects [B, C, T]
        tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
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
def run_locv_model(
    cases: dict[int, dict],
    model_name: str,
    arm_name: str,
    alpha: float | None,
    seed: int,
    collector: list[dict],
    device: torch.device,
    epochs_rnn: int,
    epochs_mlp: int,
    epochs_bnn: int,
    case_scope: list[int],
) -> float:
    rng = np.random.default_rng(seed)
    rmses: list[float] = []
    collect_key = f"{model_name}::{arm_name}"   # predictions.csv의 model 컬럼 식별자

    for tc in case_scope:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in case_scope if c != tc and c in cases}
        sigma = compute_sigma(train, alpha) if alpha is not None else None
        test_case = cases[tc]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_name in ML_MODELS:
                pred = fit_predict_ml(model_name, train, test_case, sigma, seed, rng)
            elif model_name == "FeatureMLP":
                pred = fit_predict_mlp(train, test_case, sigma, device, seed, epochs_mlp)
            elif model_name == "BNN":
                pred = fit_predict_bnn(train, test_case, sigma, device, seed, epochs_bnn)
            elif model_name in ("FeatGRU", "FeatLSTM"):
                pred = fit_predict_rnn(train, test_case, model_name, sigma, device, seed, epochs_rnn)
            elif model_name == "FeatTCN":
                pred = fit_predict_tcn(train, test_case, sigma, device, seed, epochs_rnn)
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
    ap = argparse.ArgumentParser(description="I5_S2: Feature Noise Aug — All B1 Models, 3-stat+C7R8")
    ap.add_argument("--smoke", action="store_true",
                    help="quick smoke: seeds=[0], epochs_rnn=3/mlp=3/bnn=5, cases=[1,2,3,4], α=[0.15]")
    args = ap.parse_args()

    seeds      = [0] if args.smoke else SEEDS
    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    alphas     = [0.15] if args.smoke else ALPHA_CONDITIONS
    e_rnn      = 3   if args.smoke else RNN_CFG["epochs"]
    e_mlp      = 3   if args.smoke else MLP_EPOCHS
    e_bnn      = 5   if args.smoke else BNN_CFG["epochs"]
    tag        = "smoke_noise_all_b1_3stat" if args.smoke else "noise_all_b1_3stat"

    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I5" / "S2" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I5_S2: Feature Noise Aug — All B1 Models, 3-stat_nomean + EXTRAPOLATED_RUNS ===")
    log(f"smoke={args.smoke} | seeds={seeds} | cases={case_scope}")
    log(f"epochs: RNN/TCN={e_rnn}, MLP={e_mlp}, BNN={e_bnn}")
    log(f"alpha conditions: {alphas}  (Baseline + {len(alphas)} levels = {len(alphas)+1} arms)")
    log(f"models ({len(ALL_MODELS)}): {ALL_MODELS}")

    log("Loading data...")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    signal_df  = signal_df[signal_df["case"].isin(case_scope)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    cases = build_raw_cases(signal_df, proc_clean)
    log(f"Cases built: {len(cases)} | run counts: { {c: cases[c]['n_runs'] for c in cases} }")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}, INPUT_DIM={INPUT_DIM}, F_RAW={F_RAW}")

    # arm 정의: Baseline + 각 α
    arms: dict[str, float | None] = {"Baseline": None}
    for a in alphas:
        arms[f"NoiseAug_a{int(a * 100):02d}"] = a

    pred_rows: list[dict] = []
    model_arm_results: dict[str, dict[str, float]] = {}
    t0 = time_mod.time()

    for model_name in ALL_MODELS:
        model_arm_results[model_name] = {}
        log(f"\n{'='*60}")
        log(f"Model: {model_name}")
        t_model = time_mod.time()
        for arm_name, alpha in arms.items():
            seed_rmses: list[float] = []
            for seed in seeds:
                rmse = run_locv_model(
                    cases, model_name, arm_name, alpha, seed, pred_rows,
                    device, e_rnn, e_mlp, e_bnn, case_scope,
                )
                seed_rmses.append(rmse)
                log(f"  {arm_name:<18} seed={seed}  RMSE={rmse:.6f}")
            mu = float(np.mean(seed_rmses)); std = float(np.std(seed_rmses))
            model_arm_results[model_name][arm_name] = mu
            log(f"  → {arm_name:<16} mean RMSE={mu:.6f} ±{std:.6f}")
        log(f"  [{model_name} done in {time_mod.time()-t_model:.0f}s]")

    # ─── Artifacts ────────────────────────────────────────────────────────────
    pred_df  = save_predictions(pred_rows, out_dir / "metrics")
    metrics  = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    plot_case_trajectories(
        pred_df, out_dir / "figures",
        title="I5_S2 Feature Noise Aug — All B1 Models (3-stat + C7R8)",
        models=[f"{m}" for m in ALL_MODELS],
    )

    log("\n=== LOCV metrics (observed-VB-only, case-mean→seed mean±std) ===")
    met = metrics.set_index("model")
    for m in ALL_MODELS:
        for arm in arms:
            key = f"{m}::{arm}" if f"{m}::{arm}" in met.index else m
            if key in met.index:
                r = met.loc[key]
                log(f"  {key:<32} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f} "
                    f"R2={r['r2_mean']:.4f} MAE={r['mae_mean']:.6f}")

    # arm별 단순 RMSE 요약
    log("\n=== ARM×MODEL summary ===")
    log(f"{'Model':<14}" + "".join(f"  {a:<17}" for a in arms))
    for model_name in ALL_MODELS:
        row_str = f"{model_name:<14}"
        for arm in arms:
            v = model_arm_results[model_name].get(arm, float("nan"))
            row_str += f"  {v:.6f}        "
        log(row_str)

    summary = {
        "experiment": "I5_S2_feature_noise_aug_all_b1_3stat",
        "smoke": args.smoke,
        "alpha_conditions": alphas,
        "arms": list(arms),
        "models": ALL_MODELS,
        "seeds": seeds,
        "case_scope": case_scope,
        "epochs_rnn": e_rnn, "epochs_mlp": e_mlp, "epochs_bnn": e_bnn,
        "input_dim": INPUT_DIM,
        "extrapolated_runs": {f"{c}_{r}": vb for (c, r), vb in EXTRAPOLATED_RUNS.items()},
        "noise_target": "raw_features_before_delta",
        "noise_strategy": {"ML": "one-shot per seed", "DL": "per-epoch"},
        "metrics": metrics.to_dict(orient="records"),
        "elapsed_sec": round(time_mod.time() - t0, 1),
        "timestamp": ts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_sec']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
