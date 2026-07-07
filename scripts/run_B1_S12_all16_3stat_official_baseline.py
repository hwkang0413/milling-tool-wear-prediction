#!/usr/bin/env python3
"""B1_S12: All 16 models, one consolidated table — 3-stat official A5 protocol.

2026-07-02 사용자 결정: B1_S6의 EXTRAPOLATED_RUNS 정책(Case7 Run8 선형외삽 VB 포함)을
공식 Baseline Protocol로 승격. 2026-07-06 사용자 결정: A5에서 mean을 제거하고
3-stat_nomean [rms,std,absmax] 기반 Delta+Meta 15-dim을 공식 feature_dim으로 채택.
이 스크립트는 해당 A5 갱신을 반영해 16개 모델(I16 pool과 동일 구성)을 하나의 통일된
LOCV-15 비교로 정리한다.

통제 변수(전 모델 동일): mask=45(AC+vT+vS+aS, A3), Segment=Full(A7), MSE(A8 loss),
LOCV-15 observed-VB-only(A1), meta={DOC,feed,material}(A6). **A2(데이터) 갱신**:
NON_OBSERVED_RUNS에 (7,8) 추가 + VB=0.477404(EXTRAPOLATED_RUNS, B1_S6에서 확정,
experiments/ledger.yaml meta.extrapolated_runs_policy 참조)로 채움.

16 모델 = hand-crafted Delta+Meta 15-dim(13) + raw-signal 학습 representation(3):
  Hand-crafted : Ridge, RandomForest, XGBoost, SVR, FeatureMLP,
                 FeatGRU, FeatLSTM, FeatTCN, BNN, GPR, ElasticNet, Lasso, PLSR
  Learned repr : ReprGRU, ReprLSTM, WDCNN  (raw 4-sensor 신호 → TCN/WDCNN encoder → GRU/LSTM)
  (+ CarryForward: naive 참고선, "16"에는 미포함 — I16 pool 정의와 동일)

**주의(A5 정책 예외 명시)**: ReprGRU/ReprLSTM/WDCNN은 A5(hand-crafted feature 차원)를
따르지 않고 raw 신호 표현을 학습한다 — 원래 B-class는 A1~A8 전 항목 고정이 원칙이지만,
이 3개 모델은 정의상(I3) 다른 A5를 쓴다. 여기서는 "16-모델 통합 비교"라는 사용자 명시
요청에 따라 B1 페이지에 병기하되, 이 A5 예외는 ledger·Notion에 명시한다. 이 3개 모델은
I3에서 검증된 forecast-pretraining 등 I-class 전용 기법 없이 **from-scratch**로만 학습
(B-class는 모델별 특수 기법을 쓰지 않는다는 원칙 유지).

평가: LOCV 15 cases, observed-VB-only RMSE (Case7 Run8 포함, RMSE 집계에서는 제외).
  - 확률적 모델(RandomForest/FeatureMLP/FeatGRU/FeatLSTM/FeatTCN/BNN/ReprGRU/ReprLSTM/WDCNN): 5-seed
  - 결정론적 모델(CarryForward/Ridge/SVR/XGBoost/Lasso/ElasticNet/PLSR/GPR): 1회 실행

Output: experiments/executions/class_B/B1/S12/{timestamp}_all16_3stat_official_baseline/
"""
from __future__ import annotations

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

from _artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from _configs import load_model_config, load_nasa_control_variables  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock, TCNEncoder  # noqa: E402
from milling_experiment_framework.models.dl.wdcnn_encoder import WDCNNEncoder  # noqa: E402
from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU  # noqa: E402

# ─── Constants (official baseline protocol, 2026-07-02) ──────────────────────
# 단일 출처: configs/common/nasa_control_variables.yaml (A1~A8) +
# configs/models/*.yaml (모델별 하이퍼파라미터). 논문 집필 시 이 파일들을 직접 인용할 것 —
# 값을 바꾸려면 여기가 아니라 configs/ YAML을 고칠 것.
_CV = load_nasa_control_variables()
CASE_SCOPE    = _CV["a1_evaluation_protocol"]["case_scope"]
SENSORS       = _CV["a3_sensor_set"]["all_sensors"]
SENSORS_4     = _CV["a3_sensor_set"]["sensors"]
SENSOR_ABBR   = {"smcAC": "AC", "smcDC": "DC", "vib_table": "vT",
                 "vib_spindle": "vS", "AE_table": "aT", "AE_spindle": "aS"}
EXCLUDED_RUNS = {tuple(x) for x in _CV["a2_data_and_label"]["excluded_runs"]}
EXTRAPOLATED_RUNS = {tuple(int(p) for p in k.split(",")): v
                      for k, v in _CV["a2_data_and_label"]["extrapolated_runs"].items()}
NON_OBSERVED_RUNS = {tuple(x) for x in _CV["a2_data_and_label"]["non_observed_runs"]}
META_FEATURES = _CV["a6_meta_features"]
SEEDS         = list(_CV["a8_metric_and_seed"]["seeds_stochastic"])
THRESH        = 1e6
N_SENSORS     = len(SENSORS)
N_CHANNELS_4  = len(SENSORS_4)
N_STAT        = int(_CV["a5_feature_dim"]["n_stat"])
MASK          = _CV["a3_sensor_set"]["mask"]   # AC+vT+vS+aS
INPUT_DIM     = bin(MASK).count("1") * N_STAT + len(META_FEATURES)   # 15 for 3-stat A5
if N_STAT != 3:
    raise ValueError(f"B1_S12 expects current A5 3-stat config, got n_stat={N_STAT}")

HAND_CRAFTED_MODELS = ["Ridge", "RandomForest", "XGBoost", "SVR", "FeatureMLP",
                        "FeatGRU", "FeatLSTM", "FeatTCN", "BNN", "GPR", "ElasticNet", "Lasso", "PLSR"]
REPR_MODELS = ["ReprGRU", "ReprLSTM", "WDCNN"]
MODELS = ["CarryForward"] + HAND_CRAFTED_MODELS + REPR_MODELS   # 17 rows, "16" excludes CarryForward
STOCHASTIC = {"RandomForest", "FeatureMLP", "FeatGRU", "FeatLSTM", "FeatTCN", "BNN",
              "ReprGRU", "ReprLSTM", "WDCNN"}

_featlstm_cfg = load_model_config("featlstm")   # RNN_CFG shared verbatim by FeatGRU/FeatLSTM
RNN_CFG = dict(hidden_size=_featlstm_cfg["architecture"]["hidden_size"],
               num_layers=_featlstm_cfg["architecture"]["num_layers"],
               dropout=_featlstm_cfg["architecture"]["dropout"],
               head_hidden=_featlstm_cfg["architecture"]["head_hidden"],
               lr=_featlstm_cfg["training"]["lr"],
               weight_decay=_featlstm_cfg["training"]["weight_decay"],
               epochs=_featlstm_cfg["training"]["epochs"],
               grad_clip=_featlstm_cfg["training"]["grad_clip"])
_feattcn_cfg = load_model_config("feattcn")
TCN_FEAT_CFG = dict(channels=tuple(_feattcn_cfg["architecture"]["channels"]),
                     kernel_size=_feattcn_cfg["architecture"]["kernel_size"],
                     dropout=_feattcn_cfg["architecture"]["dropout"])          # FeatTCN (run-axis)
_reprgru_cfg = load_model_config("reprgru")
TCN_REPR_CFG = dict(channels=tuple(_reprgru_cfg["encoder"]["channels"]),
                     kernel_size=_reprgru_cfg["encoder"]["kernel_size"],
                     dropout=_reprgru_cfg["encoder"]["dropout"],
                     latent_dim=_reprgru_cfg["encoder"]["latent_dim"],
                     pooling=_reprgru_cfg["encoder"]["pooling"])               # ReprGRU/LSTM encoder
_wdcnn_cfg = load_model_config("zhang2017_wdcnn")
WDCNN_CFG = dict(latent_dim=_wdcnn_cfg["encoder"]["latent_dim"],
                  first_kernel=_wdcnn_cfg["encoder"]["first_kernel"],
                  first_stride=_wdcnn_cfg["encoder"]["first_stride"],
                  channels=tuple(_wdcnn_cfg["encoder"]["channels"]),
                  kernel_size=_wdcnn_cfg["encoder"]["kernel_size"],
                  pool=_wdcnn_cfg["encoder"]["pool"],
                  dropout=_wdcnn_cfg["encoder"]["dropout"],
                  pooling=_wdcnn_cfg["encoder"]["pooling"])
_xgb_cfg = load_model_config("xgboost")["hyperparameters"]
XGB_CFG = dict(learning_rate=_xgb_cfg["learning_rate"], n_estimators=_xgb_cfg["n_estimators"],
               max_depth=_xgb_cfg["max_depth"], min_child_weight=_xgb_cfg["min_child_weight"],
               subsample=_xgb_cfg["subsample"], colsample_bytree=_xgb_cfg["colsample_bytree"],
               gamma=_xgb_cfg["gamma"], reg_alpha=_xgb_cfg["reg_alpha"],
               reg_lambda=_xgb_cfg["reg_lambda"], n_jobs=_xgb_cfg["n_jobs"])
_rf_cfg = load_model_config("random_forest")["hyperparameters"]
RF_CFG  = dict(n_estimators=_rf_cfg["n_estimators"], max_depth=_rf_cfg["max_depth"],
               n_jobs=_rf_cfg["n_jobs"])
_bnn_cfg = load_model_config("bnn")
BNN_CFG = dict(hidden=tuple(_bnn_cfg["architecture"]["hidden"]), p=_bnn_cfg["architecture"]["dropout"],
               epochs=_bnn_cfg["training"]["epochs"], lr=_bnn_cfg["training"]["lr"],
               wd=_bnn_cfg["training"]["weight_decay"], mc=_bnn_cfg["training"]["mc_samples"])
_mlp_cfg = load_model_config("featuremlp")
MLP_HIDDEN = list(_mlp_cfg["architecture"]["hidden"])
MLP_EPOCHS = _mlp_cfg["training"]["epochs"]
MLP_LR = _mlp_cfg["training"]["lr"]
STAT_NAMES = list(_CV["a5_feature_dim"]["stat_names"])
if STAT_NAMES != ["rms", "std", "absmax"]:
    raise ValueError(f"B1_S12 expects stat_names=[rms,std,absmax], got {STAT_NAMES!r}")
_ALL_STAT_FN = {
    "mean": lambda a: np.mean(a), "rms": lambda a: np.sqrt(np.mean(a ** 2)),
    "std": lambda a: np.std(a), "absmax": lambda a: np.abs(a).max(),
}


# ─── Shared utils ──────────────────────────────────────────────────────────────
def parse_signal(value: object) -> np.ndarray:
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([_ALL_STAT_FN[s](arr) for s in STAT_NAMES], dtype=np.float64)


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


def mask_sensor_indices(mask: int) -> list[int]:
    return [i * N_STAT + j for i in range(N_SENSORS) if (mask >> i) & 1 for j in range(N_STAT)]


def obs_mask(case_id: int, runs: np.ndarray) -> np.ndarray:
    return np.array([(case_id, int(r)) not in NON_OBSERVED_RUNS for r in runs])


# ─── Hand-crafted Delta+Meta pipeline (4-sensor, 15-dim) ─────────────────────
def build_raw_cache(signal_df, proc_clean):
    sensor_indices = mask_sensor_indices(MASK)
    cache, first_run = {}, {}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        base_len = min(len(a) for a in arrays.values())
        full = np.concatenate([extract_features(arrays[s][:base_len]) for s in SENSORS])
        cache[(cid, rid)] = full[sensor_indices]
    for cid in proc_clean["case"].unique():
        runs = sorted(r for (c, r) in cache if c == cid)
        if runs:
            first_run[int(cid)] = runs[0]
    return cache, first_run


def build_delta_meta(raw_cache, first_run, proc_clean):
    n_sensor_feats = bin(MASK).count("1") * N_STAT
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        key = (cid, rid)
        if key not in raw_cache:
            continue
        raw_vec = raw_cache[key]
        ref_key = (cid, first_run.get(cid, rid))
        ref_vec = raw_cache.get(ref_key, np.zeros(n_sensor_feats))
        delta = raw_vec - ref_vec
        if not np.all(np.isfinite(delta)):
            delta = np.where(np.isfinite(delta), delta, 0.0)
        meta = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES])
        feat = np.concatenate([delta, meta]).astype(np.float32)
        vb = float(row.VB) if not pd.isna(row.VB) else 0.0
        case_rows[cid].append({"feat": feat, "vb": vb, "run": rid})
    cases = {}
    for cid, rows in case_rows.items():
        if not rows:
            continue
        rs = sorted(rows, key=lambda r: r["run"])
        cases[cid] = {
            "seq": np.stack([r["feat"] for r in rs]),
            "vb": np.array([r["vb"] for r in rs], dtype=np.float32),
            "runs": np.array([r["run"] for r in rs], dtype=int),
            "n_runs": len(rs),
        }
    return cases


def cases_to_df(cases):
    rows = []
    for cid, info in cases.items():
        for i in range(info["n_runs"]):
            rec = {"case_id": cid, "run": int(info["runs"][i]), "VB": float(info["vb"][i])}
            for k, v in enumerate(info["seq"][i]):
                rec[f"f{k}"] = float(v)
            rows.append(rec)
    return pd.DataFrame(rows)


# ─── Raw 4-sensor signal pipeline (for ReprGRU/ReprLSTM/WDCNN) ───────────────
def build_signal_cache(signal_df, proc_clean):
    rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrs = [parse_signal(sr[s]) for s in SENSORS_4]
        if any(np.abs(a).max() > THRESH for a in arrs):
            continue
        base = min(len(a) for a in arrs)
        sig = np.stack([a[:base] for a in arrs]).astype(np.float32)
        meta = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
        rows[cid].append({"run": rid, "sig": sig, "vb": float(row.VB), "meta": meta})
    cases = {}
    for cid, rs in rows.items():
        if not rs:
            continue
        rs = sorted(rs, key=lambda d: d["run"])
        cases[cid] = {
            "signals": [d["sig"] for d in rs],
            "runs": np.array([d["run"] for d in rs], dtype=int),
            "vb": np.array([d["vb"] for d in rs], dtype=np.float32),
            "meta": np.stack([d["meta"] for d in rs]).astype(np.float32),
            "n_runs": len(rs),
        }
    return cases


def channel_stats(cases, case_ids):
    cat = np.concatenate([s for cid in case_ids for s in cases[cid]["signals"]], axis=1)
    mean = cat.mean(axis=1).astype(np.float32)
    std = cat.std(axis=1).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def assemble(cases, case_ids, mean, std, device):
    sigs, run_lengths, seq_lengths, metas, vbs, order = [], [], [], [], [], []
    for cid in case_ids:
        info = cases[cid]
        seq_lengths.append(info["n_runs"])
        for i in range(info["n_runs"]):
            s = (info["signals"][i] - mean[:, None]) / std[:, None]
            sigs.append(s.astype(np.float32))
            run_lengths.append(s.shape[1])
            metas.append(info["meta"][i])
            vbs.append(info["vb"][i])
            order.append((cid, int(info["runs"][i])))
    tmax = max(run_lengths)
    x = np.zeros((len(sigs), N_CHANNELS_4, tmax), dtype=np.float32)
    for i, s in enumerate(sigs):
        x[i, :, : s.shape[1]] = s
    return (torch.from_numpy(x).to(device), torch.tensor(run_lengths), torch.tensor(seq_lengths),
            torch.from_numpy(np.stack(metas)).to(device), np.array(vbs, dtype=np.float32), order)


def fit_predict_repr(cases, train_ids, test_id, encoder_name, cell, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    mean, std = channel_stats(cases, train_ids)
    x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, _ = assemble(cases, train_ids, mean, std, device)
    ymu, ysd = float(vb_tr.mean()), max(float(vb_tr.std()), 1e-8)
    smax = int(slen_tr.max())
    y_pad = np.full((len(train_ids), smax), np.nan, dtype=np.float32)
    pos = 0
    for b, n in enumerate(slen_tr.tolist()):
        y_pad[b, :n] = (vb_tr[pos:pos + n] - ymu) / ysd
        pos += n
    y_pad_t = torch.from_numpy(y_pad).to(device)
    mask_tr = ~torch.isnan(y_pad_t)

    if encoder_name == "tcn":
        encoder = TCNEncoder(input_channels=N_CHANNELS_4, **TCN_REPR_CFG)
    else:
        encoder = WDCNNEncoder(input_channels=N_CHANNELS_4, **WDCNN_CFG)
    model = ReprGRU(encoder, hidden_size=RNN_CFG["hidden_size"], num_layers=RNN_CFG["num_layers"],
                    dropout=RNN_CFG["dropout"], head_hidden=RNN_CFG["head_hidden"],
                    cell_type=cell, meta_dim=len(META_FEATURES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    model.train()
    for _ in range(RNN_CFG["epochs"]):
        opt.zero_grad()
        pred = model(x_tr, rlen_tr, slen_tr, meta_tr)
        loss = ((pred[mask_tr] - y_pad_t[mask_tr]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step()
        sched.step()
    model.eval()
    x_te, rlen_te, slen_te, meta_te, _, _ = assemble(cases, [test_id], mean, std, device)
    with torch.no_grad():
        pred = model(x_te, rlen_te, slen_te, meta_te).squeeze(0).cpu().numpy()
    n = cases[test_id]["n_runs"]
    return pred[:n] * ysd + ymu


def run_repr_locv_seed(sig_cases, encoder_name, cell, model_name, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in sig_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in sig_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_repr(sig_cases, train_ids, tc, encoder_name, cell, device, seed)
        runs, vb = sig_cases[tc]["runs"], sig_cases[tc]["vb"]
        collect(collector, model_name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── CarryForward ──────────────────────────────────────────────────────────────
def run_carry_forward(proc_clean, collector):
    rmses = []
    for tc in CASE_SCOPE:
        df = proc_clean[proc_clean["case"] == tc].sort_values("run")
        if df.empty:
            continue
        vb_true, runs = df["VB"].to_numpy(float), df["run"].to_numpy(int)
        vb_pred = np.concatenate([[0.0], vb_true[:-1]])
        collect(collector, "CarryForward", 0, tc, runs, vb_true, vb_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb_true[obs], vb_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Tabular sklearn models ────────────────────────────────────────────────────
def make_sklearn(name, seed):
    if name == "Ridge":
        return RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
    if name == "SVR":
        return SVR(kernel="rbf", C=10.0, gamma="scale")
    if name == "XGBoost":
        return XGBRegressor(**XGB_CFG, random_state=seed, verbosity=0)
    if name == "RandomForest":
        return RandomForestRegressor(**RF_CFG, random_state=seed)
    if name == "Lasso":
        return LassoCV(alphas=None, cv=5, max_iter=10000, random_state=seed)
    if name == "ElasticNet":
        return ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1.0], cv=5, max_iter=10000, random_state=seed)
    if name == "PLSR":
        return PLSRegression(n_components=10, scale=False)
    if name == "GPR":
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-2)
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
    raise ValueError(name)


def run_tabular_locv(feat_df, feature_cols, name, seed, collector):
    rmses = []
    use_scaler = name in ("Ridge", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR")
    for tc in CASE_SCOPE:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        X_tr_raw, X_te_raw = train_df[feature_cols].values, test_df[feature_cols].values
        if use_scaler:
            sc = StandardScaler()
            X_tr, X_te = sc.fit_transform(X_tr_raw), sc.transform(X_te_raw)
        else:
            X_tr, X_te = X_tr_raw, X_te_raw
        y_tr = train_df["VB"].values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = make_sklearn(name, seed)
            model.fit(X_tr, y_tr)
            y_pred = np.asarray(model.predict(X_te)).ravel()
        if use_scaler:
            y_pred = np.clip(y_pred, 0.0, None)
        collect(collector, name, seed, tc, test_df["run"].to_numpy(int),
                test_df["VB"].to_numpy(float), y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        y_true, y_pred_obs = test_df["VB"].to_numpy(float)[obs], y_pred[obs]
        if len(y_true):
            rmses.append(float(np.sqrt(mean_squared_error(y_true, y_pred_obs))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── FeatureMLP / BNN (run-independent DL) ────────────────────────────────────
class FeatMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, MLP_HIDDEN[0]), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1]), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(MLP_HIDDEN[1], 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class BNNMlp(nn.Module):
    def __init__(self, d_in, hidden=(128, 64), p=0.2):
        super().__init__()
        layers, prev = [], int(d_in)
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(float(p))]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def run_mlp_locv(feat_df, feature_cols, device, seed, collector):
    input_dim = len(feature_cols)
    rmses = []
    for tc in CASE_SCOPE:
        train_df = feat_df[feat_df["case_id"] != tc]
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        if train_df.empty or test_df.empty:
            continue
        sc = StandardScaler()
        X_tr = sc.fit_transform(train_df[feature_cols].values).astype(np.float32)
        X_te = sc.transform(test_df[feature_cols].values).astype(np.float32)
        y_tr, y_te = train_df["VB"].values.astype(np.float32), test_df["VB"].values
        torch.manual_seed(seed)
        model = FeatMLP(input_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MLP_EPOCHS)
        x_t, y_t = torch.tensor(X_tr).to(device), torch.tensor(y_tr).to(device)
        model.train()
        for _ in range(MLP_EPOCHS):
            opt.zero_grad()
            loss = ((model(x_t) - y_t) ** 2).mean()
            loss.backward()
            opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            y_pred = np.clip(model(torch.tensor(X_te).to(device)).cpu().numpy(), 0.0, None)
        collect(collector, "FeatureMLP", seed, tc, test_df["run"].to_numpy(int), y_te, y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def run_bnn_locv(feat_df, feature_cols, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        train_df = feat_df[feat_df["case_id"] != tc]
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        if train_df.empty or test_df.empty:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(train_df[feature_cols].values)
        Xte = sc.transform(test_df[feature_cols].values)
        ytr, yte = train_df["VB"].values, test_df["VB"].values
        torch.manual_seed(seed)
        np.random.seed(seed)
        ymu, ysd = float(ytr.mean()), max(float(ytr.std()), 1e-8)
        xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
        yt = torch.tensor((ytr - ymu) / ysd, dtype=torch.float32, device=device)
        model = BNNMlp(Xtr.shape[1], BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])
        model.train()
        for _ in range(BNN_CFG["epochs"]):
            opt.zero_grad()
            loss = ((model(xt) - yt) ** 2).mean()
            loss.backward()
            opt.step()
        model.train()  # MC-dropout: keep dropout active at eval
        xe = torch.tensor(Xte, dtype=torch.float32, device=device)
        with torch.no_grad():
            samples = torch.stack([model(xe) for _ in range(BNN_CFG["mc"])], 0).mean(0)
        y_pred = np.clip(samples.cpu().numpy() * ysd + ymu, 0.0, None)
        collect(collector, "BNN", seed, tc, test_df["run"].to_numpy(int), yte, y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(yte[obs], y_pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── FeatGRU / FeatLSTM (run-sequence RNN over Delta+Meta) ────────────────────
class DeltaMetaRNN(nn.Module):
    def __init__(self, input_dim, cell_type):
        super().__init__()
        cfg = RNN_CFG
        rnn_cls = nn.GRU if cell_type == "FeatGRU" else nn.LSTM
        self.rnn = rnn_cls(input_dim, cfg["hidden_size"], cfg["num_layers"], batch_first=True,
                           dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(cfg["hidden_size"], cfg["head_hidden"]), nn.ReLU(),
                                   nn.Linear(cfg["head_hidden"], 1))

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


def run_rnn_locv_seed(all_cases, input_dim, cell_type, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_rnn(train, {tc: all_cases[tc]}, input_dim, cell_type, device, seed)
        runs = all_cases[tc]["runs"]
        collect(collector, cell_type, seed, tc, runs, all_cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        y_pred, y_true = preds[tc][obs], all_cases[tc]["vb"][obs]
        if len(y_true):
            rmses.append(float(np.sqrt(mean_squared_error(y_true, y_pred))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── FeatTCN (run-axis TCN over Delta+Meta) ───────────────────────────────────
class FeatTCN(nn.Module):
    def __init__(self, input_dim, channels=(64, 64, 64), kernel_size=3, dropout=0.1):
        super().__init__()
        blocks, cin = [], int(input_dim)
        for i, c in enumerate(channels):
            blocks.append(TCNBlock(cin, c, kernel_size, dilation=2 ** i, dropout=dropout))
            cin = c
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(self, x):
        return self.head(self.tcn(x)).squeeze(1)


def fit_predict_feattcn(all_cases, train_ids, test_id, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = FeatTCN(INPUT_DIM, **TCN_FEAT_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    train = [all_cases[c] for c in train_ids]
    vbs = [info["vb"] for info in train]
    ymu, ysd = float(np.concatenate(vbs).mean()), max(float(np.concatenate(vbs).std()), 1e-8)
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
        opt.step()
        sched.step()
    model.eval()
    info = all_cases[test_id]
    xt = torch.tensor(info["seq"], dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        return model(xt).squeeze(0).cpu().numpy() * ysd + ymu


def run_feattcn_locv_seed(all_cases, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_feattcn(all_cases, train_ids, tc, device, seed)
        runs, vb = all_cases[tc]["runs"], all_cases[tc]["vb"]
        collect(collector, "FeatTCN", seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Plot ─────────────────────────────────────────────────────────────────────
def plot_results(results, out_dir):
    order = sorted([m for m in MODELS if m != "CarryForward"], key=lambda m: results[m]["mean"])
    names = order + ["CarryForward"]
    means = [results[m]["mean"] for m in names]
    stds = [results[m]["std"] for m in names]
    fig, ax = plt.subplots(figsize=(15, 6))
    x = np.arange(len(names))
    colors = ["#9467bd" if m in STOCHASTIC else "#1f77b4" for m in order] + ["#cccccc"]
    bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.9)
    bars[0].set_edgecolor("black")
    bars[0].set_linewidth(2)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003, f"{mean:.4f}",
                ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("B1_S12: All 16 models — 3-stat official A5 (Case7 Run8 extrapolated)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(str(out_dir / "all16_3stat_official_baseline.png"), dpi=150, bbox_inches="tight")
    fig.savefig(str(out_dir / "all16_3stat_official_baseline.svg"), bbox_inches="tight")
    plt.close(fig)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        SEEDS[:] = [0]
        RNN_CFG["epochs"] = 3
        BNN_CFG["epochs"] = 3
        BNN_CFG["mc"] = 3

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments" / "executions" / "class_B" / "B1" / "S12" / f"{ts}_all16_3stat_official_baseline{_suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines = []
    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B1_S12: All 16 models, 3-stat official A5 baseline (EXTRAPOLATED_RUNS) ===")
    log(f"Models={MODELS}")
    log(f"A5 stats={STAT_NAMES}, INPUT_DIM={INPUT_DIM}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)
    all_cases = build_delta_meta(raw_cache, first_run, proc_clean)
    feat_df = cases_to_df(all_cases)
    feature_cols = [f"f{k}" for k in range(INPUT_DIM)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    log("Building raw 4-sensor signal cache for ReprGRU/ReprLSTM/WDCNN...")
    sig_cases = build_signal_cache(signal_df, proc_clean)

    results = {}
    pred_rows = []
    t_total = time_mod.time()

    for model_type in MODELS:
        t0 = time_mod.time()
        seeds_to_run = SEEDS if model_type in STOCHASTIC else [0]
        seed_rmses = []
        for seed in seeds_to_run:
            if model_type == "CarryForward":
                rmse = run_carry_forward(proc_clean, pred_rows)
            elif model_type in ("Ridge", "XGBoost", "SVR", "RandomForest", "Lasso", "ElasticNet", "PLSR", "GPR"):
                rmse = run_tabular_locv(feat_df, feature_cols, model_type, seed, pred_rows)
            elif model_type == "FeatureMLP":
                rmse = run_mlp_locv(feat_df, feature_cols, device, seed, pred_rows)
            elif model_type == "BNN":
                rmse = run_bnn_locv(feat_df, feature_cols, device, seed, pred_rows)
            elif model_type in ("FeatGRU", "FeatLSTM"):
                rmse = run_rnn_locv_seed(all_cases, INPUT_DIM, model_type, device, seed, pred_rows)
            elif model_type == "FeatTCN":
                rmse = run_feattcn_locv_seed(all_cases, device, seed, pred_rows)
            elif model_type == "ReprGRU":
                rmse = run_repr_locv_seed(sig_cases, "tcn", "gru", "ReprGRU", device, seed, pred_rows)
            elif model_type == "ReprLSTM":
                rmse = run_repr_locv_seed(sig_cases, "tcn", "lstm", "ReprLSTM", device, seed, pred_rows)
            else:  # WDCNN
                rmse = run_repr_locv_seed(sig_cases, "wdcnn", "gru", "WDCNN", device, seed, pred_rows)
            seed_rmses.append(rmse)
        mean_, std_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        log(f"  {model_type:<14} mean={mean_:.6f}  std={std_:.6f}  n_seed={len(seed_rmses)}  [{time_mod.time()-t0:.0f}s]")
        results[model_type] = {"mean": mean_, "std": std_, "seed_rmses": seed_rmses, "n_seed": len(seeds_to_run)}

        # Incremental checkpoint (2026-07-02): re-write aggregate.csv + predictions.csv after
        # every model so a crash near the end (cf. B1_S6) doesn't lose already-finished work.
        pd.DataFrame([{"model": m, "mean": r["mean"], "std": r["std"], "n_seed": r["n_seed"]}
                      for m, r in results.items()]).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
        save_predictions(pred_rows, out_dir / "metrics")

    agg_rows = [{"model": m, "mean": r["mean"], "std": r["std"], "n_seed": r["n_seed"]} for m, r in results.items()]
    pd.DataFrame(agg_rows).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)

    seed_rows = [{"model": m, "seed_idx": i, "rmse": v}
                 for m, r in results.items() for i, v in enumerate(r["seed_rmses"])]
    pd.DataFrame(seed_rows).to_csv(out_dir / "metrics" / "seed_detail.csv", index=False)

    plot_results(results, out_dir / "figures")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="B1_S12: All 16 models, Case-wise VB Trajectory (3-stat official A5)")
    log(f"Saved predictions.csv ({len(pred_df)} rows) + vb_trajectories + locv_metrics.csv")

    log("\n=== SUMMARY (sorted by RMSE) ===")
    order = sorted([m for m in MODELS if m != "CarryForward"], key=lambda m: results[m]["mean"])
    for m in order + ["CarryForward"]:
        r = results[m]
        log(f"  {m:<14} RMSE={r['mean']:.6f} ± {r['std']:.6f}  n_seed={r['n_seed']}")
    best = order[0]
    log(f"\nBest of 16: {best}  mean={results[best]['mean']:.6f}")

    summary = {
        "experiment": "B1_S12_all16_3stat_official_baseline",
        "mask": MASK, "segment": "Full", "extrapolated_runs": {"7_8": 0.477404},
        "a5_feature_dim": _CV["a5_feature_dim"],
        "models": MODELS, "seeds": SEEDS, "results": results,
        "best_of_16": best, "execution_dir": str(out_dir),
        "total_elapsed_s": time_mod.time() - t_total,
        "note": "Official baseline protocol (2026-07-02): EXTRAPOLATED_RUNS adopted. "
                "A5 official feature_dim updated on 2026-07-06: Delta+Meta 15-dim "
                "with 3stat_nomean [rms,std,absmax]. "
                "ReprGRU/ReprLSTM/WDCNN deviate from A5 (raw signal, not Delta+Meta) — "
                "documented exception, from-scratch only (no I-class pretraining tricks).",
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
