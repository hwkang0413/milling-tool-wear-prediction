"""E8 shared harness: hyperparameter-sensitivity GRID sweep across every ML/DL model
family in the project, to check whether the run-sequence (RS) family's edge over
run-independent (RI) models is an artifact of a favorable HPO search rather than a
property that holds across the hyperparameter space (2026-07-10, user request).

Design:
  - Per model: <=3 hyperparameter axes, <=5 values per axis — a capped GRID, not an
    open-ended search. The whole grid is enumerated and reported; no cherry-picking
    a single "best" point (that would defeat the purpose of this experiment).
  - Evaluation: seed=0 LOCV-15 per grid point (matches I8's search-phase proxy
    convention, [[project_experiment_progress]]) — grid coverage, not seed-variance
    estimation, is the goal here. Papers' fixed-split models use their own
    established protocol (see _fixed_split_protocol.py), also seed=0 for the grid.
  - Primary artifact: full RMSE distribution per model across its grid (median/min/
    max/std) — the point is to show RS>RI holds across the swept space, not just at
    a tuned optimum.
  - Resumable: checkpoint.txt (one "stage/model/combo_key" per line, H6_S4-style),
    --resume DIR skips already-completed combos and continues.

Reuses (no duplicated data-pipeline code):
  - run_I5_S2_noise_aug_all_b1_3stat: official 3-stat+C7R8 Delta+Meta pipeline
    (build_raw_cases / raw_to_delta_meta / preprocess / obs_mask / CASE_SCOPE /
    INPUT_DIM / NON_OBSERVED_RUNS / SENSORS / META_FEATURES).
  - run_B1_S12_all16_3stat_official_baseline: raw 4-sensor signal cache pipeline
    (build_signal_cache / channel_stats / assemble) for Repr*/WDCNN.
  - run_B1_S11_signal_models_final: run-independent raw-signal cache
    (compute_sig_len / build_signal_cache) for Signal{CNN,GRU,LSTM}; SignalMLP
    reuses the same cache (flatten instead of encode).
  - _i8_hpo_runner_3stat: parametrized FeatGRU/FeatLSTM/FeatTCN architecture
    classes (DeltaMetaRNNParam / FeatTCNParam) — no noise (alpha=0, "true None").
  - milling_experiment_framework TCNEncoder / WDCNNEncoder / ReprGRU / ReprTCN —
    already constructor-parametrized, reused as-is.
  - _otic2025_factored_lstm / _mo2023_sdnn_base_nets / _sun2025_katcn /
    _fixed_split_protocol — E7's external-paper reimplementations.
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ─── Reused pipelines (imported, not duplicated) ──────────────────────────────
_i5 = _load_module("_e8_i5", "run_I5_S2_noise_aug_all_b1_3stat.py")
_b1s12 = _load_module("_e8_b1s12", "run_B1_S12_all16_3stat_official_baseline.py")
_b1s11 = _load_module("_e8_b1s11", "run_B1_S11_signal_models_final.py")

CASE_SCOPE = _i5.CASE_SCOPE
SENSORS = _i5.SENSORS
NON_OBSERVED_RUNS = _i5.NON_OBSERVED_RUNS
INPUT_DIM = _i5.INPUT_DIM
META_FEATURES = _i5.META_FEATURES
build_raw_cases = _i5.build_raw_cases
raw_to_delta_meta = _i5.raw_to_delta_meta
preprocess = _i5.preprocess
obs_mask = _i5.obs_mask

from _i8_hpo_runner_3stat import fit_predict_rnn_hpo_3stat, fit_predict_tcn_hpo_3stat  # noqa: E402
from _artifacts import collect  # noqa: E402
from _fixed_split_protocol import FIXED_SPLIT_TEST_CASES, fixed_split_train_cases  # noqa: E402
from _otic2025_factored_lstm import DeltaMetaFactoredLSTM  # noqa: E402
from _mo2023_sdnn_base_nets import SeqRNNBase, CNN1DBase, pad_batch as _mo_pad_batch  # noqa: E402
from _sun2025_katcn import KATCN, build_knowledge_features  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNEncoder  # noqa: E402
from milling_experiment_framework.models.dl.wdcnn_encoder import WDCNNEncoder  # noqa: E402
from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU  # noqa: E402
from milling_experiment_framework.models.dl.repr_tcn_regressor import ReprTCN  # noqa: E402

PROXY_SEED = 0  # I8 search-phase convention: grid coverage, not seed-variance, is the goal.


# ─── Grid utilities ────────────────────────────────────────────────────────────
MAX_AXES = 3
MAX_VALUES = 5


def validate_axes(model_name: str, axes: dict) -> None:
    if len(axes) > MAX_AXES:
        raise ValueError(f"{model_name}: {len(axes)} axes > MAX_AXES={MAX_AXES}")
    for k, vals in axes.items():
        if len(vals) > MAX_VALUES:
            raise ValueError(f"{model_name}.{k}: {len(vals)} values > MAX_VALUES={MAX_VALUES}")


def grid_combos(axes: dict) -> list[dict]:
    """axes={'a':[1,2],'b':[3,4]} -> [{'a':1,'b':3},{'a':1,'b':4},{'a':2,'b':3},{'a':2,'b':4}]."""
    if not axes:
        return [{}]
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(axes[k] for k in keys))]


def combo_key(stage: str, model: str, combo: dict) -> str:
    parts = "|".join(f"{k}={v}" for k, v in combo.items())
    return f"{stage}/{model}/{parts}" if parts else f"{stage}/{model}/default"


# ─── Checkpoint helpers (H6_S4-style) ─────────────────────────────────────────
def load_completed(out_dir: Path) -> set[str]:
    cp = out_dir / "checkpoint.txt"
    if not cp.exists():
        return set()
    return set(cp.read_text(encoding="utf-8").splitlines())


def mark_done(out_dir: Path, key: str) -> None:
    with (out_dir / "checkpoint.txt").open("a", encoding="utf-8") as f:
        f.write(key + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 1+2: ML tabular (Deterministic + Stochastic)
# ═══════════════════════════════════════════════════════════════════════════════
_NEEDS_SCALE = frozenset(["Ridge", "Lasso", "ElasticNet", "PLSR", "SVR", "KNN", "GPR"])


def make_ml_model(name: str, p: dict, seed: int):
    if name == "Ridge":
        return Ridge(alpha=p["alpha"])
    if name == "Lasso":
        return Lasso(alpha=p["alpha"], max_iter=20000)
    if name == "ElasticNet":
        return ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=20000)
    if name == "PLSR":
        return PLSRegression(n_components=p["n_components"], scale=False)
    if name == "SVR":
        return SVR(kernel="rbf", C=p["C"], gamma=p["gamma"], epsilon=p["epsilon"])
    if name == "KNN":
        return KNeighborsRegressor(n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p_norm"])
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                     min_samples_leaf=p["min_samples_leaf"], random_state=seed, n_jobs=4)
    if name == "ExtraTrees":
        return ExtraTreesRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                   min_samples_leaf=p["min_samples_leaf"], random_state=seed, n_jobs=4)
    if name == "GradientBoosting":
        return GradientBoostingRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                         max_depth=p["max_depth"], random_state=seed)
    if name == "XGBoost":
        return XGBRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                            learning_rate=p["learning_rate"], random_state=seed, verbosity=0, n_jobs=4)
    if name == "GPR":
        # optimizer=None: evaluate the grid point's own hyperparameters as-is — sklearn's
        # default L-BFGS re-optimizes the kernel from these as an initial guess, which would
        # converge to similar local optima regardless of the grid value and defeat the sweep.
        kernel = (ConstantKernel(1.0, constant_value_bounds="fixed")
                 * Matern(length_scale=p["length_scale"], nu=p["nu"], length_scale_bounds="fixed")
                 + WhiteKernel(p["noise_level"], noise_level_bounds="fixed"))
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True, optimizer=None, random_state=seed)
    raise ValueError(name)


def run_locv15_tabular(name: str, params: dict, all_cases: dict, seed: int, collector=None) -> float:
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        X_tr = np.vstack([raw_to_delta_meta(all_cases[c]["raw"], all_cases[c]["meta"]) for c in train_ids])
        y_tr = np.concatenate([all_cases[c]["vb"] for c in train_ids])
        X_te = raw_to_delta_meta(all_cases[tc]["raw"], all_cases[tc]["meta"])
        y_te = all_cases[tc]["vb"]
        if name in _NEEDS_SCALE:
            sc = StandardScaler()
            X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
        else:
            X_tr_s, X_te_s = X_tr, X_te
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = make_ml_model(name, params, seed)
            model.fit(X_tr_s, y_tr)
            pred = np.clip(np.asarray(model.predict(X_te_s)).ravel(), 0.0, None)
        runs = all_cases[tc]["runs"]
        if collector is not None:
            collect(collector, name, seed, tc, runs, y_te, pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs)
        if omask.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[omask], pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 3: DL Feature-based (FeatureMLP, BNN, FeatGRU, FeatLSTM, FeatTCN)
# ═══════════════════════════════════════════════════════════════════════════════
class FeatMLPParam(nn.Module):
    def __init__(self, input_dim: int, hidden0: int, dropout: float) -> None:
        super().__init__()
        h1 = max(hidden0 // 2, 8)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden0), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden0, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class BNNMlpParam(nn.Module):
    def __init__(self, d_in: int, hidden0: int, dropout: float) -> None:
        super().__init__()
        h1 = max(hidden0 // 2, 8)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden0), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden0, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _flat_train_matrix(all_cases, train_ids):
    X = np.vstack([raw_to_delta_meta(all_cases[c]["raw"], all_cases[c]["meta"]) for c in train_ids])
    y = np.concatenate([all_cases[c]["vb"] for c in train_ids])
    return X.astype(np.float32), y.astype(np.float32)


def fit_predict_mlp_param(all_cases, train_ids, test_id, device, seed, hidden0, dropout, lr, epochs) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    X_tr, y_tr = _flat_train_matrix(all_cases, train_ids)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(raw_to_delta_meta(all_cases[test_id]["raw"], all_cases[test_id]["meta"])).astype(np.float32)
    model = FeatMLPParam(INPUT_DIM, hidden0, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x_t, y_t = torch.tensor(X_tr_s).to(device), torch.tensor(y_tr).to(device)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        ((model(x_t) - y_t) ** 2).mean().backward()
        opt.step(); sch.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X_te_s).to(device)).cpu().numpy()
    return np.clip(pred, 0.0, None)


def fit_predict_bnn_param(all_cases, train_ids, test_id, device, seed, hidden0, dropout, lr, epochs, mc=30) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    X_tr, y_tr = _flat_train_matrix(all_cases, train_ids)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(raw_to_delta_meta(all_cases[test_id]["raw"], all_cases[test_id]["meta"])).astype(np.float32)
    ymu, ysd = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)
    model = BNNMlpParam(INPUT_DIM, hidden0, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    x_t = torch.tensor(X_tr_s).to(device)
    y_t = torch.tensor((y_tr - ymu) / ysd).to(device)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        ((model(x_t) - y_t) ** 2).mean().backward()
        opt.step()
    model.train()  # MC-dropout: keep dropout active at eval
    x_e = torch.tensor(X_te_s).to(device)
    with torch.no_grad():
        samples = torch.stack([model(x_e) for _ in range(mc)], 0).mean(0)
    return np.clip(samples.cpu().numpy() * ysd + ymu, 0.0, None)


def run_locv15_feat_dl(model_name: str, params: dict, all_cases: dict, device, seed: int,
                       collector=None, epochs: int = 200) -> float:
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_name == "FeatureMLP":
                pred = fit_predict_mlp_param(all_cases, train_ids, tc, device, seed,
                                             params["hidden0"], params["dropout"], params["lr"], epochs)
            elif model_name == "BNN":
                pred = fit_predict_bnn_param(all_cases, train_ids, tc, device, seed,
                                             params["hidden0"], params["dropout"], params["lr"], epochs)
            elif model_name in ("FeatGRU", "FeatLSTM"):
                train = {c: all_cases[c] for c in train_ids}
                pred = fit_predict_rnn_hpo_3stat(
                    train, all_cases[tc], model_name, None, device, seed,
                    hidden_size=params["hidden_size"], num_layers=params["num_layers"],
                    dropout=params["dropout"], head_hidden=32, lr=1e-3, weight_decay=1e-4, epochs=epochs)
            elif model_name == "FeatTCN":
                train = {c: all_cases[c] for c in train_ids}
                pred = fit_predict_tcn_hpo_3stat(
                    train, all_cases[tc], None, device, seed,
                    n_layers=params["n_layers"], channels=params["channels"],
                    kernel_size=params["kernel_size"], dropout=0.1, lr=1e-3, weight_decay=1e-4, epochs=epochs)
            else:
                raise ValueError(model_name)
        runs = all_cases[tc]["runs"]
        y_te = all_cases[tc]["vb"]
        if collector is not None:
            collect(collector, model_name, seed, tc, runs, y_te, pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs)
        if omask.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[omask], pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 4: DL Signal-based
# ═══════════════════════════════════════════════════════════════════════════════
SENSORS_4 = _b1s11.SENSORS_4
N_CHANNELS_4 = len(SENSORS_4)


class SignalMLPParam(nn.Module):
    def __init__(self, n_ch: int, sig_len: int, hidden0: int, dropout: float) -> None:
        super().__init__()
        h1 = max(hidden0 // 4, 8)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_ch * sig_len, hidden0), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden0, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, 1),
        )

    def forward(self, x):  # x: [B, T, C]
        return self.net(x.transpose(1, 2)).squeeze(-1)


class SignalCNNParam(nn.Module):
    def __init__(self, n_ch: int, channels: tuple[int, int, int], kernel0: int = 7, head_hidden: int = 64) -> None:
        super().__init__()
        c0, c1, c2 = channels
        k0 = int(kernel0) | 1  # keep odd for symmetric padding
        self.encoder = nn.Sequential(
            nn.Conv1d(n_ch, c0, k0, padding=k0 // 2), nn.BatchNorm1d(c0), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(c0, c1, 5, padding=2), nn.BatchNorm1d(c1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, 3, padding=1), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c2, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, x):  # x: [B, C, T]
        return self.head(self.encoder(x)).squeeze(-1)


class SignalRNNParam(nn.Module):
    def __init__(self, n_ch: int, cell_type: str, hidden_size: int, num_layers: int, head_hidden: int = 32) -> None:
        super().__init__()
        rnn_cls = nn.LSTM if cell_type == "LSTM" else nn.GRU
        self.cell_type = cell_type
        self.rnn = rnn_cls(n_ch, hidden_size, num_layers, batch_first=True,
                           dropout=0.1 if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_size, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, x):  # x: [B, T, C]
        out, state = self.rnn(x)
        h = state[0] if self.cell_type == "LSTM" else state
        return self.head(h[-1]).squeeze(-1)


def run_locv15_signal_independent(model_name: str, params: dict, sig_cache: dict, proc_clean, downsample: int,
                                  epochs: int, lr: float, batch: int, device, seed: int, collector=None) -> float:
    n_ch = N_CHANNELS_4
    rmses = []
    for tc in CASE_SCOPE:
        tr_rows = proc_clean[proc_clean["case"] != tc]
        te_rows = proc_clean[proc_clean["case"] == tc].sort_values("run")

        def gather(rows):
            sigs, vbs, runs = [], [], []
            for row in rows.itertuples(index=False):
                k = (int(row.case), int(row.run))
                if k not in sig_cache:
                    continue
                sigs.append(sig_cache[k]); vbs.append(float(row.VB)); runs.append(int(row.run))
            if not sigs:
                return None
            return np.stack(sigs), np.array(vbs, np.float32), np.array(runs, int)

        tr, te = gather(tr_rows), gather(te_rows)
        if tr is None or te is None:
            continue
        X_tr, y_tr, _ = tr
        X_te, y_te, runs_te = te
        L = X_tr.shape[1]
        scaler = StandardScaler().fit(X_tr.reshape(-1, n_ch))
        X_tr = scaler.transform(X_tr.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)
        X_te = scaler.transform(X_te.reshape(-1, n_ch)).reshape(-1, L, n_ch).astype(np.float32)
        if downsample > 1:
            X_tr = X_tr[:, ::downsample, :]
            X_te = X_te[:, ::downsample, :]
        sig_len_ds = X_tr.shape[1]

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        if model_name == "SignalMLP":
            model = SignalMLPParam(n_ch, sig_len_ds, params["hidden0"], params["dropout"]).to(device)
            X_tr_t = torch.tensor(X_tr).to(device); X_te_t = torch.tensor(X_te).to(device)
        elif model_name == "SignalCNN":
            model = SignalCNNParam(n_ch, params["channels"], params["kernel0"]).to(device)
            X_tr_t = torch.tensor(X_tr.transpose(0, 2, 1)).to(device)
            X_te_t = torch.tensor(X_te.transpose(0, 2, 1)).to(device)
        else:  # SignalGRU / SignalLSTM
            cell = "LSTM" if model_name == "SignalLSTM" else "GRU"
            model = SignalRNNParam(n_ch, cell, params["hidden_size"], params["num_layers"]).to(device)
            X_tr_t = torch.tensor(X_tr).to(device); X_te_t = torch.tensor(X_te).to(device)

        y_mean, y_std = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)
        y_tr_t = torch.tensor((y_tr - y_mean) / y_std).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n_train = len(X_tr_t)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_train)
            for i in range(0, n_train, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = ((model(X_tr_t[idx]) - y_tr_t[idx]) ** 2).mean()
                loss.backward()
                opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            y_pred = model(X_te_t).cpu().numpy() * y_std + y_mean
        y_pred = np.clip(y_pred, 0.0, None)

        if collector is not None:
            collect(collector, model_name, seed, tc, runs_te, y_te, y_pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs_te)
        if omask.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[omask], y_pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Repr* / WDCNN (run-sequence over learned raw-signal representation) ──────
def fit_predict_repr_param(sig_cases, train_ids, test_id, encoder_name, head_type, device, seed,
                           encoder_cfg: dict, head_cfg: dict) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    mean, std = _b1s12.channel_stats(sig_cases, train_ids)
    x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, _ = _b1s12.assemble(sig_cases, train_ids, mean, std, device)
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
        encoder = TCNEncoder(input_channels=N_CHANNELS_4, **encoder_cfg)
    else:
        encoder = WDCNNEncoder(input_channels=N_CHANNELS_4, **encoder_cfg)
    if head_type == "tcn":
        model = ReprTCN(encoder, channels=head_cfg["channels"], kernel_size=head_cfg["kernel_size"],
                        dropout=head_cfg["dropout"], meta_dim=len(META_FEATURES)).to(device)
    else:
        model = ReprGRU(encoder, hidden_size=head_cfg["hidden_size"], num_layers=head_cfg["num_layers"],
                        dropout=head_cfg["dropout"], head_hidden=head_cfg["head_hidden"],
                        cell_type=head_type, meta_dim=len(META_FEATURES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = head_cfg.get("epochs", 200)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(x_tr, rlen_tr, slen_tr, meta_tr)
        loss = ((pred[mask_tr] - y_pad_t[mask_tr]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    model.eval()
    x_te, rlen_te, slen_te, meta_te, _, _ = _b1s12.assemble(sig_cases, [test_id], mean, std, device)
    with torch.no_grad():
        pred = model(x_te, rlen_te, slen_te, meta_te).squeeze(0).cpu().numpy()
    n = sig_cases[test_id]["n_runs"]
    return np.clip(pred[:n] * ysd + ymu, 0.0, None)


def run_locv15_repr(model_name: str, params: dict, sig_cases: dict, device, seed: int, collector=None) -> float:
    if model_name in ("ReprGRU", "ReprLSTM"):
        encoder_name, head_type = "tcn", "gru" if model_name == "ReprGRU" else "lstm"
        encoder_cfg = dict(channels=(16, 16, 32), kernel_size=7, dropout=0.1,
                          latent_dim=params["latent_dim"], pooling="avg_max")
        head_cfg = dict(hidden_size=params["hidden_size"], num_layers=3, dropout=0.1, head_hidden=32, epochs=200)
    elif model_name == "ReprTCN":
        encoder_name, head_type = "tcn", "tcn"
        encoder_cfg = dict(channels=(16, 16, 32), kernel_size=7, dropout=0.1,
                          latent_dim=params["latent_dim"], pooling="avg_max")
        head_cfg = dict(channels=(params["head_channels"],) * 3, kernel_size=3, dropout=0.1, epochs=200)
    else:  # WDCNN
        encoder_name, head_type = "wdcnn", "gru"
        encoder_cfg = dict(latent_dim=params["latent_dim"], first_kernel=64, first_stride=16,
                          channels=(16, 32, 64, 64, 64), kernel_size=3, pool=2, dropout=0.1, pooling="avg_max")
        head_cfg = dict(hidden_size=params["hidden_size"], num_layers=3, dropout=0.1, head_hidden=32, epochs=200)

    rmses = []
    for tc in CASE_SCOPE:
        if tc not in sig_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in sig_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = fit_predict_repr_param(sig_cases, train_ids, tc, encoder_name, head_type, device, seed,
                                          encoder_cfg, head_cfg)
        runs, vb = sig_cases[tc]["runs"], sig_cases[tc]["vb"]
        if collector is not None:
            collect(collector, model_name, seed, tc, runs, vb, pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs)
        if omask.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[omask], pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 5: Papers' implementations
# ═══════════════════════════════════════════════════════════════════════════════
def fit_predict_otic2025(all_cases, train_ids, test_id, device, seed, params, epochs=200) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    all_vb = np.concatenate([all_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)
    model = DeltaMetaFactoredLSTM(INPUT_DIM, params["hidden_size"], params["rank_r"], 32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    seqs = [raw_to_delta_meta(all_cases[c]["raw"], all_cases[c]["meta"]) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
    tgts = [torch.tensor((all_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
    model.eval()
    test_seq = raw_to_delta_meta(all_cases[test_id]["raw"], all_cases[test_id]["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([all_cases[test_id]["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def run_locv15_otic2025(params: dict, all_cases: dict, device, seed: int, collector=None) -> float:
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = fit_predict_otic2025(all_cases, train_ids, tc, device, seed, params)
        runs, y_te = all_cases[tc]["runs"], all_cases[tc]["vb"]
        if collector is not None:
            collect(collector, "Otic2025_FactoredLSTM", seed, tc, runs, y_te, pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs)
        if omask.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[omask], pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


class _ExtraTreesLSTMParam(nn.Module):
    def __init__(self, input_dim, hidden_size, head_hidden=64, dropout=0.4):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_size, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden_size, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


def _benchmark2026_fold(params: dict, all_cases: dict, train_ids: list, test_ids: list, device, seed: int,
                        epochs: int, collector=None) -> list[float]:
    train_cases = {c: all_cases[c] for c in train_ids if c in all_cases}
    test_cases = {c: all_cases[c] for c in test_ids if c in all_cases}
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    k = params["mi_top_k"]
    X_obs, y_obs, all_feats = [], [], {}
    for c, info in train_cases.items():
        feats = raw_to_delta_meta(info["raw"], info["meta"])
        all_feats[c] = feats
        omask = obs_mask(c, info["runs"])
        X_obs.append(feats[omask]); y_obs.append(info["vb"][omask])
    X_obs, y_obs = np.concatenate(X_obs), np.concatenate(y_obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi_selector = SelectKBest(mutual_info_regression, k=min(k, X_obs.shape[1])).fit(X_obs, y_obs)
    top_idx = np.sort(np.argsort(mi_selector.scores_)[::-1][:k])
    et = ExtraTreesRegressor(n_estimators=200, random_state=0, n_jobs=4).fit(X_obs, y_obs)

    imputed_vb = {}
    for c, info in train_cases.items():
        vb = info["vb"].copy()
        omask = obs_mask(c, info["runs"])
        if (~omask).any():
            vb[~omask] = et.predict(all_feats[c][~omask])
        imputed_vb[c] = vb

    train_ids2 = list(train_cases)
    all_vb = np.concatenate([imputed_vb[c] for c in train_ids2])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)
    model = _ExtraTreesLSTMParam(len(top_idx), params["hidden_size"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"])[:, top_idx] for c in train_ids2]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
    tgts = [torch.tensor((imputed_vb[c] - ymu) / ysd, dtype=torch.float32) for c in train_ids2]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
    model.eval()
    case_rmses = []
    for tc, info in test_cases.items():
        test_seq = raw_to_delta_meta(info["raw"], info["meta"])[:, top_idx]
        xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
        lt = torch.tensor([info["n_runs"]])
        with torch.no_grad():
            pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
        pred = np.clip(pred, 0.0, None)
        runs = info["runs"]
        if collector is not None:
            collect(collector, "benchmark2026_ExtraTreesLSTM", seed, tc, runs, info["vb"], pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs)
        if omask.sum():
            case_rmses.append(float(np.sqrt(mean_squared_error(info["vb"][omask], pred[omask]))))
    return case_rmses


def run_locv15_benchmark2026(params: dict, all_cases: dict, device, seed: int, epochs: int = 200,
                             collector=None) -> float:
    """LOCV-15 outer loop (E7 2026-07-10 unified protocol — small fixed-split test set
    (n=4) is too noisy for E8's own no-cherry-pick goal, so this is the official protocol)."""
    case_rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        case_rmses.extend(_benchmark2026_fold(params, all_cases, train_ids, [tc], device, seed, epochs, collector))
    return float(np.mean(case_rmses)) if case_rmses else float("nan")


def _mo2023_fold(params: dict, all_cases: dict, train_ids: list, test_ids: list, device, seed: int,
                 epochs: int, collector=None) -> list[float]:
    feats = {c: raw_to_delta_meta(all_cases[c]["raw"], all_cases[c]["meta"]) for c in CASE_SCOPE if c in all_cases}
    base_names = ["RNN", "GRU", "LSTM", "CNN"]
    n_folds = params["n_stacking_folds"]
    rng = np.random.default_rng(seed)
    shuffled = list(train_ids); rng.shuffle(shuffled)
    folds = [shuffled[i::n_folds] for i in range(n_folds)]

    def fit_predict_base(name, train_seqs, train_vb, test_seq):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if name == "CNN":
                return _mo2023_cnn(train_seqs, train_vb, test_seq, device, seed, epochs, params["rnn_hidden"])
            return _mo2023_rnn(name, train_seqs, train_vb, test_seq, device, seed, epochs, params["rnn_hidden"])

    oof_meta = {name: {} for name in base_names}
    for k in range(n_folds):
        held_out = folds[k]
        if not held_out:
            continue
        fold_train_ids = [c for c in train_ids if c not in held_out]
        fold_train_seqs = [feats[c] for c in fold_train_ids]
        fold_train_vb = [all_cases[c]["vb"] for c in fold_train_ids]
        for name in base_names:
            for tc in held_out:
                oof_meta[name][tc] = fit_predict_base(name, fold_train_seqs, fold_train_vb, feats[tc])

    X_meta, y_meta = [], []
    for c in train_ids:
        omask = obs_mask(c, all_cases[c]["runs"])
        row_feats = np.stack([oof_meta[name][c] for name in base_names], axis=1)
        X_meta.append(row_feats[omask]); y_meta.append(all_cases[c]["vb"][omask])
    X_meta, y_meta = np.concatenate(X_meta), np.concatenate(y_meta)
    meta_model = AdaBoostRegressor(estimator=Ridge(), n_estimators=26, random_state=seed).fit(X_meta, y_meta)

    full_train_seqs = [feats[c] for c in train_ids]
    full_train_vb = [all_cases[c]["vb"] for c in train_ids]
    case_rmses = []
    for tc in test_ids:
        base_preds = np.stack([fit_predict_base(name, full_train_seqs, full_train_vb, feats[tc])
                               for name in base_names], axis=1)
        pred = np.clip(meta_model.predict(base_preds), 0.0, None)
        runs, y_te = all_cases[tc]["runs"], all_cases[tc]["vb"]
        if collector is not None:
            collect(collector, "Mo2023_SDNN_stacked", seed, tc, runs, y_te, pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs)
        if omask.sum():
            case_rmses.append(float(np.sqrt(mean_squared_error(y_te[omask], pred[omask]))))
    return case_rmses


def run_locv15_mo2023(params: dict, all_cases: dict, device, seed: int, epochs: int = 100,
                      collector=None) -> float:
    """LOCV-15 outer loop (E7 2026-07-10 unified protocol, nested: inner n-fold stacking
    redone per outer fold — 15x cost of a single fixed split, matches E7_S4's own nested
    structure)."""
    case_rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        case_rmses.extend(_mo2023_fold(params, all_cases, train_ids, [tc], device, seed, epochs, collector))
    return float(np.mean(case_rmses)) if case_rmses else float("nan")


def _mo2023_rnn(cell_type, train_seqs, train_vb, test_seq, device, seed, epochs, hidden):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    all_vb = np.concatenate(train_vb)
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)
    model = SeqRNNBase(INPUT_DIM, cell_type, hidden_size=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, lengths = _mo_pad_batch(train_seqs, device)
    tgts = [torch.tensor((vb - ymu) / ysd, dtype=torch.float32) for vb in train_vb]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward(); opt.step()
    model.eval()
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_seq.shape[0]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def _mo2023_cnn(train_seqs, train_vb, test_seq, device, seed, epochs, hidden):
    from _mo2023_sdnn_base_nets import fit_predict_cnn_base
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_predict_cnn_base(train_seqs, train_vb, test_seq, device, seed, epochs, 1e-3, INPUT_DIM)


def fit_predict_sun2025(all_cases, train_ids, test_id, device, seed, params, epochs=200) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    all_doc_feed = [all_cases[c]["meta"][0, 0] * all_cases[c]["meta"][0, 1] for c in train_ids]
    doc_feed_range = (min(all_doc_feed), max(all_doc_feed))
    all_times = np.concatenate([all_cases[c]["time"] for c in train_ids])
    time_range = (float(all_times.min()), float(all_times.max()))
    all_vb = np.concatenate([all_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    def build_input(info):
        dm = raw_to_delta_meta(info["raw"], info["meta"])
        doc, feed = info["meta"][0, 0], info["meta"][0, 1]
        kn = build_knowledge_features(doc, feed, info["time"], doc_feed_range, time_range)
        return np.concatenate([dm, kn], axis=1)

    model = KATCN(INPUT_DIM + 2, params["tcn_channels"], 3, 3, params["kan_grid_size"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    seqs = [build_input(all_cases[c]) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
    tgts = [torch.tensor((all_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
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
    test_seq = build_input(all_cases[test_id])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def run_locv15_sun2025(params: dict, all_cases: dict, device, seed: int, collector=None) -> float:
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = fit_predict_sun2025(all_cases, train_ids, tc, device, seed, params)
        runs, y_te = all_cases[tc]["runs"], all_cases[tc]["vb"]
        if collector is not None:
            collect(collector, "Sun2025_KATCN", seed, tc, runs, y_te, pred, NON_OBSERVED_RUNS)
        omask = obs_mask(tc, runs)
        if omask.sum():
            rmses.append(float(np.sqrt(mean_squared_error(y_te[omask], pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def attach_time(all_cases: dict, process_df) -> None:
    """Attach causal machining time per run (needed by Sun2025's knowledge features)."""
    time_lookup = process_df.set_index(["case", "run"])["time"].to_dict()
    for c, info in all_cases.items():
        info["time"] = np.array([time_lookup.get((c, int(r)), 0.0) for r in info["runs"]], dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# GRID_SPECS — the sweep registry. Grid centers are the current official config
# values (configs/models/*.yaml, configs/techniques/*.yaml) so the "baseline" point
# is always inside the swept grid, not an artificially-favored outlier.
# ═══════════════════════════════════════════════════════════════════════════════
STAGE_ORDER = ["ml_det", "ml_stoch", "dl_feat", "dl_signal", "papers"]

GRID_SPECS = {
    "ml_det": {
        "Ridge":      {"protocol": "locv15", "axes": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}},
        "Lasso":      {"protocol": "locv15", "axes": {"alpha": [0.001, 0.005, 0.01, 0.05, 0.1]}},
        "ElasticNet": {"protocol": "locv15", "axes": {"alpha": [0.001, 0.01, 0.05, 0.1, 0.5],
                                                       "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}},
        "PLSR":       {"protocol": "locv15", "axes": {"n_components": [2, 4, 6, 8, 10]}},
        "SVR":        {"protocol": "locv15", "axes": {"C": [0.1, 1.0, 10.0, 50.0, 100.0],
                                                       "gamma": ["scale", 0.001, 0.01, 0.1, 1.0],
                                                       "epsilon": [0.001, 0.01, 0.05, 0.1, 0.2]}},
        "KNN":        {"protocol": "locv15", "axes": {"n_neighbors": [3, 5, 7, 10, 15],
                                                       "weights": ["uniform", "distance"],
                                                       "p_norm": [1, 2]}},
    },
    "ml_stoch": {
        "RandomForest":     {"protocol": "locv15", "axes": {"n_estimators": [50, 100, 200, 400, 800],
                                                             "max_depth": [4, 8, 12, 20, None],
                                                             "min_samples_leaf": [1, 2, 4, 8, 16]}},
        "ExtraTrees":       {"protocol": "locv15", "axes": {"n_estimators": [50, 100, 250, 500, 1000],
                                                             "max_depth": [4, 8, 16, None],
                                                             "min_samples_leaf": [1, 2, 4, 8]}},
        "GradientBoosting": {"protocol": "locv15", "axes": {"n_estimators": [50, 100, 300, 500, 800],
                                                             "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                                                             "max_depth": [2, 3, 4, 5, 6]}},
        "XGBoost":          {"protocol": "locv15", "axes": {"n_estimators": [100, 300, 600, 900, 1200],
                                                             "max_depth": [2, 3, 4, 6, 8],
                                                             "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2]}},
        "GPR":              {"protocol": "locv15", "axes": {"length_scale": [0.1, 0.5, 1.0, 2.0, 5.0],
                                                             "noise_level": [0.001, 0.01, 0.05, 0.1, 0.5],
                                                             "nu": [0.5, 1.5, 2.5]}},
    },
    "dl_feat": {
        "FeatureMLP": {"protocol": "locv15", "epochs": 200,
                       "axes": {"hidden0": [32, 64, 128], "dropout": [0.0, 0.2, 0.4],
                                "lr": [3e-4, 1e-3, 3e-3]}},
        "BNN":        {"protocol": "locv15", "epochs": 300,
                       "axes": {"hidden0": [32, 64, 128], "dropout": [0.0, 0.2, 0.4],
                                "lr": [3e-4, 1e-3, 3e-3]}},
        "FeatGRU":    {"protocol": "locv15", "epochs": 200,
                       "axes": {"hidden_size": [64, 128, 256], "num_layers": [1, 2, 3],
                                "dropout": [0.0, 0.15, 0.3]}},
        "FeatLSTM":   {"protocol": "locv15", "epochs": 200,
                       "axes": {"hidden_size": [64, 128, 256], "num_layers": [1, 2, 3],
                                "dropout": [0.0, 0.15, 0.3]}},
        "FeatTCN":    {"protocol": "locv15", "epochs": 200,
                       "axes": {"n_layers": [2, 3, 4], "channels": [32, 64, 128],
                                "kernel_size": [3, 5, 7]}},
    },
    "dl_signal": {
        "SignalMLP":  {"protocol": "locv15", "epochs": 150, "downsample": 30, "lr": 1e-3, "batch": 32,
                       "axes": {"hidden0": [128, 256, 512], "dropout": [0.1, 0.2, 0.3]}},
        "SignalCNN":  {"protocol": "locv15", "epochs": 150, "downsample": 1, "lr": 1e-3, "batch": 32,
                       "axes": {"channels": [(16, 32, 64), (32, 64, 128), (64, 128, 256)],
                                "kernel0": [5, 7, 9]}},
        "SignalGRU":  {"protocol": "locv15", "epochs": 150, "downsample": 2, "lr": 1e-3, "batch": 32,
                       "axes": {"hidden_size": [32, 64, 128], "num_layers": [1, 2, 3]}},
        "SignalLSTM": {"protocol": "locv15", "epochs": 150, "downsample": 2, "lr": 1e-3, "batch": 32,
                       "axes": {"hidden_size": [32, 64, 128], "num_layers": [1, 2, 3]}},
        "ReprGRU":    {"protocol": "locv15",
                       "axes": {"latent_dim": [9, 19, 32], "hidden_size": [128, 256, 512]}},
        "ReprLSTM":   {"protocol": "locv15",
                       "axes": {"latent_dim": [9, 19, 32], "hidden_size": [128, 256, 512]}},
        "ReprTCN":    {"protocol": "locv15",
                       "axes": {"latent_dim": [9, 19, 32], "head_channels": [32, 64, 128]}},
        "WDCNN":      {"protocol": "locv15",
                       "axes": {"latent_dim": [9, 19, 32], "hidden_size": [128, 256, 512]}},
    },
    "papers": {
        "Otic2025_FactoredLSTM":       {"protocol": "locv15",
                                        "axes": {"rank_r": [8, 32, 64], "hidden_size": [128, 256, 512]}},
        "benchmark2026_ExtraTreesLSTM": {"protocol": "locv15",
                                         "axes": {"mi_top_k": [5, 10, 15], "hidden_size": [64, 128, 256]}},
        "Mo2023_SDNN_stacked":          {"protocol": "locv15",
                                         "axes": {"rnn_hidden": [16, 32, 64], "n_stacking_folds": [3, 5, 7]}},
        "Sun2025_KATCN":                {"protocol": "locv15",
                                         "axes": {"kan_grid_size": [4, 8, 16], "tcn_channels": [32, 64, 128]}},
    },
}

for _name, _spec in GRID_SPECS.items():
    for _model, _s in _spec.items():
        validate_axes(_model, _s["axes"])


def eval_combo(stage: str, model_name: str, combo: dict, ctx: dict, device, seed: int = PROXY_SEED,
               collector=None) -> float:
    """Dispatch one grid point to the right family runner. ctx holds pre-built caches."""
    spec = GRID_SPECS[stage][model_name]
    if stage == "ml_det":
        return run_locv15_tabular(model_name, combo, ctx["all_cases"], seed, collector)
    if stage == "ml_stoch":
        return run_locv15_tabular(model_name, combo, ctx["all_cases"], seed, collector)
    if stage == "dl_feat":
        return run_locv15_feat_dl(model_name, combo, ctx["all_cases"], device, seed, collector,
                                  epochs=spec["epochs"])
    if stage == "dl_signal":
        if model_name in ("SignalMLP", "SignalCNN", "SignalGRU", "SignalLSTM"):
            return run_locv15_signal_independent(
                model_name, combo, ctx["sig_cache_indep"], ctx["proc_clean"], spec["downsample"],
                spec["epochs"], spec["lr"], spec["batch"], device, seed, collector)
        return run_locv15_repr(model_name, combo, ctx["sig_cases_seq"], device, seed, collector)
    if stage == "papers":
        if model_name == "Otic2025_FactoredLSTM":
            return run_locv15_otic2025(combo, ctx["all_cases"], device, seed, collector)
        if model_name == "benchmark2026_ExtraTreesLSTM":
            return run_locv15_benchmark2026(combo, ctx["all_cases"], device, seed, collector=collector)
        if model_name == "Mo2023_SDNN_stacked":
            return run_locv15_mo2023(combo, ctx["all_cases"], device, seed, collector=collector)
        if model_name == "Sun2025_KATCN":
            return run_locv15_sun2025(combo, ctx["all_cases"], device, seed, collector)
    raise ValueError(f"Unknown stage/model: {stage}/{model_name}")
