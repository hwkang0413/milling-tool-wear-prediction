"""I8 HPO 공통 모듈: 파라미터화된 모델 클래스 + Optuna 목적함수 + LOCV 러너.

S1(FeatLSTM) / S2(FeatGRU) / S3(FeatTCN) 스크립트에서 import해 사용.
데이터 유틸리티는 I5 스크립트에서 재사용.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock  # noqa: E402
from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE,
    NON_OBSERVED_RUNS,
    INPUT_DIM,
    add_noise,
    compute_sigma,
    obs_mask,
    raw_to_delta_meta,
)

EPOCHS = 200
GRAD_CLIP = 1.0
PROXY_SEED = 0

# ─── 파라미터화된 모델 클래스 ──────────────────────────────────────────────────


class DeltaMetaRNNParam(nn.Module):
    """GRU / LSTM — hidden_size · num_layers · dropout · head_hidden 자유 지정."""

    def __init__(
        self,
        input_dim: int,
        cell_type: str,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        head_hidden: int,
    ) -> None:
        super().__init__()
        rnn_cls = nn.LSTM if cell_type == "FeatLSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_dim, hidden_size, num_layers,
            batch_first=True,
            dropout=float(dropout) if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden), nn.ReLU(),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)  # [B, T_max]


class FeatTCNParam(nn.Module):
    """Dilated causal TCN — n_layers · channels · kernel_size · dropout 자유 지정."""

    def __init__(
        self,
        input_dim: int,
        n_layers: int,
        channels: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        blocks, cin = [], input_dim
        for i in range(n_layers):
            blocks.append(TCNBlock(cin, channels, kernel_size,
                                   dilation=2 ** i, dropout=dropout))
            cin = channels
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, C, T]
        return self.head(self.tcn(x)).squeeze(1)           # [B, T]


# ─── fit/predict 함수 ─────────────────────────────────────────────────────────


def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn_hpo(
    train_cases: dict,
    test_case: dict,
    cell_type: str,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    head_hidden: int,
    lr: float,
    weight_decay: float,
    epochs: int = EPOCHS,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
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
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn_hpo(
    train_cases: dict,
    test_case: dict,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    n_layers: int,
    channels: int,
    kernel_size: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int = EPOCHS,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCNParam(INPUT_DIM, n_layers, channels, kernel_size, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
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
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


# ─── Optuna 목적함수 ──────────────────────────────────────────────────────────

NOISE_ALPHAS_RNN = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30]
NOISE_ALPHAS_TCN = [0.0, 0.10, 0.20, 0.30]


def objective_rnn(trial, all_cases: dict, device: torch.device, cell_type: str) -> float:
    hidden_size  = trial.suggest_categorical("hidden_size", [64, 128, 256, 512])
    num_layers   = trial.suggest_int("num_layers", 1, 4)
    dropout      = trial.suggest_float("dropout", 0.0, 0.3)
    head_hidden  = trial.suggest_categorical("head_hidden", [16, 32, 64, 128])
    lr           = trial.suggest_float("lr", 5e-4, 5e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
    noise_alpha  = trial.suggest_categorical("noise_alpha", NOISE_ALPHAS_RNN)

    rmses: list[float] = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None
        pred = fit_predict_rnn_hpo(
            train, all_cases[tc], cell_type, sigma, device, PROXY_SEED,
            hidden_size=hidden_size, num_layers=num_layers, dropout=dropout,
            head_hidden=head_hidden, lr=lr, weight_decay=weight_decay,
        )
        omask = obs_mask(tc, all_cases[tc]["runs"])
        if omask.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(
            all_cases[tc]["vb"][omask], pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def objective_tcn(trial, all_cases: dict, device: torch.device) -> float:
    n_layers     = trial.suggest_int("n_layers", 2, 5)
    channels     = trial.suggest_categorical("channels", [32, 64, 128])
    kernel_size  = trial.suggest_categorical("kernel_size", [3, 5, 7])
    dropout      = trial.suggest_float("dropout", 0.0, 0.3)
    lr           = trial.suggest_float("lr", 5e-4, 5e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
    noise_alpha  = trial.suggest_categorical("noise_alpha", NOISE_ALPHAS_TCN)

    rmses: list[float] = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None
        pred = fit_predict_tcn_hpo(
            train, all_cases[tc], sigma, device, PROXY_SEED,
            n_layers=n_layers, channels=channels, kernel_size=kernel_size,
            dropout=dropout, lr=lr, weight_decay=weight_decay,
        )
        omask = obs_mask(tc, all_cases[tc]["runs"])
        if omask.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(
            all_cases[tc]["vb"][omask], pred[omask]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Optuna study 실행기 ──────────────────────────────────────────────────────

def run_hpo(
    model_type: str,
    all_cases: dict,
    device: torch.device,
    n_trials: int,
    study_db_path: Path,
    log_fn,
) -> dict:
    """Optuna study 실행 → best params dict 반환."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    storage = f"sqlite:///{study_db_path}"
    study_name = f"I8_{model_type}"

    if model_type in ("FeatLSTM", "FeatGRU"):
        cell = model_type

        def objective(trial):
            return objective_rnn(trial, all_cases, device, cell)
    else:
        def objective(trial):
            return objective_tcn(trial, all_cases, device)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        load_if_exists=True,
    )

    completed_so_far = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = n_trials - completed_so_far
    if remaining <= 0:
        log_fn(f"  [{model_type}] study already has {completed_so_far} completed trials — skipping.")
    else:
        log_fn(f"  [{model_type}] running {remaining} trials (already done: {completed_so_far})…")
        study.optimize(objective, n_trials=remaining, show_progress_bar=False)

    best = study.best_trial
    log_fn(f"  [{model_type}] best trial #{best.number}: RMSE={best.value:.6f}")
    log_fn(f"    params: {best.params}")
    return {"best_value": best.value, "best_params": best.params, "best_trial": best.number}
