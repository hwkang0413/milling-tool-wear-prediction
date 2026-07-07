"""I14 Run-order Monotonicity-Consistency Regularization — current A5 (3-stat_nomean,
15-dim) + EXTRAPOLATED_RUNS(C7R8) data pipeline, extended to all 3 Run-level Sequential
models (FeatLSTM, FeatGRU, FeatTCN — the original I14 only covered FeatLSTM/FeatGRU).

Reuses mono_loss/dwa_weights/MONO_MARGIN/MONO_TAU_D/DWA_TAU verbatim from
_i14_monoreg_runner.py (architecture-agnostic — they only touch the model's own VB
predictions, not internals) and DeltaMetaRNNParam/FeatTCNParam from _i8_hpo_runner.py
(architecture classes, dim-agnostic). Data utilities (raw_to_delta_meta, add_noise,
compute_sigma, obs_mask, build_raw_cases, preprocess) come from
run_I5_S2_noise_aug_all_b1_3stat (3-stat + C7R8), not the old run_I5_S1 (4-stat, no
C7R8) that the original I14 runner used.

honest only (no MONO_EXCLUDED_CASES) — the Case1 exception was already identified as
look-ahead bias (feedback_no_test_informed_locv_exceptions) and retired.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, INPUT_DIM, add_noise, compute_sigma, obs_mask,
    raw_to_delta_meta,
)
from _i8_hpo_runner import DeltaMetaRNNParam, FeatTCNParam, _pad_seq_batch  # noqa: E402
from _i14_monoreg_runner import mono_loss, dwa_weights, MONO_MARGIN, MONO_TAU_D, DWA_TAU  # noqa: E402

EPOCHS = 200
GRAD_CLIP = 1.0
EXCLUDED_CASES: set[int] = set()   # honest — no Case1 exception


def fit_predict_rnn_monoreg_3stat(
    train_cases: dict, test_case: dict, test_case_id: int, cell_type: str,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    hidden_size: int, num_layers: int, dropout: float, head_hidden: int,
    lr: float, weight_decay: float,
    margin: float = MONO_MARGIN, tau_d: float = MONO_TAU_D, epochs: int = EPOCHS,
    excluded_cases: set[int] = EXCLUDED_CASES,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    disable_mono = test_case_id in excluded_cases

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])

    hist_source: list[float] = []
    hist_mono: list[float] = []

    model.train()
    for epoch in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x, lengths)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()

        if disable_mono:
            loss = mse
            hist_source.append(float(mse.detach().cpu())); hist_mono.append(0.0)
        else:
            pred_tgt = model(xt, lt).squeeze(0)[: test_case["n_runs"]]
            l_mono = mono_loss(pred_tgt, margin, tau_d, device)
            hist_source.append(float(mse.detach().cpu())); hist_mono.append(float(l_mono.detach().cpu()))
            lam_s, lam_m = dwa_weights(hist_source, hist_mono, epoch)
            loss = lam_s * mse + lam_m * l_mono

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn_monoreg_3stat(
    train_cases: dict, test_case: dict, test_case_id: int,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    n_layers: int, channels: int, kernel_size: int, dropout: float,
    lr: float, weight_decay: float,
    margin: float = MONO_MARGIN, tau_d: float = MONO_TAU_D, epochs: int = EPOCHS,
    excluded_cases: set[int] = EXCLUDED_CASES,
) -> np.ndarray:
    """FeatTCN + MonoReg — new (I14 originally covered FeatLSTM/FeatGRU only)."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    disable_mono = test_case_id in excluded_cases

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCNParam(INPUT_DIM, n_layers, channels, kernel_size, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)

    hist_source: list[float] = []
    hist_mono: list[float] = []

    model.train()
    for epoch in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()

        if disable_mono:
            loss = mse
            hist_source.append(float(mse.detach().cpu())); hist_mono.append(0.0)
        else:
            pred_tgt = model(xt).squeeze(0)[: test_case["n_runs"]]
            l_mono = mono_loss(pred_tgt, margin, tau_d, device)
            hist_source.append(float(mse.detach().cpu())); hist_mono.append(float(l_mono.detach().cpu()))
            lam_s, lam_m = dwa_weights(hist_source, hist_mono, epoch)
            loss = lam_s * mse + lam_m * l_mono

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
