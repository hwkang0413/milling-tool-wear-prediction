"""I28 Cumulative Increment Consistency (CIC) Loss — common module.

User-proposed (2026-07-10 conversation), not from an external paper. Addresses the
late-run drift problem: small per-run increment errors that share the same sign
accumulate across a case's run sequence. Unlike MonoReg (I14, label-free ranking hinge
on the model's own predictions), this loss uses each training case's own real VB
labels directly — the same supervisory signal MSE already uses. The held-out test
case is never involved during training (no transductive exposure, no A9 concern).

L_total = L_MSE + lambda_delta * L_delta + lambda_drift * L_drift    (fixed lambdas, no DWA)

L_delta (per case, t=2..T):
    Huber(delta_pred_t - delta_true_t)                                averaged over t

L_drift (per case, t=K+1..T):
    e_t = pred_t - true_t                          (normalized space, same as MSE)
    e_bar_early = mean(e_1..e_K)                   (K-run anchor, damps single-run noise)
    w_t = 1 + alpha_w * r_t^p_w,  r_t = (t-1)/(T-1) (late-run weight, normalized progress)
    (sum_t w_t * Huber(e_t - e_bar_early, 0)) / sum_t w_t

e_t - e_bar_early telescopes to cumsum_{k=K+1..t}(delta_pred_k - delta_true_k) (see
configs/techniques/cic_drift_loss.yaml) — implemented in closed form, no explicit cumsum.

All three loss terms operate in the normalized target space ((VB-ymu)/ysd), matching
MSE/mono_loss convention — huber_delta/lambda values in configs/techniques/cic_drift_loss.yaml
are calibrated to that scale, not raw mm.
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
from _configs import load_technique_config  # noqa: E402

EPOCHS = 200
GRAD_CLIP = 1.0

_CFG = load_technique_config("cic_drift_loss")
_HP = _CFG["hyperparameters"]
HUBER_DELTA = float(_HP["huber_delta"])
K_ANCHOR = int(_HP["K_anchor"])
ALPHA_W = float(_HP["alpha_w"])
P_W = float(_HP["p_w"])


def huber(x: torch.Tensor, delta: float) -> torch.Tensor:
    abs_x = x.abs()
    quad = torch.clamp(abs_x, max=delta)
    lin = abs_x - quad
    return 0.5 * quad.pow(2) + delta * lin


def delta_loss_case(pred_seq: torch.Tensor, true_seq: torch.Tensor, huber_delta: float) -> torch.Tensor:
    if pred_seq.shape[0] < 2:
        return torch.zeros((), device=pred_seq.device)
    d_pred = pred_seq[1:] - pred_seq[:-1]
    d_true = true_seq[1:] - true_seq[:-1]
    return huber(d_pred - d_true, huber_delta).mean()


def drift_loss_case(
    pred_seq: torch.Tensor, true_seq: torch.Tensor, huber_delta: float,
    alpha_w: float, p_w: float, k_anchor: int,
) -> torch.Tensor:
    T = pred_seq.shape[0]
    if T <= k_anchor:
        return torch.zeros((), device=pred_seq.device)
    e = pred_seq - true_seq
    e_bar_early = e[:k_anchor].mean()
    drift = e[k_anchor:] - e_bar_early
    idx = torch.arange(k_anchor, T, device=pred_seq.device, dtype=torch.float32)
    r = idx / max(T - 1, 1)
    w = 1.0 + alpha_w * r.pow(p_w)
    per_t = huber(drift, huber_delta)
    return (w * per_t).sum() / w.sum().clamp_min(1e-8)


def cic_loss_batch(
    pred_src: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor,
    lambda_delta: float, lambda_drift: float,
    huber_delta: float = HUBER_DELTA, alpha_w: float = ALPHA_W, p_w: float = P_W, k_anchor: int = K_ANCHOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (l_delta, l_drift), each averaged over cases in the batch."""
    device = pred_src.device
    if lambda_delta == 0.0 and lambda_drift == 0.0:
        z = torch.zeros((), device=device)
        return z, z
    d_losses, r_losses = [], []
    for b in range(pred_src.shape[0]):
        L = int(lengths[b])
        if L < 2:
            continue
        p_seq, t_seq = pred_src[b, :L], y[b, :L]
        if lambda_delta > 0.0:
            d_losses.append(delta_loss_case(p_seq, t_seq, huber_delta))
        if lambda_drift > 0.0:
            r_losses.append(drift_loss_case(p_seq, t_seq, huber_delta, alpha_w, p_w, k_anchor))
    l_delta = torch.stack(d_losses).mean() if d_losses else torch.zeros((), device=device)
    l_drift = torch.stack(r_losses).mean() if r_losses else torch.zeros((), device=device)
    return l_delta, l_drift


def fit_predict_rnn_cic(
    train_cases: dict, test_case: dict, cell_type: str,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    hidden_size: int, num_layers: int, dropout: float, head_hidden: int,
    lr: float, weight_decay: float,
    lambda_delta: float, lambda_drift: float, epochs: int = EPOCHS,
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
    for _epoch in range(epochs):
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
        l_delta, l_drift = cic_loss_batch(pred_src, torch.nan_to_num(y), lengths, lambda_delta, lambda_drift)
        loss = mse + lambda_delta * l_delta + lambda_drift * l_drift

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn_cic(
    train_cases: dict, test_case: dict,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    n_layers: int, channels: int, kernel_size: int, dropout: float,
    lr: float, weight_decay: float,
    lambda_delta: float, lambda_drift: float, epochs: int = EPOCHS,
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
    for _epoch in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        lengths = torch.tensor([len(s) for s in seqs])
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()
        l_delta, l_drift = cic_loss_batch(pred_src, torch.nan_to_num(y), lengths, lambda_delta, lambda_drift)
        loss = mse + lambda_delta * l_delta + lambda_drift * l_drift

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
