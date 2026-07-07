"""I15 IMMD + MonoReg (3-way DWA) — current A5 (3-stat_nomean, 15-dim) + EXTRAPOLATED_RUNS
(C7R8) data pipeline, extended to all 3 Run-level Sequential models (FeatLSTM, FeatGRU,
FeatTCN — original I15 only covered FeatLSTM/FeatGRU, though _i13_immd_runner.py already
had a FeatTCNIMMD class from I13 that was never wired into an I15-style combined script).

Reuses condition_weights/immd_loss/IMMD_GAMMA/DeltaMetaRNNIMMD/FeatTCNIMMD verbatim from
_i13_immd_runner.py, mono_loss/MONO_MARGIN/MONO_TAU_D/MONO_EXCLUDED_CASES from
_i14_monoreg_runner.py, and dwa_weights_k (generalized K-term DWA) from
_i15_immd_monoreg_runner.py — none of these are A5/A2-dependent. Data utilities
(raw_to_delta_meta, add_noise, compute_sigma, obs_mask) come from
run_I5_S2_noise_aug_all_b1_3stat (3-stat + C7R8), not the old run_I5_S1.

honest only (no case exclusion) — matches I15_S3/S4's retired-leakage-fix precedent.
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
from _i13_immd_runner import (  # noqa: E402
    DeltaMetaRNNIMMD, FeatTCNIMMD, condition_weights, immd_loss, IMMD_GAMMA,
)
from _i14_monoreg_runner import mono_loss, MONO_MARGIN, MONO_TAU_D  # noqa: E402
from _i15_immd_monoreg_runner import dwa_weights_k, DWA_TAU  # noqa: E402

EPOCHS = 200
GRAD_CLIP = 1.0
EXCLUDED_CASES: set[int] = set()   # honest


def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn_immd_mono_3stat(
    train_cases: dict, test_case: dict, test_case_id: int, cell_type: str,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    hidden_size: int, num_layers: int, dropout: float, head_hidden: int,
    lr: float, weight_decay: float,
    immd_gamma: float = IMMD_GAMMA, mono_margin: float = MONO_MARGIN,
    mono_tau_d: float = MONO_TAU_D, epochs: int = EPOCHS,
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
    w_by_case = condition_weights(train_cases, test_case["meta"][0], immd_gamma)

    model = DeltaMetaRNNIMMD(INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])

    hist: dict[str, list[float]] = {"source": [], "immd": []}
    if not disable_mono:
        hist["mono"] = []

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
        pred_src, h_src = model(x, lengths)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()

        pred_tgt, h_tgt = model(xt, lt)
        l_immd = immd_loss(h_src, lengths, train_ids, w_by_case, h_tgt, test_case["n_runs"], device)

        losses = {"source": mse, "immd": l_immd}
        if not disable_mono:
            l_mono = mono_loss(pred_tgt.squeeze(0)[: test_case["n_runs"]], mono_margin, mono_tau_d, device)
            losses["mono"] = l_mono

        for k, v in losses.items():
            hist[k].append(float(v.detach().cpu()))
        lam = dwa_weights_k(hist, epoch)
        loss = sum(lam[k] * losses[k] for k in losses)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    with torch.no_grad():
        pred, _ = model(xt, lt)
        pred = pred.squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn_immd_mono_3stat(
    train_cases: dict, test_case: dict, test_case_id: int,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    n_layers: int, channels: int, kernel_size: int, dropout: float,
    lr: float, weight_decay: float,
    immd_gamma: float = IMMD_GAMMA, mono_margin: float = MONO_MARGIN,
    mono_tau_d: float = MONO_TAU_D, epochs: int = EPOCHS,
    excluded_cases: set[int] = EXCLUDED_CASES,
) -> np.ndarray:
    """FeatTCN + IMMD + MonoReg — new (I15 originally covered FeatLSTM/FeatGRU only;
    FeatTCNIMMD itself already existed from I13 but was never combined with MonoReg)."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    disable_mono = test_case_id in excluded_cases

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)
    w_by_case = condition_weights(train_cases, test_case["meta"][0], immd_gamma)

    model = FeatTCNIMMD(INPUT_DIM, n_layers, channels, kernel_size, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)

    hist: dict[str, list[float]] = {"source": [], "immd": []}
    if not disable_mono:
        hist["mono"] = []

    model.train()
    for epoch in range(epochs):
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
        pred_src, h_src = model(x)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()

        pred_tgt, h_tgt = model(xt)
        l_immd = immd_loss(h_src, lengths, train_ids, w_by_case, h_tgt, test_case["n_runs"], device)

        losses = {"source": mse, "immd": l_immd}
        if not disable_mono:
            l_mono = mono_loss(pred_tgt.squeeze(0)[: test_case["n_runs"]], mono_margin, mono_tau_d, device)
            losses["mono"] = l_mono

        for k, v in losses.items():
            hist[k].append(float(v.detach().cpu()))
        lam = dwa_weights_k(hist, epoch)
        loss = sum(lam[k] * losses[k] for k in losses)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    with torch.no_grad():
        pred, _ = model(xt)
        pred = pred.squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
