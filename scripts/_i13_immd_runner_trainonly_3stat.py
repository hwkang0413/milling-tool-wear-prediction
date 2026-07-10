"""I13 IMMD — train-only variant (no held-out test-case forward pass in the loss).

The original IMMD (_i13_immd_runner[_3stat].py) forward-passes the held-out LOCV test
case's own input features through the model every training epoch and computes a
condition-weighted MMD loss between train-case hidden states and the test case's hidden
state (VB label never used) — transductive domain adaptation, required by the method's
design (Peng et al. 2026). User flagged (2026-07-08) that this is the same kind of
transductive exposure as MonoReg's test-case forward pass, and asked for the analogous
train-only variant.

Unlike MonoReg (whose loss only needs one case's own predicted sequence, so "train-only"
simply means computing it on each training case instead of the test case), IMMD is
inherently a two-domain alignment method — it needs *some* target domain to align
training-case ("source") hidden states against. The train-only design here: each epoch,
rotate one training case out as a **pseudo-target** (round-robin, `epoch % n_train`) and
align the remaining training cases ("pseudo-source") against it via the exact same
condition_weights/immd_loss machinery — the true held-out test case is never
forward-passed until final inference. MSE is still computed over the *full* training
batch every epoch (unaffected by the pseudo-target/pseudo-source split, which only
gates the IMMD term) — one forward pass serves both terms, sliced by case index.

Reuses condition_weights/immd_loss/lambda_c/IMMD_GAMMA/DeltaMetaRNNIMMD/FeatTCNIMMD
verbatim from _i13_immd_runner.py. Data utilities from run_I5_S2_noise_aug_all_b1_3stat
(3-stat + C7R8).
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
    DeltaMetaRNNIMMD, FeatTCNIMMD, condition_weights, immd_loss, IMMD_GAMMA, lambda_c,
)

EPOCHS = 200
GRAD_CLIP = 1.0


def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn_immd_trainonly_3stat(
    train_cases: dict, test_case: dict, cell_type: str,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    hidden_size: int, num_layers: int, dropout: float, head_hidden: int,
    lr: float, weight_decay: float,
    immd_gamma: float = IMMD_GAMMA, epochs: int = EPOCHS,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    n_train = len(train_ids)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNIMMD(INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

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
        pred_all, h_all = model(x, lengths)
        mse = ((pred_all[mask] - y[mask]) ** 2).mean()

        pt_idx = epoch % n_train
        pt_id = train_ids[pt_idx]
        src_positions = [i for i in range(n_train) if i != pt_idx]
        src_ids = [train_ids[i] for i in src_positions]
        idx_t = torch.tensor(src_positions)

        h_tgt = h_all[pt_idx:pt_idx + 1]
        len_tgt = int(lengths[pt_idx])
        h_src = h_all[idx_t]
        lengths_src = lengths[idx_t]

        w_by_case = condition_weights({c: train_cases[c] for c in src_ids}, train_cases[pt_id]["meta"][0], immd_gamma)
        l_immd = immd_loss(h_src, lengths_src, src_ids, w_by_case, h_tgt, len_tgt, device)

        lc = lambda_c(epoch, epochs)
        loss = (1.0 - lc) * mse + lc * l_immd
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred, _ = model(xt, lt)
        pred = pred.squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn_immd_trainonly_3stat(
    train_cases: dict, test_case: dict,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    n_layers: int, channels: int, kernel_size: int, dropout: float,
    lr: float, weight_decay: float,
    immd_gamma: float = IMMD_GAMMA, epochs: int = EPOCHS,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    n_train = len(train_ids)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCNIMMD(INPUT_DIM, n_layers, channels, kernel_size, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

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
        pred_all, h_all = model(x)
        mse = ((pred_all[mask] - y[mask]) ** 2).mean()

        pt_idx = epoch % n_train
        pt_id = train_ids[pt_idx]
        src_positions = [i for i in range(n_train) if i != pt_idx]
        src_ids = [train_ids[i] for i in src_positions]
        idx_t = torch.tensor(src_positions)

        h_tgt = h_all[pt_idx:pt_idx + 1]
        len_tgt = int(lengths[pt_idx])
        h_src = h_all[idx_t]
        lengths_src = lengths[idx_t]

        w_by_case = condition_weights({c: train_cases[c] for c in src_ids}, train_cases[pt_id]["meta"][0], immd_gamma)
        l_immd = immd_loss(h_src, lengths_src, src_ids, w_by_case, h_tgt, len_tgt, device)

        lc = lambda_c(epoch, epochs)
        loss = (1.0 - lc) * mse + lc * l_immd
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred, _ = model(xt)
        pred = pred.squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
