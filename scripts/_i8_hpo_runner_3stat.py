"""I8 HPO-best plain confirmation — current A5 (3-stat_nomean, 15-dim) + EXTRAPOLATED_RUNS
(C7R8) data pipeline. No auxiliary loss (no MonoReg/IMMD) — pure MSE training with each
model's I8 HPO-tuned architecture + HPO-chosen noise_alpha.

This is the clean control arm that was missing from the I13/I14/I15 "None" comparisons:
those scripts' NONE_ARM values (0.093037/0.096631/0.102023) came from B1_S12 (FeatLSTM/
FeatGRU: B1's own fixed architecture, hidden_size=256/num_layers=3, no noise at all) and
I8_S4's original pre-A5-change confirmation (FeatTCN: 4-stat/19-dim, no C7R8) — neither
matches the architecture (I8-tuned, e.g. FeatLSTM hidden_size=64/num_layers=4) or noise
treatment (alpha=0.20/0.25/0.20) actually used by the MonoReg/IMMD/Both arms. So "None →
MonoReg" deltas reported from those scripts conflate an architecture change + adding noise
augmentation + adding the regularization technique, not just the regularization's own
marginal effect.

fit_predict_rnn_hpo_3stat/fit_predict_tcn_hpo_3stat mirror _i8_hpo_runner.py's
fit_predict_rnn_hpo/fit_predict_tcn_hpo exactly (DeltaMetaRNNParam/FeatTCNParam
architecture classes reused verbatim, already dimension-agnostic) — only the data
utilities are swapped to the 3-stat + C7R8 pipeline (run_I5_S2_noise_aug_all_b1_3stat),
same swap pattern as _i14_monoreg_runner_3stat.py / _i13_immd_runner_3stat.py.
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

EPOCHS = 200
GRAD_CLIP = 1.0


def fit_predict_rnn_hpo_3stat(
    train_cases: dict, test_case: dict, cell_type: str,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    hidden_size: int, num_layers: int, dropout: float, head_hidden: int,
    lr: float, weight_decay: float, epochs: int = EPOCHS,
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
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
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


def fit_predict_tcn_hpo_3stat(
    train_cases: dict, test_case: dict,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    n_layers: int, channels: int, kernel_size: int, dropout: float,
    lr: float, weight_decay: float, epochs: int = EPOCHS,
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
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
