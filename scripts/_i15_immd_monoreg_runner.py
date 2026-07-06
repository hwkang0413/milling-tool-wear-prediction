"""I15 IMMD + MonoReg 결합 — I13(feature-space cross-case alignment)과 I14(output-space
run-order monotonicity)를 동시에 적용하고, 3-way DWA(Liu et al. 2019, K=3: source/immd/mono)로
가중치를 자동조정한다.

I13이 실패한 원인으로 진단된 것은 IMMD 손실 자체가 아니라 고정 sigmoid λc(epoch) 스케줄이
학습 후반 MSE 신호를 지운 것이었다. I14에서 DWA로 이 문제를 {source,mono} 2-term에 대해
해결했는데, 같은 처방을 IMMD에도 적용해 재검증한다(I14 ledger note의 예견된 후속).

L_total = λ_source·L_MSE + λ_immd·L_IMMD + λ_mono·L_mono
- λ는 3-way DWA로 매 epoch 자동조정. Case1 fold는 mono만 비활성화(IMMD는 유지, I13과 동일
  스코프) → 그 fold는 {source, immd} 2-way DWA로 자동 축소.
- L_IMMD·condition_weights·hidden-노출 모델(DeltaMetaRNNIMMD)은 I13 그대로 재사용.
- L_mono·MONO_EXCLUDED_CASES는 I14 그대로 재사용.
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

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE,
    NON_OBSERVED_RUNS,
    INPUT_DIM,
    add_noise,
    compute_sigma,
    obs_mask,
    raw_to_delta_meta,
)
from _i13_immd_runner import DeltaMetaRNNIMMD, condition_weights, immd_loss, IMMD_GAMMA  # noqa: E402
from _i14_monoreg_runner import mono_loss, MONO_MARGIN, MONO_TAU_D, MONO_EXCLUDED_CASES  # noqa: E402

EPOCHS = 200
GRAD_CLIP = 1.0
DWA_TAU = 2.0


def dwa_weights_k(hist: dict[str, list[float]], epoch: int, tau: float = DWA_TAU) -> dict[str, float]:
    """일반화된 K-term DWA(Liu 2019): λ_k = K·exp(w_k/τ)/Σexp(w_i/τ)."""
    keys = list(hist.keys())
    K = len(keys)
    if epoch < 2 or any(len(hist[k]) < 2 for k in keys):
        w = {k: 1.0 for k in keys}
    else:
        w = {k: hist[k][-1] / max(hist[k][-2], 1e-8) for k in keys}
    w = {k: float(np.clip(v, 1e-3, 1e3)) for k, v in w.items()}
    a = {k: v / tau for k, v in w.items()}
    m = max(a.values())
    e = {k: float(np.exp(v - m)) for k, v in a.items()}
    denom = sum(e.values())
    return {k: K * e[k] / denom for k in keys}


def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn_immd_mono(
    train_cases: dict,
    test_case: dict,
    test_case_id: int,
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
    immd_gamma: float = IMMD_GAMMA,
    mono_margin: float = MONO_MARGIN,
    mono_tau_d: float = MONO_TAU_D,
    epochs: int = EPOCHS,
    excluded_cases: set[int] = MONO_EXCLUDED_CASES,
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
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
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
        opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        pred, _ = model(xt, lt)
        pred = pred.squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
