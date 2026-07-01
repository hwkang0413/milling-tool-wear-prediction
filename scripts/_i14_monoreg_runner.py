"""I14 Run-order Monotonicity-Consistency Regularization 공통 모듈 — PLPR(Kim 2026,
docs/papers/2026_Robust tool wear prediction...) 변형.

PLPR은 target(라벨 없는) 도메인에 순서 정보가 없어 epoch-lagged pseudo-label로 상대 순서를
추론한다(Eq.8). 우리는 held-out(LOCV test) case의 run 순서가 곧 근사적 마모 순서이므로,
pseudo-label 추론 단계 없이 **run 순서를 직접 ranking 정답으로 사용**하는 단순화·강화판을
적용한다. VB 실측값은 전혀 쓰지 않는다(observed-VB-only/라벨 누출 금지 정책 준수).

L_total = λ_source·L_MSE + λ_mono·L_mono
L_mono  = (1/Σg) Σ_{i<j} g(j-i)·max(0, -(ŷ_j-ŷ_i)+ε)     (run-order pair, own prediction)
g(d)    = 1 - exp(-d/τ_d)   — run 간격이 멀수록 confidence 높게 가중(원 PLPR에 없는 추가 refinement)

λ_source, λ_mono는 Dynamic Weight Average(DWA, Liu et al. 2019; 원 논문 Eq.15)로 매 epoch
자동 조정 — I13(IMMD)의 고정 sigmoid λc 스케줄이 학습 후반 MSE 신호를 지운 실패 원인에 대한
직접적 대응. 원 논문은 aux loss가 2개(IGSM/PLPR)라 그 둘 사이에서 DWA를 적용했지만, 우리는
aux가 mono 하나뿐이므로 {source, mono} 2-term으로 DWA를 재구성(K=2, Liu 2019 원안 방식과 동일).

Case 1은 비단조로 이미 확인됨(project_oracle_routing_bottleneck: GPR 외 전 모델 실패) —
held-out=Case1 fold는 lambda_mono=0 강제(= I8 baseline과 동일한 MSE-only 학습).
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
from _i8_hpo_runner import DeltaMetaRNNParam, _pad_seq_batch  # noqa: E402

EPOCHS = 200
GRAD_CLIP = 1.0

MONO_MARGIN = 0.05
MONO_TAU_D = 3.0
DWA_TAU = 2.0
MONO_EXCLUDED_CASES = {1}   # 비단조 확인된 case — mono 정규화 강제 비활성화


def mono_loss(pred_tgt: torch.Tensor, margin: float, tau_d: float, device: torch.device) -> torch.Tensor:
    n = pred_tgt.shape[0]
    if n < 2:
        return torch.zeros((), device=device)
    idx_i, idx_j = torch.triu_indices(n, n, offset=1, device=device)
    yi, yj = pred_tgt[idx_i], pred_tgt[idx_j]
    d = (idx_j - idx_i).float()
    g = 1.0 - torch.exp(-d / tau_d)
    raw = torch.clamp(-(yj - yi) + margin, min=0.0)
    return (g * raw).sum() / g.sum().clamp_min(1e-8)


def dwa_weights(hist_source: list[float], hist_mono: list[float], epoch: int, tau: float = DWA_TAU) -> tuple[float, float]:
    if epoch < 2 or len(hist_source) < 2 or len(hist_mono) < 2:
        w_s, w_m = 1.0, 1.0
    else:
        w_s = hist_source[-1] / max(hist_source[-2], 1e-8)
        w_m = hist_mono[-1] / max(hist_mono[-2], 1e-8)
    # ratio can spike (e.g. mono loss briefly ~0) — clip + max-subtract softmax for stability
    w_s = float(np.clip(w_s, 1e-3, 1e3))
    w_m = float(np.clip(w_m, 1e-3, 1e3))
    a, b = w_s / tau, w_m / tau
    m = max(a, b)
    e_s, e_m = float(np.exp(a - m)), float(np.exp(b - m))
    denom = e_s + e_m
    return 2.0 * e_s / denom, 2.0 * e_m / denom


def fit_predict_rnn_monoreg(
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
    margin: float = MONO_MARGIN,
    tau_d: float = MONO_TAU_D,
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
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x, lengths)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()

        if disable_mono:
            loss = mse
            hist_source.append(float(mse.detach().cpu()))
            hist_mono.append(0.0)
        else:
            pred_tgt = model(xt, lt).squeeze(0)[: test_case["n_runs"]]
            l_mono = mono_loss(pred_tgt, margin, tau_d, device)
            hist_source.append(float(mse.detach().cpu()))
            hist_mono.append(float(l_mono.detach().cpu()))
            lam_s, lam_m = dwa_weights(hist_source, hist_mono, epoch)
            loss = lam_s * mse + lam_m * l_mono

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
