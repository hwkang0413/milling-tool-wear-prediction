"""I13 IMMD 공통 모듈 — Peng et al.(2026, docs/papers/2026_Frequency-aware...) 의
Improved MMD(IMMD) 손실을 FeatLSTM/FeatGRU/FeatTCN(I8 HPO-best 아키텍처)에 적용.

L_total = (1-λc)·L_MSE + λc·L_IMMD                                  (논문 Eq.24)
L_IMMD  = mean_{i,j} w_ij · ‖h_s_i − h_t_j‖²  (L2-normalized hidden) (Eq.22, pairwise)
w_ij    = sigmoid(−γ·‖p_s_i − p_t_j‖²), p=[DOC,feed,material] z-score (Eq.20-21)
λc(epoch) = sigmoid(k·(epoch/max_epoch − b))                         (Eq.23)

source = LOCV train case(들)의 run-level hidden, target = held-out test case의
run-level hidden(라벨 미사용, feature forward만). DOC/feed/material은 case당 상수이므로
weight는 case-pair 단위로 축약된다(process_info.csv 확인: case별 nunique=1).

design 편차(파이프라인 문서화 목적, Notion I13 페이지에도 기재):
  - λc의 b: 논문 원문 추출값 b∈[1,15]는 epoch/maxepoch∈[0,1] 스케일과 불일치(PDF 표기 문제로 판단).
    fraction(0~1)으로 재해석해 b=0.5 고정.
  - γ: 논문에 구체값 미기재 → z-scored p 기준 γ=1.0 고정.
  - k,γ,b 모두 grid search 미실시(스코프 제한). 고정 기본값 1회 실행.
  - target(test case) 입력 feature는 학습 중 매 epoch forward에 노출됨(VB 라벨은 미사용) —
    MMD 기반 domain adaptation의 구조적 요구사항(transductive). observed-VB-only 평가/라벨
    누출 금지 정책은 그대로 준수.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

IMMD_K = 8.0
IMMD_B = 0.5
IMMD_GAMMA = 1.0


def lambda_c(epoch: int, max_epoch: int, k: float = IMMD_K, b: float = IMMD_B) -> float:
    frac = epoch / max_epoch
    return float(1.0 / (1.0 + np.exp(-k * (frac - b))))


def condition_weights(train_cases: dict, test_case_meta: np.ndarray, gamma: float = IMMD_GAMMA) -> dict[int, float]:
    """case-level 공정조건(DOC/feed/material) z-score → pairwise sigmoid weight (Eq.20-21)."""
    ps = {c: info["meta"][0] for c, info in train_cases.items()}
    all_p = np.stack(list(ps.values()) + [test_case_meta])
    mu, sd = all_p.mean(0), all_p.std(0) + 1e-8
    p_t = (test_case_meta - mu) / sd
    weights: dict[int, float] = {}
    for c, p in ps.items():
        pn = (p - mu) / sd
        s = -gamma * float(np.sum((pn - p_t) ** 2))
        weights[c] = float(1.0 / (1.0 + np.exp(-s)))
    return weights


def immd_loss(
    h_src: torch.Tensor,
    lengths_src: torch.Tensor,
    case_order: list[int],
    weight_by_case: dict[int, float],
    h_tgt: torch.Tensor,
    len_tgt: int,
    device: torch.device,
) -> torch.Tensor:
    """Eq.22 pairwise weighted MMD (L2-normalized run-level hidden vectors)."""
    src_vecs, src_w = [], []
    for b, cid in enumerate(case_order):
        L = int(lengths_src[b])
        v = F.normalize(h_src[b, :L], dim=-1)
        src_vecs.append(v)
        src_w.append(torch.full((L,), weight_by_case[cid], device=device))
    src_vecs = torch.cat(src_vecs, dim=0)                 # [Ns, H]
    src_w = torch.cat(src_w, dim=0)                        # [Ns]
    tgt_vecs = F.normalize(h_tgt[0, :len_tgt], dim=-1)      # [Nt, H]

    dist = torch.cdist(src_vecs, tgt_vecs, p=2) ** 2        # [Ns, Nt]
    return (src_w.unsqueeze(1) * dist).mean()


# ─── 모델 (hidden 노출) ────────────────────────────────────────────────────────


class DeltaMetaRNNIMMD(nn.Module):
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

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)  # [B,T,H]
        pred = self.head(out).squeeze(-1)                                  # [B,T]
        return pred, out


class FeatTCNIMMD(nn.Module):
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

    def forward(self, x: torch.Tensor):  # x: [B,C,T]
        feat = self.tcn(x)                  # [B,C,T]
        pred = self.head(feat).squeeze(1)   # [B,T]
        return pred, feat.transpose(1, 2)   # [B,T,C]


def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn_immd(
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
    w_by_case = condition_weights(train_cases, test_case["meta"][0])

    model = DeltaMetaRNNIMMD(INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])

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

        _, h_tgt = model(xt, lt)
        l_immd = immd_loss(h_src, lengths, train_ids, w_by_case, h_tgt, test_case["n_runs"], device)

        lc = lambda_c(epoch, epochs)
        loss = (1.0 - lc) * mse + lc * l_immd
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        pred, _ = model(xt, lt)
        pred = pred.squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn_immd(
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
    w_by_case = condition_weights(train_cases, test_case["meta"][0])

    model = FeatTCNIMMD(INPUT_DIM, n_layers, channels, kernel_size, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)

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
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src, h_src = model(x)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()

        _, h_tgt = model(xt)
        l_immd = immd_loss(h_src, lengths, train_ids, w_by_case, h_tgt, test_case["n_runs"], device)

        lc = lambda_c(epoch, epochs)
        loss = (1.0 - lc) * mse + lc * l_immd
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        pred, _ = model(xt)
        pred = pred.squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
