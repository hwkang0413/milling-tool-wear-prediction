"""I25 H-MADG runner — Mo et al. 2025 (RCIM)의 학습 전략을 RS 모델에 이식.

논문 5단계 중 base 모델 학습에 해당하는 3단계를 구현:
  1. Data split: held-out case의 공정정보(기본 DOC — 논문 Table 7 최적)로 train 14-case를
     Ds(DOC 다름, 덜 유사)/Dq(DOC 같음, 더 유사)로 분할. 공정정보는 사전에 알려진 설정값이라
     A9(a)/(b) 위반 아님 — held-out의 신호/라벨은 어느 단계에서도 안 씀.
  2. Meta-learning(FOMAML, 논문 Eq.5-7): 매 meta-epoch마다 task 여러 개를 샘플 —
     task = (Ds에서 k_support case → inner 1-step 적응) 후 (Dq에서 q_query case로 평가).
     query loss의 1차 gradient로 outer Adam 업데이트. "새 조건 case에 빨리 적응하는 초기
     파라미터"를 찾는다.
  3. Fine-tuning: 수렴한 초기 파라미터를 Dq 전체로 지도학습 fine-tune 후 held-out 예측.

**논문과의 핵심 번역 차이(2026-07-09 구현 결정)**: 논문은 run 1개=샘플 1개(run 내부 신호를
시퀀스로)라 run 단위 k-shot(30 samples)이지만, 우리 FeatLSTM/FeatGRU는 case 전체
run-sequence가 입력 1개 — meta-task 단위를 **case**로 재정의(support/query 모두 case 집합).

아키텍처/noise/y-정규화는 I8_S5 plain 러너(_i8_hpo_runner_3stat)와 완전 동일 —
DeltaMetaRNNParam 재사용, sigma·ymu/ysd는 전체 14-case train 기준. 차이는 학습 절차뿐이라
I8_S5(None)와의 diff가 곧 H-MADG 학습 전략의 순수 효과다.

하이퍼파라미터 단일 출처: configs/techniques/mo2025_hmadg.yaml.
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
    INPUT_DIM, add_noise, raw_to_delta_meta,
)
from _i8_hpo_runner import DeltaMetaRNNParam, _pad_seq_batch  # noqa: E402

GRAD_CLIP = 1.0


def split_ds_dq(train_cases: dict, test_case: dict, criterion_idx: int = 0) -> tuple[list, list]:
    """공정정보(기본 DOC=meta[0])가 held-out과 같으면 Dq, 다르면 Ds."""
    test_val = float(test_case["meta"][0, criterion_idx])
    dq = [c for c in train_cases if float(train_cases[c]["meta"][0, criterion_idx]) == test_val]
    ds = [c for c in train_cases if c not in set(dq)]
    return ds, dq


def _batch_loss(model, case_ids, train_cases, sigma, rng, ymu, ysd, device):
    seqs = []
    for c in case_ids:
        info = train_cases[c]
        raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
        seqs.append(raw_to_delta_meta(raw, info["meta"]))
    x, lengths = _pad_seq_batch(seqs, device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in case_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)
    return ((model(x, lengths)[mask] - y[mask]) ** 2).mean()


def fit_predict_rnn_hmadg(
    train_cases: dict, test_case: dict, cell_type: str,
    sigma: np.ndarray | None, device: torch.device, seed: int,
    hidden_size: int, num_layers: int, dropout: float, head_hidden: int,
    weight_decay: float,
    inner_lr: float, outer_lr: float, ft_lr: float,
    meta_epochs: int, tasks_per_epoch: int, k_support: int, q_query: int,
    ft_epochs: int, criterion_idx: int = 0,
) -> tuple[np.ndarray, dict]:
    """H-MADG 학습 후 held-out 예측. 반환: (pred, diag) — diag에 Ds/Dq 구성 기록."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    ds_ids, dq_ids = split_ds_dq(train_cases, test_case, criterion_idx)
    diag = {"ds": ds_ids, "dq": dq_ids}
    # 안전장치: 분할 실패(빈 그룹) 시 plain 지도학습으로 폴백 — NASA scope에선 발생 안 함
    fallback = (len(ds_ids) == 0 or len(dq_ids) == 0)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_cases])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden).to(device)
    params = [p for p in model.parameters() if p.requires_grad]

    if not fallback:
        # --- Meta-learning stage (FOMAML) ---
        outer_opt = torch.optim.Adam(params, lr=outer_lr, betas=(0.9, 0.9), weight_decay=weight_decay)
        model.train()
        for _ in range(meta_epochs):
            outer_opt.zero_grad()
            for _t in range(tasks_per_epoch):
                sup = list(rng.choice(ds_ids, size=min(k_support, len(ds_ids)), replace=False))
                qry = list(rng.choice(dq_ids, size=min(q_query, len(dq_ids)), replace=False))
                saved = [p.detach().clone() for p in params]
                # inner: 1-step 적응 (theta' = theta - alpha * grad_support)
                s_loss = _batch_loss(model, sup, train_cases, sigma, rng, ymu, ysd, device)
                grads = torch.autograd.grad(s_loss, params)
                with torch.no_grad():
                    for p, g in zip(params, grads):
                        p.sub_(inner_lr * g)
                # query loss at theta' -> 1차 근사 outer gradient
                q_loss = _batch_loss(model, qry, train_cases, sigma, rng, ymu, ysd, device)
                qgrads = torch.autograd.grad(q_loss, params)
                with torch.no_grad():
                    for p, s in zip(params, saved):
                        p.copy_(s)
                for p, g in zip(params, qgrads):
                    p.grad = g.clone() if p.grad is None else p.grad.add_(g)
            for p in params:
                if p.grad is not None:
                    p.grad.div_(tasks_per_epoch)
            nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            outer_opt.step()

    # --- Fine-tuning stage (Dq 전체, 지도학습; fallback 시 전체 train) ---
    ft_ids = dq_ids if not fallback else list(train_cases)
    ft_opt = torch.optim.Adam(params, lr=ft_lr, weight_decay=weight_decay)
    ft_sch = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=ft_epochs)
    model.train()
    for _ in range(ft_epochs):
        ft_opt.zero_grad()
        loss = _batch_loss(model, ft_ids, train_cases, sigma, rng, ymu, ysd, device)
        loss.backward()
        nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        ft_opt.step(); ft_sch.step()

    # --- Test stage ---
    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None), diag
