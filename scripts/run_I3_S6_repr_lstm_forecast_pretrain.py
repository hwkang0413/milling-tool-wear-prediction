#!/usr/bin/env python3
"""I3_S6: Forecast-pretrain with LSTM cell (ReprLSTM).

I3_S2(coarse-forecast pretrain → finetune)를 GRU 대신 **LSTM cell**로 재실험. 동일한
raw-signal coarse-future forecasting 사전학습 + 동일 finetune 레시피, 시퀀스 셀만 LSTM.
질문: I3_S2에서 본 forecast-pretrain 이점(Δ≈-0.025)이 LSTM cell에서도 유지되는가?

단일변수 = encoder init(arm: ReprLSTM_scratch vs ReprLSTM_pretrained). scratch arm은
I3_S1 ReprLSTM(0.125126)을 재현(격리 sanity). 공유 runner(scripts/_repr_pretext_runner.py)
에 cell='lstm' 주입 — pretext/데이터/finetune 전부 S2와 공유.

Output: experiments/executions/I3/S6/{timestamp}_repr_lstm_forecast_pretrain/
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._repr_pretext_runner import run_experiment  # noqa: E402
from scripts.run_I3_S2_repr_gru_forecast_pretrain import PRETRAIN_CFG  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNForecaster  # noqa: E402


def pretrain_forecast(encoder, x, run_lengths, seq_lengths, device, epochs):
    """Stage-1 = I3_S2와 동일한 coarse-future forecasting (encoder backbone 워밍업)."""
    fc = TCNForecaster(encoder, window=PRETRAIN_CFG["window"],
                       horizon=PRETRAIN_CFG["horizon"]).to(device)
    opt = torch.optim.Adam(fc.parameters(), lr=PRETRAIN_CFG["lr"],
                           weight_decay=PRETRAIN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))
    fc.train()
    for _ in range(int(epochs)):
        opt.zero_grad()
        loss = fc.pretrain_loss(x, run_lengths)
        loss.backward()
        nn.utils.clip_grad_norm_(fc.parameters(), PRETRAIN_CFG["grad_clip"])
        opt.step(); sched.step()


if __name__ == "__main__":
    run_experiment(
        exp_id="S6", tag="repr_lstm_forecast_pretrain",
        title="Forecast-pretrain with LSTM cell (ReprLSTM)",
        pretext_label="coarse-forecast",
        pretrain_fn=pretrain_forecast, default_pre_epochs=PRETRAIN_CFG["epochs"],
        cell="lstm",
    )
