#!/usr/bin/env python3
"""I3_S4: Run-progression pretrain -> finetune ReprGRU.

Stage-1 (self-supervised, label-free): the TCN encoder's per-run latent is trained
to *predict the normalized chronological run position* (t/T) within its case — a
proxy for wear progression that uses only run ordering, never VB. This injects a
monotone progression prior aligned with both tool-wear physics and the run-sequence
hypothesis. Stage-2: finetune ReprGRU on VB regression (identical recipe).

Arms: ReprGRU_scratch vs ReprGRU_pretrained (only encoder init differs).
Output: experiments/executions/I3/S4/{timestamp}_repr_run_progression/
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._repr_pretext_runner import run_experiment, train_pretext  # noqa: E402
from milling_experiment_framework.models.dl.repr_pretext import (  # noqa: E402
    LatentPretextHead, progression_targets,
)


def pretrain_run_progression(encoder, x, run_lengths, seq_lengths, device, epochs):
    head = LatentPretextHead(encoder, out_dim=1).to(device)
    target = progression_targets(seq_lengths, device)
    train_pretext(head, epochs, lambda: F.mse_loss(head(x, run_lengths).squeeze(-1), target))


if __name__ == "__main__":
    run_experiment(
        exp_id="S4", tag="repr_run_progression",
        title="Run-progression pretrain -> finetune ReprGRU",
        pretext_label="run-progression(t/T)",
        pretrain_fn=pretrain_run_progression, default_pre_epochs=50,
    )
