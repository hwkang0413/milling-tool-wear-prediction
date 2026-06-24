#!/usr/bin/env python3
"""I3_S3: Feature-distillation pretrain -> finetune ReprGRU.

Stage-1 (self-supervised, label-free): the TCN encoder's per-run latent is trained
to *predict the hand-crafted signal statistics* (mean/rms/std/peak per sensor, the
same 4 stats FeatGRU extracts) — distilling the known-good hand-crafted
representation into the learned encoder. Stage-2: finetune ReprGRU on VB regression
(identical recipe to I3_S1/S2). Motivated by S1's finding that the raw TCN latent is
weak (meta-dominated); distillation gives it a representation floor it can surpass.

Arms: ReprGRU_scratch vs ReprGRU_pretrained (only encoder init differs).
Output: experiments/executions/I3/S3/{timestamp}_repr_feat_distill/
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
from scripts.run_I3_S1_repr_gru_tcn import N_CHANNELS  # noqa: E402
from milling_experiment_framework.models.dl.repr_pretext import (  # noqa: E402
    LatentPretextHead, masked_signal_stats, standardize_columns,
)


def pretrain_feat_distill(encoder, x, run_lengths, seq_lengths, device, epochs):
    head = LatentPretextHead(encoder, out_dim=4 * N_CHANNELS).to(device)
    target = standardize_columns(masked_signal_stats(x, run_lengths)).detach()
    train_pretext(head, epochs, lambda: F.mse_loss(head(x, run_lengths), target))


if __name__ == "__main__":
    run_experiment(
        exp_id="S3", tag="repr_feat_distill",
        title="Feature-distillation pretrain -> finetune ReprGRU",
        pretext_label="feat-distill(16-stat)",
        pretrain_fn=pretrain_feat_distill, default_pre_epochs=50,
    )
