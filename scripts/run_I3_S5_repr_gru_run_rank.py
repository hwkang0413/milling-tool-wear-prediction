#!/usr/bin/env python3
"""I3_S5: Run-progression pairwise-ranking pretrain -> finetune ReprGRU.

Stage-1 (self-supervised, label-free): the TCN encoder's per-run latent is mapped
to a scalar score; a within-case *pairwise ranking* loss enforces that a later run
scores higher than an earlier one (logistic margin over all i<j pairs). This is the
ordinal/robust counterpart of I3_S4 — it injects the monotone wear-progression prior
without committing to an absolute t/T target, which can be more robust to
non-uniform run spacing. Stage-2: finetune ReprGRU on VB regression (identical recipe).

Arms: ReprGRU_scratch vs ReprGRU_pretrained (only encoder init differs).
Output: experiments/executions/I3/S5/{timestamp}_repr_run_rank/
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._repr_pretext_runner import run_experiment, train_pretext  # noqa: E402
from milling_experiment_framework.models.dl.repr_pretext import (  # noqa: E402
    LatentPretextHead, within_case_rank_loss,
)


def pretrain_run_rank(encoder, x, run_lengths, seq_lengths, device, epochs):
    head = LatentPretextHead(encoder, out_dim=1).to(device)
    train_pretext(head, epochs,
                  lambda: within_case_rank_loss(head(x, run_lengths).squeeze(-1), seq_lengths))


if __name__ == "__main__":
    run_experiment(
        exp_id="S5", tag="repr_run_rank",
        title="Run-progression pairwise-ranking pretrain -> finetune ReprGRU",
        pretext_label="run-rank(pairwise)",
        pretrain_fn=pretrain_run_rank, default_pre_epochs=50,
    )
