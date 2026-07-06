"""Self-supervised pretext heads/losses for warming the ReprGRU TCN encoder.

All pretexts share the I4_S2 two-stage design: a label-free Stage-1 objective
warms ``TCNEncoder`` (the *same* params ReprGRU later finetunes), isolating the
encoder-init effect (scratch vs pretrained) under an identical finetune recipe.

Unlike ``TCNForecaster`` (which uses only the causal backbone for within-run
forecasting), these heads operate on the pooled per-run latent ``encoder(x)`` and
thus pretrain the full encoder *including* its projection:

  - S3 feature-distillation : latent -> predict per-run hand-crafted signal stats
  - S4 run-progression      : latent -> predict normalized run position in [0,1]
  - S5 run-progression rank : latent -> score, within-case pairwise "later" ranking
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LatentPretextHead(nn.Module):
    """Pools a run to ``encoder.latent_dim`` then linearly maps to ``out_dim``.

    Shares ``encoder`` by reference, so pretraining this module updates the very
    encoder (tcn + proj) that ReprGRU will finetune.
    """

    def __init__(self, encoder, out_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(int(encoder.latent_dim), int(out_dim))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        z = self.encoder(x, lengths)   # [R, latent]
        return self.head(z)            # [R, out_dim]


def masked_signal_stats(x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
    """Per-run hand-crafted stats over valid timesteps: ``[R, 4*C]``.

    Columns are ``[mean(C), rms(C), std(C), peak(|x|)(C)]`` — the same 4 statistics
    FeatGRU extracts per sensor. Computed on the (already channel-standardized)
    batch tensor so the distillation target is label-free and fold-consistent.
    """
    r, c, t = x.shape
    if lengths is None:
        valid = torch.ones((r, 1, t), dtype=x.dtype, device=x.device)
    else:
        idx = torch.arange(t, device=x.device).view(1, 1, t)
        valid = (idx < lengths.to(x.device).view(-1, 1, 1)).to(x.dtype)   # [R, 1, T]
    n = valid.sum(-1).clamp(min=1)                                        # [R, 1]
    mean = (x * valid).sum(-1) / n                                        # [R, C]
    rms = torch.sqrt(((x ** 2) * valid).sum(-1) / n + 1e-12)
    std = torch.sqrt(((x - mean.unsqueeze(-1)) ** 2 * valid).sum(-1) / n + 1e-12)
    peak = (x.abs() * valid).amax(-1)                                     # |x|>=0, padded->0
    return torch.cat([mean, rms, std, peak], dim=1)                       # [R, 4C]


def standardize_columns(t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Column-wise z-score (over runs) so distillation targets are balanced."""
    mu = t.mean(dim=0, keepdim=True)
    sd = t.std(dim=0, keepdim=True).clamp(min=eps)
    return (t - mu) / sd


def progression_targets(seq_lengths: torch.Tensor, device) -> torch.Tensor:
    """Normalized chronological position in [0,1] per run, flattened case-by-case.

    Runs are assumed already ordered within each case block. A single-run case
    maps to 0.0.
    """
    parts = []
    for n in seq_lengths.tolist():
        parts.append(torch.linspace(0.0, 1.0, int(n)) if n > 1 else torch.zeros(1))
    return torch.cat(parts).to(device)


def within_case_rank_loss(scores: torch.Tensor, seq_lengths: torch.Tensor) -> torch.Tensor:
    """Logistic pairwise ranking: a later run should score higher than an earlier one.

    For every within-case pair ``i < j`` (j later), penalize ``softplus(-(s_j - s_i))``.
    """
    losses = []
    pos = 0
    for n in seq_lengths.tolist():
        n = int(n)
        s = scores[pos:pos + n]
        pos += n
        if n < 2:
            continue
        iu = torch.triu_indices(n, n, offset=1, device=scores.device)   # i<j
        d = s[iu[1]] - s[iu[0]]                                         # s_j - s_i
        losses.append(F.softplus(-d).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()
