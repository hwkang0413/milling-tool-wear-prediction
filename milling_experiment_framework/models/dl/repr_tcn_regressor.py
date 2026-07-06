from __future__ import annotations

import torch
from torch import nn

from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock, TCNEncoder


class ReprTCN(nn.Module):
    """Run-sequence TCN over *learned* per-run representations (TCN encoder -> TCN seq head).

    Counterpart of FeatTCN (B1 ``FeatTCN``): identical run-axis dilated-causal-conv
    sequence head, but the per-run input is produced by a TCN encoder over the raw
    signal instead of the hand-crafted Delta+Meta vector. Same representation as
    ReprGRU/ReprLSTM (``repr_gru_regressor.ReprGRU``); only the sequence head
    differs (dilated conv over the run axis instead of a recurrent cell). Completes
    the representation x sequence-head grid: {Feat, Repr} x {GRU, LSTM, TCN}.

    Sequencing mirrors ReprGRU exactly: all runs of a case, in chronological order,
    encoded independently (order-invariant per-run encoding) then padded to
    [B, Smax, D] before the run-axis TCN is applied — so shuffling run order at the
    data level (see B4 shuffled-sequence ablation) has the same effect here as it
    does on FeatTCN: it does not change any single run's representation, only the
    positions the sequence head sees them in.

        run_x       : [R, C, Tmax]  zero right-padded raw signals
        run_lengths : [R]           valid length per run (for masked pooling)
        seq_lengths : [B]           number of runs per case (sum == R)
        meta        : [R, meta_dim] or None  (appended to the learned latent)
    """

    def __init__(
        self,
        encoder: TCNEncoder,
        channels: tuple[int, ...] = (64, 64, 64),
        kernel_size: int = 3,
        dropout: float = 0.1,
        meta_dim: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.meta_dim = int(meta_dim)
        self.use_meta = self.meta_dim > 0
        cin = int(encoder.latent_dim) + self.meta_dim

        blocks: list[nn.Module] = []
        for i, cout in enumerate(channels):
            blocks.append(TCNBlock(cin, cout, kernel_size, dilation=2 ** i, dropout=dropout))
            cin = cout
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(
        self,
        run_x: torch.Tensor,
        run_lengths: torch.Tensor,
        seq_lengths: torch.Tensor,
        meta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if run_x.ndim != 3:
            raise ValueError(f"run_x must be [R, C, Tmax], got {tuple(run_x.shape)}")
        total_runs = int(seq_lengths.sum().item())
        if run_x.shape[0] != total_runs:
            raise ValueError(
                f"run_x has {run_x.shape[0]} runs but seq_lengths sum to {total_runs}"
            )
        if self.use_meta == (meta is None):
            raise ValueError(
                f"meta_dim={self.meta_dim} but meta={'absent' if meta is None else 'present'}"
            )

        z = self.encoder(run_x, run_lengths)            # [R, latent]
        if self.use_meta:
            if meta.shape != (total_runs, self.meta_dim):
                raise ValueError(
                    f"meta must be [{total_runs}, {self.meta_dim}], got {tuple(meta.shape)}"
                )
            z = torch.cat([z, meta], dim=-1)            # [R, latent + meta]

        # Split flat run latents back into per-case sequences and pad to [B, Smax, D].
        seqs = torch.split(z, [int(n) for n in seq_lengths.tolist()], dim=0)
        padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True)   # [B, Smax, D]
        x = padded.transpose(1, 2)                                  # [B, D, Smax]
        out = self.tcn(x)                                           # [B, Cout, Smax]
        return self.head(out).squeeze(1)                            # [B, Smax]  (padded)
