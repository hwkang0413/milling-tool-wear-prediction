from __future__ import annotations

import torch
from torch import nn

from milling_experiment_framework.models.dl.tcn_encoder import TCNEncoder


class ReprGRU(nn.Module):
    """Run-sequence GRU over *learned* per-run representations (TCN -> GRU).

    Counterpart of FeatGRU (B1 ``DeltaMetaRNN``): identical run-sequence GRU and
    head, but the per-run input is produced by a TCN encoder over the raw signal
    instead of the hand-crafted Delta+Meta vector. Only the representation differs,
    so a clean comparison isolates "learned vs hand-crafted representation".

    Sequencing mirrors FeatGRU exactly: all runs of a case, in chronological
    order, fed through a packed GRU; the head emits one VB per run.

    Forward operates on *flattened* runs (all runs of all cases in the batch
    concatenated case-by-case), so a single encoder call per step handles the
    whole batch regardless of per-run length:

        run_x       : [R, C, Tmax]  zero right-padded raw signals
        run_lengths : [R]           valid length per run (for masked pooling)
        seq_lengths : [B]           number of runs per case (sum == R)
        meta        : [R, meta_dim] or None  (appended to the learned latent)
    """

    def __init__(
        self,
        encoder: TCNEncoder,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        head_hidden: int = 32,
        cell_type: str = "gru",
        meta_dim: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.meta_dim = int(meta_dim)
        self.use_meta = self.meta_dim > 0
        rnn_input = int(encoder.latent_dim) + self.meta_dim

        cell = str(cell_type).lower()
        if cell not in {"gru", "lstm"}:
            raise ValueError(f"cell_type must be 'gru' or 'lstm', got '{cell_type}'")
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            rnn_input, int(hidden_size), int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(int(hidden_size), int(head_hidden)),
            nn.ReLU(),
            nn.Linear(int(head_hidden), 1),
        )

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

        packed = nn.utils.rnn.pack_padded_sequence(
            padded, seq_lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed = self.rnn(packed)[0]
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        return self.head(out).squeeze(-1)               # [B, Smax]  (padded)
