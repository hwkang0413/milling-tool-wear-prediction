"""Networks on run features."""

from __future__ import annotations

import torch
import torch.nn as nn

from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock


class BNNMlp(nn.Module):
    """MLP with dropout, sampled several times for a prediction (MC dropout)."""

    def __init__(self, d_in: int, hidden: tuple[int, ...] = (128, 64), p: float = 0.2) -> None:
        super().__init__()
        layers, prev = [], int(d_in)
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(float(p))]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DeltaMetaGRU(nn.Module):
    """GRU that predicts VB at every run of a padded sequence."""

    def __init__(self, input_dim: int, hidden_size: int, num_layers: int,
                 dropout: float, head_hidden: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_size, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1)
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        return self.head(out).squeeze(-1)


class FeatTCN(nn.Module):
    """Causal TCN that predicts VB at every run."""

    def __init__(self, input_dim, channels=(64, 64, 64), kernel_size=3, dropout=0.1):
        super().__init__()
        blocks, cin = [], int(input_dim)
        for i, c in enumerate(channels):
            blocks.append(TCNBlock(cin, c, kernel_size, dilation=2 ** i, dropout=dropout))
            cin = c
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(self, x):                       # [B, C, T]
        return self.head(self.tcn(x)).squeeze(1)


class GatingNet(nn.Module):
    """Gives each base model a weight. The weights add up to 1."""

    def __init__(self, in_dim: int, n_base: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_base),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)
