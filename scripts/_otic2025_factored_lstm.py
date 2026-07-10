"""Factored-LSTM cell — Otic et al. (2025), "Optimized LSTM neural networks for
material damage predictions" (Nuclear Engineering and Design).

Standard LSTM: 4 separate gate weight matrices (i, f, o, c~), each O(dx*dh + dh*dh).
This paper's optimization (their Eqs. 1, 4-6): (1) combine all 4 gates into one matrix
multiply, then (2) factor that combined matrix into two low-rank matrices per input
path (x_t) and per recurrent path (h_{t-1}):

    z_x = U_x(W_x @ x_t)      W_x: [dx, r],  U_x: [r, 4*dh]
    z_h = U_h(W_h @ h_{t-1})  W_h: [dh, r],  U_h: [r, 4*dh]
    [i, f, o, c~] = split(activations(z_x + z_h + b))
    c_t = f*c_{t-1} + i*c~
    h_t = o*tanh(c_t)

rank r < min(dx, dh) is not specified in the paper ("problem-dependent, requires
tuning") — see configs/techniques/otic2025_factored_lstm.yaml for our chosen value
and rationale. No optimizer/lr/batch/epoch/quantitative-accuracy target is given in
the paper either; this project evaluates the cell under its own standard protocol.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FactoredLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.W_x = nn.Linear(input_size, rank, bias=False)
        self.U_x = nn.Linear(rank, 4 * hidden_size, bias=False)
        self.W_h = nn.Linear(hidden_size, rank, bias=False)
        self.U_h = nn.Linear(rank, 4 * hidden_size, bias=True)

    def forward(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state
        z_x = self.U_x(self.W_x(x_t))
        z_h = self.U_h(self.W_h(h_prev))
        gates = z_x + z_h
        i, f, o, g = gates.chunk(4, dim=-1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)
        return h_t, c_t


class FactoredLSTMLayer(nn.Module):
    """Single-layer factored-LSTM, batch_first, manual timestep loop (no cuDNN fast path)."""

    def __init__(self, input_size: int, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = FactoredLSTMCell(input_size, hidden_size, rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, input_size] -> out: [B, T, hidden_size]
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size)
        c = x.new_zeros(B, self.hidden_size)
        outs = []
        for t in range(T):
            h, c = self.cell(x[:, t, :], (h, c))
            outs.append(h)
        return torch.stack(outs, dim=1)


class DeltaMetaFactoredLSTM(nn.Module):
    """Drop-in replacement for DeltaMetaRNN's LSTM path using FactoredLSTMLayer."""

    def __init__(self, input_dim: int, hidden_size: int, rank: int, head_hidden: int) -> None:
        super().__init__()
        self.rnn = FactoredLSTMLayer(input_dim, hidden_size, rank)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden), nn.ReLU(),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        out = self.rnn(x)
        return self.head(out).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
