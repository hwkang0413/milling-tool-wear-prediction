"""KA-TCN — Sun et al. (2025) TCN backbone + KAN (B-spline) output layer.
See configs/techniques/sun2025_katcn_knowledge.yaml for full mechanism/deviations.

KAN layer here uses order-1 (piecewise-linear "hat") B-spline basis functions on a
fixed uniform grid over tanh-bounded input, per-channel, followed by a learnable
linear combination — a simplified but faithful instance of Phi(x) = sum_l gamma_l*B_l(x)
(paper's Eq. 8), avoiding a full De Boor recursive higher-order spline implementation.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SimpleKANLayer(nn.Module):
    """Per-input-channel order-1 B-spline (hat) basis expansion -> learnable linear combo."""

    def __init__(self, in_features: int, out_features: int, grid_size: int = 8) -> None:
        super().__init__()
        self.grid_size = grid_size
        knots = torch.linspace(-1.0, 1.0, grid_size)
        self.register_buffer("knots", knots)
        self.combine = nn.Linear(in_features * grid_size, out_features)

    def _hat_basis(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_features] in [-1,1] -> [..., in_features, grid_size]
        step = self.knots[1] - self.knots[0]
        d = (x.unsqueeze(-1) - self.knots) / step  # [..., F, G]
        return torch.clamp(1.0 - d.abs(), min=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(x)
        basis = self._hat_basis(x)  # [..., F, G]
        flat = basis.flatten(start_dim=-2)  # [..., F*G]
        return self.combine(flat)


class CausalTCNBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel_size, dilation=dilation, padding=self.pad)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out[:, :, : x.shape[-1]] if self.pad == 0 else out[:, :, : -self.pad]
        return self.act(out)


class KATCN(nn.Module):
    """TCN backbone + KAN output head. Input: [B, C_in, T] -> output: [B, T]."""

    def __init__(self, input_dim: int, channels: int = 64, n_layers: int = 3,
                 kernel_size: int = 3, kan_grid_size: int = 8) -> None:
        super().__init__()
        blocks = []
        cin = input_dim
        for i in range(n_layers):
            blocks.append(CausalTCNBlock(cin, channels, kernel_size, dilation=2 ** i))
            cin = channels
        self.tcn = nn.Sequential(*blocks)
        self.kan = SimpleKANLayer(channels, 1, grid_size=kan_grid_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x)             # [B, C, T]
        h = h.transpose(1, 2)       # [B, T, C]
        return self.kan(h).squeeze(-1)  # [B, T]


def build_knowledge_features(doc: float, feed: float, times: "np.ndarray",
                              doc_feed_range: tuple[float, float], time_range: tuple[float, float]):
    """process code (DOC*feed, train-only min-max) + wear-state proxy code
    (cumulative machining time, train-only min-max) — both causal (no VB used)."""
    import numpy as np
    lo_pf, hi_pf = doc_feed_range
    process_code = (doc * feed - lo_pf) / max(hi_pf - lo_pf, 1e-8)
    process_code = np.clip(process_code, 0.0, 1.0)
    lo_t, hi_t = time_range
    time_code = (times - lo_t) / max(hi_t - lo_t, 1e-8)
    time_code = np.clip(time_code, 0.0, 1.0)
    n = len(times)
    process_col = np.full((n, 1), process_code, dtype=np.float32)
    time_col = time_code.reshape(-1, 1).astype(np.float32)
    return np.concatenate([process_col, time_col], axis=1)
