"""WDCNN per-run raw-signal encoder (drop-in for TCNEncoder).

WDCNN = Wide-first-kernel Deep CNN (Zhang et al. 2017, *Sensors*), purpose-built
for raw vibration/current fault-diagnosis signals. The first conv uses a *wide*
kernel with a large stride (acts as a learned band-pass / denoising filter and
aggressively downsamples the long 9000-step run signal); subsequent layers use
small (3-wide) kernels to build a deep representation.

Interface mirrors ``TCNEncoder`` so it slots into ``ReprGRU`` unchanged:
  - attribute ``input_channels``, ``latent_dim``
  - ``forward(x: [B, C, T], lengths: [B] | None) -> [B, latent_dim]`` with
    length-aware (masked) global pooling.

Causality note: within a single run the cut is fully observed before its VB is
predicted, so non-causal convolutions here are not leakage. Run-to-run causality
is enforced by the downstream GRU + LOCV protocol, not by this encoder.
"""
from __future__ import annotations

import torch
from torch import nn


def _conv_out(length: torch.Tensor, kernel: int, stride: int, padding: int) -> torch.Tensor:
    return torch.div(length + 2 * padding - kernel, stride, rounding_mode="floor") + 1


def _pool_out(length: torch.Tensor, kernel: int = 2, stride: int = 2) -> torch.Tensor:
    return torch.div(length - kernel, stride, rounding_mode="floor") + 1


class WDCNNEncoder(nn.Module):
    """Per-run raw-signal encoder ``[B, C, T] -> [B, latent_dim]`` (WDCNN backbone)."""

    def __init__(
        self,
        input_channels: int = 4,
        latent_dim: int = 19,
        first_kernel: int = 64,
        first_stride: int = 16,
        channels: tuple[int, ...] | list[int] = (16, 32, 64, 64, 64),
        kernel_size: int = 3,
        pool: int = 2,
        dropout: float = 0.1,
        pooling: str = "avg_max",
    ) -> None:
        super().__init__()
        channels = tuple(int(c) for c in channels)
        if input_channels <= 0 or latent_dim <= 0:
            raise ValueError("input_channels and latent_dim must be positive.")
        if not channels:
            raise ValueError("channels must not be empty.")
        if pooling not in {"avg", "max", "avg_max"}:
            raise ValueError(f"pooling must be one of avg|max|avg_max, got '{pooling}'")

        self.input_channels = int(input_channels)
        self.latent_dim = int(latent_dim)
        self.pooling = str(pooling)
        self.pool_k = int(pool)

        # per-conv (kernel, stride, padding) specs for exact output-length tracking
        self._specs: list[tuple[int, int, int]] = []
        blocks: list[nn.Module] = []
        cin = int(input_channels)
        for i, cout in enumerate(channels):
            if i == 0:
                k, s, p = int(first_kernel), int(first_stride), int(first_kernel) // 2
            else:
                k, s, p = int(kernel_size), 1, int(kernel_size) // 2
            self._specs.append((k, s, p))
            blocks += [
                nn.Conv1d(cin, cout, kernel_size=k, stride=s, padding=p),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.Dropout(float(dropout)),
                nn.MaxPool1d(kernel_size=self.pool_k, stride=self.pool_k),
            ]
            cin = cout
        self.backbone = nn.Sequential(*blocks)

        pool_mult = 2 if pooling == "avg_max" else 1
        self.proj = nn.Linear(pool_mult * channels[-1], int(latent_dim))

    def _out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """Valid output length per sample after all conv+pool stages."""
        L = lengths.clone()
        for k, s, p in self._specs:
            L = _conv_out(L, k, s, p)
            L = _pool_out(L, self.pool_k, self.pool_k)
        return L.clamp(min=1)

    def _pool(self, h: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
        # h: [B, Cout, T] -> [B, pool_mult * Cout]
        if lengths is None:
            avg, mx = h.mean(dim=-1), h.amax(dim=-1)
        else:
            out_len = self._out_lengths(lengths).to(h.device)
            t = h.shape[-1]
            idx = torch.arange(t, device=h.device).view(1, 1, t)
            valid = idx < out_len.view(-1, 1, 1)                 # [B, 1, T]
            counts = out_len.clamp(min=1).view(-1, 1).to(h.dtype)
            avg = (h * valid).sum(dim=-1) / counts
            mx = h.masked_fill(~valid, float("-inf")).amax(dim=-1)
        if self.pooling == "avg":
            return avg
        if self.pooling == "max":
            return mx
        return torch.cat([avg, mx], dim=-1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"WDCNNEncoder expects [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != self.input_channels:
            raise ValueError(f"Expected input_channels={self.input_channels}, got {x.shape[1]}")
        h = self.backbone(x)            # [B, Cout, T']
        z = self._pool(h, lengths)      # [B, pool_mult * Cout]
        return self.proj(z)             # [B, latent_dim]


if __name__ == "__main__":  # quick self-test
    enc = WDCNNEncoder(input_channels=4, latent_dim=19)
    xb = torch.randn(6, 4, 9000)
    lens = torch.tensor([9000, 9000, 8000, 9000, 5000, 9000])
    out = enc(xb, lens)
    print("latent_dim:", enc.latent_dim, "| out:", tuple(out.shape),
          "| out_lengths:", enc._out_lengths(lens).tolist())
    assert out.shape == (6, 19)
    print("OK")
