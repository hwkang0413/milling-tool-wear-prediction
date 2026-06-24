from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


@dataclass(frozen=True)
class TCNEncoderConfig:
    """Config for the ReprGRU run-level TCN encoder.

    The encoder maps a single run's raw multi-sensor signal ``[C, T]`` to a
    fixed per-run latent vector ``[latent_dim]``, independent of the (variable)
    run length ``T``. Stacking these latents over a case's runs yields the
    representation sequence consumed by the run-sequence GRU (ReprGRU), in
    place of the hand-crafted Delta+Meta feature vector used by FeatGRU (B1).
    """

    input_channels: int = 4                       # A3: AC + vT + vS + aS
    channels: tuple[int, ...] = (16, 16, 32)      # one residual block per entry
    kernel_size: int = 7
    dropout: float = 0.1
    latent_dim: int = 19                          # ~FeatGRU 19-dim, capacity match
    pooling: str = "avg_max"                      # {"avg", "max", "avg_max"}


class _Chomp1d(nn.Module):
    """Trim the right-side padding so each conv stays strictly causal."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[..., : -self.chomp_size].contiguous()


class TCNBlock(nn.Module):
    """Two dilated causal convolutions with a residual connection (Bai et al., 2018)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        pad = (int(kernel_size) - 1) * int(dilation)
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size,
                                  padding=pad, dilation=dilation)),
            _Chomp1d(pad), nn.ReLU(), nn.Dropout(float(dropout)),
            weight_norm(nn.Conv1d(out_channels, out_channels, kernel_size,
                                  padding=pad, dilation=dilation)),
            _Chomp1d(pad), nn.ReLU(), nn.Dropout(float(dropout)),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x if self.downsample is None else self.downsample(x)
        return torch.relu(self.net(x) + res)


class TCNEncoder(nn.Module):
    """Per-run raw-signal encoder: ``[B, C, T] -> [B, latent_dim]``.

    Dilations grow as ``2 ** i`` so the receptive field covers long runs without
    windowing; a global temporal pool over ``T`` absorbs variable run length.
    """

    def __init__(
        self,
        input_channels: int = 4,
        channels: tuple[int, ...] | list[int] = (16, 16, 32),
        kernel_size: int = 7,
        dropout: float = 0.1,
        latent_dim: int = 19,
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

        self.config = TCNEncoderConfig(
            input_channels=int(input_channels),
            channels=channels,
            kernel_size=int(kernel_size),
            dropout=float(dropout),
            latent_dim=int(latent_dim),
            pooling=str(pooling),
        )
        self.input_channels = int(input_channels)
        self.latent_dim = int(latent_dim)
        self.pooling = str(pooling)

        blocks: list[nn.Module] = []
        cin = int(input_channels)
        for i, cout in enumerate(channels):
            blocks.append(TCNBlock(cin, cout, kernel_size, dilation=2 ** i, dropout=dropout))
            cin = cout
        self.tcn = nn.Sequential(*blocks)

        pool_mult = 2 if pooling == "avg_max" else 1
        self.proj = nn.Linear(pool_mult * channels[-1], int(latent_dim))

    @classmethod
    def from_config(cls, config: dict, input_channels: int | None = None) -> "TCNEncoder":
        design = config.get("model_design", {})
        enc = design.get("tcn_encoder", {})
        return cls(
            input_channels=int(enc.get("input_channels", input_channels if input_channels is not None else 4)),
            channels=tuple(int(c) for c in enc.get("channels", [16, 16, 32])),
            kernel_size=int(enc.get("kernel_size", 7)),
            dropout=float(enc.get("dropout", 0.1)),
            latent_dim=int(enc.get("latent_dim", 19)),
            pooling=str(enc.get("pooling", "avg_max")),
        )

    def _pool(self, h: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
        # h: [B, Cout, T] -> [B, pool_mult * Cout]
        if lengths is None:
            avg = h.mean(dim=-1)
            mx = h.amax(dim=-1)
        else:
            # Causal convs guarantee valid positions (t < length) are unaffected
            # by right-padding, so masked pooling over [0, length) is exact.
            t = h.shape[-1]
            idx = torch.arange(t, device=h.device).view(1, 1, t)
            valid = idx < lengths.to(h.device).view(-1, 1, 1)        # [B, 1, T]
            counts = lengths.to(h.device).clamp(min=1).view(-1, 1).to(h.dtype)
            avg = (h * valid).sum(dim=-1) / counts
            mx = h.masked_fill(~valid, float("-inf")).amax(dim=-1)
        if self.pooling == "avg":
            return avg
        if self.pooling == "max":
            return mx
        return torch.cat([avg, mx], dim=-1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"TCNEncoder expects [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected input_channels={self.input_channels}, got {x.shape[1]}"
            )
        h = self.tcn(x)                # [B, Cout, T]
        z = self._pool(h, lengths)     # [B, pool_mult * Cout]
        return self.proj(z)            # [B, latent_dim]


def coarse_future_target(x: torch.Tensor, window: int, horizon: int) -> torch.Tensor:
    """Coarse future-mean targets for self-supervised forecasting.

    ``target[..., t] = mean( x[..., t + horizon : t + horizon + window] )`` — the
    average raw signal over a future window. Averaging (vs next-sample) biases the
    pretext toward slow dynamics (tool-wear drift) rather than high-frequency
    spindle/AE texture. Returns ``[B, C, L]`` with ``L = (T - window + 1) - horizon``.
    """
    window, horizon = int(window), int(horizon)
    if window <= 0 or horizon < 0:
        raise ValueError("window must be > 0 and horizon >= 0.")
    pooled = F.avg_pool1d(x, kernel_size=window, stride=1)   # pooled[..., s] = mean(x[..., s:s+window])
    length = pooled.shape[-1] - horizon
    if length <= 0:
        raise ValueError(f"signal too short for window={window}, horizon={horizon}")
    return pooled[..., horizon : horizon + length].contiguous()


def forecast_valid_lengths(run_lengths: torch.Tensor, window: int, horizon: int) -> torch.Tensor:
    """Per-run count of timesteps whose full future window lies inside the run.

    A position ``t`` is supervised only if ``t + horizon + window <= run_length``,
    i.e. there are ``run_length - window - horizon + 1`` valid positions (clamped at 0).
    """
    return (run_lengths - int(window) - int(horizon) + 1).clamp(min=0)


class TCNForecaster(nn.Module):
    """Self-supervised coarse-future forecasting head over a ``TCNEncoder`` backbone.

    Reuses ``encoder.tcn`` (the *same* parameters), so pretraining this module
    directly updates the encoder backbone that ReprGRU will later finetune. The
    head maps causal per-timestep features back to the sensor space to predict
    the coarse future target. After pretraining, discard the head and attach the
    (now warm) encoder to ReprGRU.
    """

    def __init__(self, encoder: TCNEncoder, window: int = 300, horizon: int = 300) -> None:
        super().__init__()
        self.encoder = encoder
        self.window = int(window)
        self.horizon = int(horizon)
        cout = int(encoder.config.channels[-1])
        self.head = nn.Conv1d(cout, int(encoder.input_channels), kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.encoder.input_channels:
            raise ValueError(
                f"TCNForecaster expects [B, {self.encoder.input_channels}, T], got {tuple(x.shape)}"
            )
        h = self.encoder.tcn(x)        # [B, Cout, T]  (causal)
        return self.head(h)            # [B, C, T]  per-timestep coarse-future prediction

    def pretrain_loss(self, x: torch.Tensor, run_lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Masked MSE between predicted and coarse-future targets over valid positions."""
        pred = self(x)                                              # [B, C, T]
        target = coarse_future_target(x, self.window, self.horizon)  # [B, C, L]
        length = target.shape[-1]
        pred = pred[..., :length]                                   # align to supervised span
        se = (pred - target) ** 2                                   # [B, C, L]
        if run_lengths is None:
            return se.mean()
        valid = forecast_valid_lengths(run_lengths, self.window, self.horizon)  # [B]
        idx = torch.arange(length, device=x.device).view(1, 1, length)
        mask = idx < valid.to(x.device).view(-1, 1, 1)             # [B, 1, L]
        denom = mask.sum().clamp(min=1) * se.shape[1]              # valid positions * channels
        return (se * mask).sum() / denom
