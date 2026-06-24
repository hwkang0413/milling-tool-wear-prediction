import pytest
import torch

from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU
from milling_experiment_framework.models.dl.tcn_encoder import (
    TCNEncoder,
    TCNForecaster,
    coarse_future_target,
    forecast_valid_lengths,
)


def test_coarse_future_target_alignment():
    x = torch.arange(6, dtype=torch.float32).view(1, 1, 6)   # [0,1,2,3,4,5]
    target = coarse_future_target(x, window=2, horizon=1)    # target[t]=mean(x[t+1],x[t+2])
    assert target.shape == (1, 1, 4)
    assert torch.allclose(target.view(-1), torch.tensor([1.5, 2.5, 3.5, 4.5]))


def test_forecast_valid_lengths():
    run_lengths = torch.tensor([10, 4, 2])
    valid = forecast_valid_lengths(run_lengths, window=2, horizon=1)  # L - 2
    assert valid.tolist() == [8, 2, 0]


def test_coarse_future_target_too_short():
    with pytest.raises(ValueError):
        coarse_future_target(torch.randn(1, 4, 5), window=4, horizon=4)


def test_forecaster_forward_shape():
    enc = TCNEncoder(input_channels=4, channels=(8, 16))
    fc = TCNForecaster(enc, window=50, horizon=50)
    y = fc(torch.randn(3, 4, 600))
    assert y.shape == (3, 4, 600)


def test_forecaster_is_causal():
    torch.manual_seed(0)
    enc = TCNEncoder(input_channels=4, channels=(8, 16), dropout=0.0)
    fc = TCNForecaster(enc, window=20, horizon=20).eval()
    x = torch.randn(1, 4, 128)
    with torch.no_grad():
        y1 = fc(x)
        x2 = x.clone(); x2[..., -1] += 7.0
        y2 = fc(x2)
    assert torch.allclose(y1[..., :-1], y2[..., :-1], atol=1e-5)


def test_pretrain_updates_shared_backbone():
    torch.manual_seed(0)
    enc = TCNEncoder(input_channels=4, channels=(8, 16), dropout=0.0)
    fc = TCNForecaster(enc, window=30, horizon=30)
    # ReprGRU built on the SAME encoder must see the pretrained backbone weights.
    model = ReprGRU(enc, hidden_size=16, num_layers=1, meta_dim=0)
    assert model.encoder is enc

    w_before = enc.tcn[0].net[0].parametrizations.weight.original0.detach().clone()
    opt = torch.optim.Adam(fc.parameters(), lr=1e-2)
    x = torch.randn(4, 4, 400)
    run_lengths = torch.tensor([400, 300, 400, 250])
    loss = fc.pretrain_loss(x, run_lengths)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    opt.step()
    w_after = enc.tcn[0].net[0].parametrizations.weight.original0.detach().clone()
    assert not torch.allclose(w_before, w_after)   # encoder backbone moved via shared params


def test_pretrain_loss_masking_runs():
    enc = TCNEncoder(input_channels=4, channels=(8,))
    fc = TCNForecaster(enc, window=30, horizon=10)
    x = torch.randn(2, 4, 200)
    full = fc.pretrain_loss(x, run_lengths=torch.tensor([200, 200]))
    masked = fc.pretrain_loss(x, run_lengths=torch.tensor([200, 60]))
    assert torch.isfinite(full) and torch.isfinite(masked)
