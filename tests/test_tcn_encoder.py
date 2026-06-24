import pytest
import torch

from milling_experiment_framework.models.dl.tcn_encoder import TCNBlock, TCNEncoder


def test_forward_shape_fixed_length():
    enc = TCNEncoder(input_channels=4, latent_dim=19)
    z = enc(torch.randn(8, 4, 3000))
    assert z.shape == (8, 19)


@pytest.mark.parametrize("T", [120, 4096, 9001])
def test_variable_run_length_same_latent(T):
    enc = TCNEncoder(input_channels=4, latent_dim=24)
    z = enc(torch.randn(2, 4, T))
    assert z.shape == (2, 24)


@pytest.mark.parametrize("pooling,mult", [("avg", 1), ("max", 1), ("avg_max", 2)])
def test_pooling_variants(pooling, mult):
    enc = TCNEncoder(input_channels=4, channels=(8, 16), latent_dim=12, pooling=pooling)
    assert enc.proj.in_features == mult * 16
    assert enc(torch.randn(3, 4, 500)).shape == (3, 12)


def test_backward_step():
    enc = TCNEncoder(input_channels=4, latent_dim=19)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    z = enc(torch.randn(4, 4, 2000))
    loss = z.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in enc.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    opt.step()


def test_block_is_causal():
    # A change at the last timestep must not alter outputs at earlier timesteps.
    torch.manual_seed(0)
    block = TCNBlock(4, 4, kernel_size=7, dilation=2, dropout=0.0).eval()
    x = torch.randn(1, 4, 64)
    y1 = block(x)
    x2 = x.clone()
    x2[..., -1] += 5.0
    y2 = block(x2)
    assert torch.allclose(y1[..., :-1], y2[..., :-1], atol=1e-5)


def test_rejects_wrong_channels_and_rank():
    enc = TCNEncoder(input_channels=4)
    with pytest.raises(ValueError):
        enc(torch.randn(2, 6, 1000))      # wrong channel count
    with pytest.raises(ValueError):
        enc(torch.randn(2, 4, 5, 1000))   # not 3D


def test_from_config():
    cfg = {"model_design": {"tcn_encoder": {
        "input_channels": 4, "channels": [8, 16, 16], "kernel_size": 5,
        "dropout": 0.0, "latent_dim": 20, "pooling": "avg"}}}
    enc = TCNEncoder.from_config(cfg)
    assert enc.latent_dim == 20 and enc.pooling == "avg"
    assert enc(torch.randn(2, 4, 777)).shape == (2, 20)
