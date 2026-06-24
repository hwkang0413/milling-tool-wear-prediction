import pytest
import torch

from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU
from milling_experiment_framework.models.dl.tcn_encoder import TCNEncoder


def test_masked_pool_matches_unpadded():
    # A right-padded run must pool identically to the same run at its true length,
    # because causal convs do not leak padding into valid positions.
    enc = TCNEncoder(input_channels=4, channels=(8, 16), latent_dim=12, dropout=0.0).eval()
    real = torch.randn(1, 4, 300)
    padded = torch.cat([real, torch.zeros(1, 4, 120)], dim=-1)
    lengths = torch.tensor([300])
    with torch.no_grad():
        z_full = enc(real)
        z_masked = enc(padded, lengths)
    assert torch.allclose(z_full, z_masked, atol=1e-5)


def _make(meta_dim, cell="gru"):
    enc = TCNEncoder(input_channels=4, channels=(8, 16), latent_dim=10, dropout=0.0)
    return ReprGRU(enc, hidden_size=32, num_layers=2, head_hidden=16,
                   cell_type=cell, meta_dim=meta_dim)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_forward_shape_and_padding_axes(cell):
    # 2 cases with 3 and 2 runs -> R=5 flattened runs.
    model = _make(meta_dim=0, cell=cell)
    run_x = torch.randn(5, 4, 400)
    run_lengths = torch.tensor([400, 250, 400, 180, 400])
    seq_lengths = torch.tensor([3, 2])
    out = model(run_x, run_lengths, seq_lengths)
    assert out.shape == (2, 3)   # [B, Smax]


def test_meta_concat_and_backward():
    model = _make(meta_dim=3)
    run_x = torch.randn(5, 4, 400)
    run_lengths = torch.tensor([400, 250, 400, 180, 400])
    seq_lengths = torch.tensor([3, 2])
    meta = torch.randn(5, 3)
    out = model(run_x, run_lengths, seq_lengths, meta)
    # mask padded slot (case 2 has only 2 runs) before loss
    target = torch.zeros_like(out)
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    loss = ((out - target)[mask] ** 2).mean()
    loss.backward()
    enc_grads = [p.grad for p in model.encoder.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in enc_grads)


def test_meta_contract_errors():
    model = _make(meta_dim=3)
    run_x = torch.randn(2, 4, 100)
    with pytest.raises(ValueError):
        model(run_x, torch.tensor([100, 100]), torch.tensor([2]))  # meta required but missing
    model0 = _make(meta_dim=0)
    with pytest.raises(ValueError):
        model0(run_x, torch.tensor([100, 100]), torch.tensor([2]), meta=torch.randn(2, 3))
    with pytest.raises(ValueError):
        model0(run_x, torch.tensor([100, 100]), torch.tensor([3]))  # seq_lengths sum mismatch
