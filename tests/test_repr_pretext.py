import torch

from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU
from milling_experiment_framework.models.dl.repr_pretext import (
    LatentPretextHead,
    masked_signal_stats,
    progression_targets,
    standardize_columns,
    within_case_rank_loss,
)
from milling_experiment_framework.models.dl.tcn_encoder import TCNEncoder


def test_latent_head_shape_and_sharing():
    enc = TCNEncoder(input_channels=4, channels=(8, 16), latent_dim=12)
    head = LatentPretextHead(enc, out_dim=16)
    out = head(torch.randn(5, 4, 300), torch.tensor([300, 200, 300, 150, 300]))
    assert out.shape == (5, 16)
    # shares the encoder ReprGRU would finetune
    model = ReprGRU(enc, hidden_size=16, num_layers=1, meta_dim=0)
    assert model.encoder is enc


def test_masked_signal_stats_matches_manual():
    x = torch.zeros(1, 1, 6)
    x[0, 0, :4] = torch.tensor([1.0, -3.0, 2.0, -2.0])   # valid part; tail is padding
    stats = masked_signal_stats(x, torch.tensor([4]))
    vals = x[0, 0, :4]
    assert stats.shape == (1, 4)   # mean,rms,std,peak for 1 channel
    assert torch.allclose(stats[0, 0], vals.mean(), atol=1e-4)               # mean=-0.5
    assert torch.allclose(stats[0, 1], torch.sqrt((vals ** 2).mean()), atol=1e-4)  # rms
    assert torch.allclose(stats[0, 2], vals.std(unbiased=False), atol=1e-4)  # std
    assert torch.allclose(stats[0, 3], vals.abs().max(), atol=1e-4)          # peak=3


def test_masked_stats_ignore_padding():
    real = torch.randn(1, 4, 200)
    padded = torch.cat([real, torch.randn(1, 4, 80) * 50], dim=-1)   # garbage tail
    s_real = masked_signal_stats(real)
    s_masked = masked_signal_stats(padded, torch.tensor([200]))
    assert torch.allclose(s_real, s_masked, atol=1e-4)


def test_standardize_columns():
    z = standardize_columns(torch.randn(20, 5) * 3 + 7)
    assert torch.allclose(z.mean(0), torch.zeros(5), atol=1e-5)
    assert torch.allclose(z.std(0, unbiased=True), torch.ones(5), atol=1e-1)


def test_progression_targets():
    t = progression_targets(torch.tensor([3, 1, 2]), device="cpu")
    assert torch.allclose(t, torch.tensor([0.0, 0.5, 1.0, 0.0, 0.0, 1.0]))


def test_rank_loss_prefers_increasing_scores():
    seq = torch.tensor([3, 2])
    increasing = torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0])   # later=higher within each case
    decreasing = torch.tensor([2.0, 1.0, 0.0, 1.0, 0.0])
    assert within_case_rank_loss(increasing, seq) < within_case_rank_loss(decreasing, seq)


def test_rank_loss_singleton_case_is_zero_grad_safe():
    s = torch.randn(1, requires_grad=True)
    loss = within_case_rank_loss(s, torch.tensor([1]))
    loss.backward()   # must not error on no-pair case
    assert torch.isfinite(loss)


def test_pretext_backward_updates_encoder():
    enc = TCNEncoder(input_channels=4, channels=(8, 16), latent_dim=10, dropout=0.0)
    head = LatentPretextHead(enc, out_dim=1)
    w0 = enc.proj.weight.detach().clone()
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    x = torch.randn(4, 4, 300)
    pred = head(x, torch.tensor([300, 300, 200, 300])).squeeze(-1)
    loss = within_case_rank_loss(pred, torch.tensor([2, 2]))
    loss.backward(); opt.step()
    assert not torch.allclose(w0, enc.proj.weight)   # encoder proj moved via shared params
