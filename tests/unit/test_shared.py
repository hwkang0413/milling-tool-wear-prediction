import numpy as np
import pandas as pd
import pytest
import torch

from milling_experiment_framework.shared.gating import init_prior_bias, make_gate_feature, predict_gate
from milling_experiment_framework.shared.metrics import (
    compute_metrics,
    delta_huber_loss,
    macro_rmse,
    macro_rmse_by_seed,
    split_model_arm,
)
from milling_experiment_framework.shared.networks import BNNMlp, DeltaMetaGRU, FeatTCN, GatingNet
from milling_experiment_framework.shared.sequences import (
    add_noise,
    cases_to_df,
    pad_sequences,
    raw_to_delta_meta,
    sigma_for_alpha,
)
from milling_experiment_framework.shared.signals import extract_features, extract_features_3stat, parse_signal

CPU = torch.device("cpu")


def test_parse_signal_replaces_missing_values():
    assert parse_signal("[1.5, nan, -2]").tolist() == [1.5, 0.0, -2.0]


def test_signal_statistics():
    signal = np.array([3.0, -4.0])
    mean, rms, std, absmax = extract_features(signal)
    assert (mean, std, absmax) == (-0.5, 3.5, 4.0)
    assert rms == pytest.approx(np.sqrt(12.5))
    assert extract_features_3stat(signal).tolist() == [rms, std, absmax]
    assert extract_features(np.array([])).tolist() == [0, 0, 0, 0]


def test_first_run_is_the_reference():
    raw = np.array([[1.0, 2.0], [4.0, 1.0]])
    meta = np.array([[0.5], [0.5]])
    assert raw_to_delta_meta(raw, meta).tolist() == [[0, 0, 0.5], [3, -1, 0.5]]


def test_noise():
    raw = np.zeros((2, 3), dtype=np.float32)
    assert sigma_for_alpha(np.ones(3), 0) is None
    sigma = sigma_for_alpha(np.ones(3), 0.5)
    noisy = add_noise(raw, sigma, np.random.default_rng(0))
    assert np.allclose(noisy, np.random.default_rng(0).normal(size=(2, 3)) * 0.5)


def test_pad_sequences_and_table():
    x, lengths = pad_sequences([np.ones((2, 3)), np.ones((1, 3))], CPU)
    assert x.shape == (2, 2, 3) and lengths.tolist() == [2, 1] and x[1, 1].sum() == 0
    table = cases_to_df({4: {"n_runs": 2, "runs": [1, 2], "vb": [0.1, 0.2], "seq": [[1, 2], [3, 4]]}})
    assert list(table) == ["case_id", "run", "VB", "f0", "f1"]
    assert table["f1"].tolist() == [2, 4]


def test_networks_give_one_value_per_run():
    x = torch.randn(2, 5, 6)
    assert DeltaMetaGRU(6, 8, 1, 0.0, 4)(x, torch.tensor([5, 3])).shape == (2, 5)
    assert BNNMlp(6)(x[0]).shape == (5,)
    tcn = FeatTCN(6).eval()
    late = x.clone()
    late[:, 3:] += 1.0
    before, after = tcn(x.transpose(1, 2)), tcn(late.transpose(1, 2))
    assert before.shape == (2, 5)
    assert torch.equal(before[:, :3], after[:, :3])  # later runs do not change earlier ones


def test_gate_starts_near_the_prior():
    net = GatingNet(4, 2, 8, 0.0)
    with torch.no_grad():
        net.net[-1].weight.zero_()
    init_prior_bias(net, [0.8, 0.2])
    preds = np.array([[1.0, 2.0]])
    feature = make_gate_feature(preds[0], 0.5, np.array([]))
    assert feature.tolist() == [1.0, 2.0, 0.5, 0.5]
    weights, combined = predict_gate(net, np.zeros(4), np.ones(4), feature[None], preds, CPU)
    assert np.allclose(weights, [[0.8, 0.2]]) and np.allclose(combined, [1.2])


def test_metrics():
    assert compute_metrics(np.array([0.0, 2.0]), np.array([0.0, 2.0])) == {"rmse": 0, "mae": 0, "r2": 1}
    rows = [
        {"seed": 0, "case": 1, "observed": True, "vb_true": 0.0, "vb_pred": 1.0},
        {"seed": 0, "case": 1, "observed": False, "vb_true": 0.0, "vb_pred": 9.0},
        {"seed": 0, "case": 2, "observed": True, "vb_true": 0.0, "vb_pred": 3.0},
    ]
    assert macro_rmse(rows) == 2.0
    assert macro_rmse_by_seed(pd.DataFrame(rows), "vb_pred")[:2] == (2.0, 0.0)


def test_delta_loss_ignores_a_constant_offset():
    target = torch.tensor([[0.1, 0.2, 0.4]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert delta_huber_loss(target + 5, target, mask) == pytest.approx(0, abs=1e-6)
    assert delta_huber_loss(target * 2, target, mask) > 0
    assert delta_huber_loss(target, target, mask & False) == 0


def test_split_model_arm():
    table = split_model_arm(pd.DataFrame({"model": ["GRU::Baseline"], "rmse": [0.1]}))
    assert table.to_dict("records") == [{"base_model": "GRU", "arm": "Baseline", "rmse": 0.1}]
