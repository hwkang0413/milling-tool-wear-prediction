import numpy as np
import pandas as pd

from scripts._artifacts import compute_metrics, locv_metrics_from_predictions


def test_compute_metrics_basic():
    m = compute_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert m["rmse"] == 0.0 and m["mae"] == 0.0 and m["r2"] == 1.0


def test_compute_metrics_known_values():
    m = compute_metrics([0.0, 0.0], [1.0, -1.0])
    assert abs(m["rmse"] - 1.0) < 1e-9
    assert abs(m["mae"] - 1.0) < 1e-9


def test_r2_nan_for_single_or_constant():
    assert np.isnan(compute_metrics([2.0], [1.5])["r2"])          # single point
    assert np.isnan(compute_metrics([3.0, 3.0], [2.0, 4.0])["r2"])  # zero variance


def test_locv_metrics_observed_filter_and_shape():
    # 1 model, 1 seed, 2 cases; one run is interpolated (observed=False) and must be ignored.
    rows = [
        {"model": "M", "seed": 0, "case": 1, "run": 1, "vb_true": 0.0, "vb_pred": 0.0, "observed": True},
        {"model": "M", "seed": 0, "case": 1, "run": 2, "vb_true": 1.0, "vb_pred": 1.0, "observed": True},
        {"model": "M", "seed": 0, "case": 1, "run": 3, "vb_true": 9.0, "vb_pred": 0.0, "observed": False},
        {"model": "M", "seed": 0, "case": 2, "run": 1, "vb_true": 0.0, "vb_pred": 0.5, "observed": True},
        {"model": "M", "seed": 0, "case": 2, "run": 2, "vb_true": 2.0, "vb_pred": 1.5, "observed": True},
    ]
    out = locv_metrics_from_predictions(pd.DataFrame(rows))
    assert list(out["model"]) == ["M"]
    # case1 RMSE=0, case2 RMSE=0.5 -> mean 0.25 (interpolated run excluded)
    assert abs(float(out["rmse_mean"].iloc[0]) - 0.25) < 1e-9
    assert int(out["n_seed"].iloc[0]) == 1
    for col in ["rmse_mean", "r2_mean", "mae_mean", "rmse_std"]:
        assert col in out.columns
