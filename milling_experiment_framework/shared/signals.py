"""Raw sensor signals and their statistics."""

from __future__ import annotations

import numpy as np


def parse_signal(value: object) -> np.ndarray:
    """Read a signal stored as the text "[v1, v2, ...]"."""
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr: np.ndarray) -> np.ndarray:
    """Mean, RMS, standard deviation and absolute maximum."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array(
        [np.mean(arr), np.sqrt(np.mean(arr ** 2)), np.std(arr), np.abs(arr).max()],
        dtype=np.float64,
    )


def extract_features_3stat(arr: np.ndarray) -> np.ndarray:
    """RMS, standard deviation and absolute maximum."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([np.sqrt((arr**2).mean()), arr.std(), np.abs(arr).max()], np.float64)


def channel_stats(cases, case_ids):
    """Mean and standard deviation of each channel over the signals of the given cases."""
    cat = np.concatenate([s for cid in case_ids for s in cases[cid]["signals"]], axis=1)
    mean = cat.mean(axis=1).astype(np.float32)
    std = cat.std(axis=1).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std
