"""Run sequences of a case: tables, padding, relative features and noise."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def pad_sequences(seqs: list[np.ndarray], device: torch.device):
    """Pad sequences with zeros to [B, L, F]. The lengths stay on the CPU."""
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def cases_to_df(cases: dict[int, dict]) -> pd.DataFrame:
    """One row per run, with the features in the columns f0, f1, ..."""
    rows = []
    for case_id, info in cases.items():
        for i in range(info["n_runs"]):
            rec = {"case_id": case_id, "run": int(info["runs"][i]), "VB": float(info["vb"][i])}
            for k, v in enumerate(info["seq"][i]):
                rec[f"f{k}"] = float(v)
            rows.append(rec)
    return pd.DataFrame(rows)


def raw_to_delta_meta(raw_mat: np.ndarray, meta: np.ndarray) -> np.ndarray:
    """Change from the first run, followed by the cutting conditions."""
    delta = raw_mat - raw_mat[0]
    delta = np.where(np.isfinite(delta), delta, 0.0)
    return np.concatenate([delta, meta], axis=1).astype(np.float32)


def compute_base_std(train_cases: dict) -> np.ndarray:
    all_raw = np.concatenate([info["raw"] for info in train_cases.values()], axis=0)
    return np.std(all_raw, axis=0, ddof=1).astype(np.float32)


def sigma_for_alpha(base_std: np.ndarray, alpha: float) -> np.ndarray | None:
    if alpha <= 0:
        return None
    return np.maximum(alpha * base_std, 1e-8).astype(np.float32)


def add_noise(raw_mat: np.ndarray, sigma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return raw_mat + rng.normal(0.0, 1.0, raw_mat.shape).astype(np.float32) * sigma
