"""Metrics and loss terms of the leave-one-case-out experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def macro_rmse(rows: list[dict]) -> float:
    """Mean of the RMSE of each case, over the runs with a measured VB."""
    df = pd.DataFrame(rows)
    rs = [float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"])))
          for _, g in df[df["observed"]].groupby("case") if len(g)]
    return float(np.mean(rs)) if rs else float("nan")


def macro_rmse_df(df: pd.DataFrame) -> float:
    """Like macro_rmse, for the output table of a gating experiment."""
    rs = [float(np.sqrt(mean_squared_error(g["y_true"], g["y_final"])))
          for _, g in df[df["observed"]].groupby("case") if len(g)]
    return float(np.mean(rs)) if rs else float("nan")


def macro_rmse_by_seed(df: pd.DataFrame, pred_col: str) -> tuple[float, float, list[dict]]:
    """Mean and standard deviation of the macro RMSE over the seeds, and the RMSE of each case."""
    obs = df[df["observed"]].copy()
    rows: list[dict] = []
    seed_values: list[float] = []
    for seed in sorted(obs["seed"].unique()):
        seed_df = obs[obs["seed"] == seed]
        case_values = []
        for case_id, g in seed_df.groupby("case", sort=True):
            rmse = float(np.sqrt(mean_squared_error(g["vb_true"], g[pred_col])))
            rows.append({"seed": int(seed), "case": int(case_id), "case_rmse": rmse, "n_obs": int(len(g))})
            case_values.append(rmse)
        seed_values.append(float(np.mean(case_values)))
    return float(np.mean(seed_values)), float(np.std(seed_values)), rows


def mse_on_mask(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((pred[mask] - target[mask]) ** 2).mean()


def delta_huber_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Huber loss on the change of VB from one measured run to the next."""
    losses = []
    for b in range(pred.shape[0]):
        valid_idx = torch.nonzero(mask[b], as_tuple=False).flatten()
        if valid_idx.numel() < 2:
            continue
        p = pred[b, valid_idx]
        y = target[b, valid_idx]
        losses.append(nn.functional.smooth_l1_loss(p[1:] - p[:-1], y[1:] - y[:-1]))
    if not losses:
        return torch.zeros((), device=pred.device)
    return torch.stack(losses).mean()


def split_model_arm(metrics: pd.DataFrame) -> pd.DataFrame:
    """Split the column model ("base::arm") into base_model and arm."""
    out = metrics.copy()
    parts = out["model"].str.split("::", n=1, expand=True)
    out.insert(0, "base_model", parts[0])
    out.insert(1, "arm", parts[1])
    return out.drop(columns=["model"])
