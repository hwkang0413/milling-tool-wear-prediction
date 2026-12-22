"""Inputs and outputs of the gating network that weights the base models."""

from __future__ import annotations

import numpy as np
import torch

from milling_experiment_framework.shared.networks import GatingNet


def make_gate_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    """Base predictions, their disagreement, the position of the run, and the conditions."""
    return np.concatenate([preds, [float(np.std(preds)), runpos], meta]).astype(np.float64)


def init_prior_bias(net: GatingNet, prior: list[float]) -> None:
    """Start the last layer from the prior weights."""
    with torch.no_grad():
        lp = np.log(np.array(prior, dtype=np.float32) + 1e-8)
        net.net[-1].bias.copy_(torch.tensor(lp - lp.mean()))


def predict_gate(net: GatingNet, mu: np.ndarray, sd: np.ndarray,
                 X: np.ndarray, P: np.ndarray, device: torch.device):
    """Weights of the base models and the weighted prediction."""
    net.eval()
    with torch.no_grad():
        Xs = ((X - mu) / sd).astype(np.float32)
        w  = net(torch.tensor(Xs, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)
