"""E2: Case 8 Underprediction RCA — 공통 헬퍼.

S2~S4 스크립트에서 import해 사용. FeatGRU I8-best config로 Case 8만 평가한다.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import compute_sigma, obs_mask  # noqa: E402
from _i8_hpo_runner import fit_predict_rnn_hpo                  # noqa: E402

TEST_CASE = 8
SEEDS = [0, 1, 2, 3, 4]

# I8_S2 FeatGRU best params
FEATGRU_BEST: dict = {
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.10250332782519057,
    "head_hidden": 32,
    "lr": 0.0010802651928861684,
    "weight_decay": 1.584086778692536e-05,
    "noise_alpha": 0.25,
}

# I8_S4 기준선 (FeatGRU, Case 8, 5-seed)
I8_BASELINE_RMSE: float = 0.148579


def eval_case8(
    train_cases: dict,
    all_cases: dict,
    device: torch.device,
    log=print,
) -> tuple[float, float, list[float], list[np.ndarray]]:
    """FeatGRU I8-best config, 5-seed, Case 8 test.

    Returns (mean_rmse, std_rmse, seed_rmses, seed_preds).
    """
    noise_alpha = float(FEATGRU_BEST["noise_alpha"])
    sigma = compute_sigma(train_cases, noise_alpha) if noise_alpha > 0 else None

    seed_rmses: list[float] = []
    seed_preds: list[np.ndarray] = []

    omask = obs_mask(TEST_CASE, all_cases[TEST_CASE]["runs"])
    vb_true = all_cases[TEST_CASE]["vb"][omask]

    for seed in SEEDS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = fit_predict_rnn_hpo(
                train_cases,
                all_cases[TEST_CASE],
                "FeatGRU",
                sigma,
                device,
                seed,
                hidden_size=int(FEATGRU_BEST["hidden_size"]),
                num_layers=int(FEATGRU_BEST["num_layers"]),
                dropout=float(FEATGRU_BEST["dropout"]),
                head_hidden=int(FEATGRU_BEST["head_hidden"]),
                lr=float(FEATGRU_BEST["lr"]),
                weight_decay=float(FEATGRU_BEST["weight_decay"]),
            )
        rmse = float(np.sqrt(np.mean((vb_true - pred[omask]) ** 2)))
        seed_rmses.append(rmse)
        seed_preds.append(pred)
        log(f"    seed={seed}  RMSE={rmse:.6f}")

    return (
        float(np.mean(seed_rmses)),
        float(np.std(seed_rmses)),
        seed_rmses,
        seed_preds,
    )


def truncate_case(case_data: dict, max_runs: int) -> dict:
    """Case 데이터를 앞에서 max_runs개로 자른다."""
    n = min(int(case_data["n_runs"]), max_runs)
    return {
        "raw": case_data["raw"][:n],
        "meta": case_data["meta"][:n],
        "vb": case_data["vb"][:n],
        "runs": case_data["runs"][:n],
        "n_runs": n,
    }
