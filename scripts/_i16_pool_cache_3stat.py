"""I16 16-model pool cache — 3-stat_nomean(current A5) + EXTRAPOLATED_RUNS re-run.

Swaps in the 3-stat/C7R8 versions of the models whose roots were re-run in this pass
(B1_S12 for FeatLSTM/FeatGRU, I5_S2 for the noise-aug ML/DL-Tab models), and keeps the
remaining pool entries (FeatTCN, ReprGRU, ReprLSTM, WDCNN) exactly as in the original
_i16_pool_cache.py — those roots (I8 HPO, I3 pretext) were **not** part of this redo's
scope (ordered [B4, I5, I16] by the user), so their slots stay pre-A5-change/A5-exempt
until a future pass re-runs I8/I14/I15 too. This is documented, not silently dropped.

For each I5_S2-sourced model, the arm identifier (which alpha level counts as that
model's "best") is kept IDENTICAL to the original pool's choice — only the underlying
data (3-stat vs 4-stat, with vs without C7R8) changes. Re-picking a new "best arm" under
3-stat would reintroduce a selection-bias step that wasn't in the original "nothing but
A5 changes" mandate.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

B1_S12_PATH = ("experiments/executions/class_B/B1/S12/"
              "2026-07-06_161520_all16_3stat_official_baseline/metrics/predictions.csv")
I5_S2_PATH = None   # filled in after I5_S2 completes (see POOL_SOURCES below)

# Unchanged from _i16_pool_cache.py (not part of this redo's scope: I8 HPO / I3 pretext roots)
UNCHANGED_SOURCES: dict[str, tuple[str, str]] = {
    "FeatTCN": ("experiments/executions/class_I/I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv", "FeatTCN"),
    "ReprGRU": ("experiments/executions/class_I/I3/S2/2026-06-24_100441_repr_gru_forecast_pretrain/metrics/predictions.csv", "ReprGRU_pretrained"),
    "ReprLSTM": ("experiments/executions/class_I/I3/S6/2026-06-24_121936_repr_lstm_forecast_pretrain/metrics/predictions.csv", "ReprLSTM_pretrained"),
    "WDCNN": ("experiments/executions/class_I/I3/S8/2026-06-26_170619_wdcnn_vb_pretrain/metrics/predictions.csv", "WDCNN_GRU_scratch"),
}

# I5_S2-sourced models: SAME arm identifier as the original pool, new (3-stat+C7R8) source file.
I5_MODEL_COL: dict[str, str] = {
    "BNN": "BNN::NoiseAug_a25",
    "XGBoost": "XGBoost::NoiseAug_a20",
    "SVR": "SVR::Baseline",
    "RandomForest": "RandomForest::NoiseAug_a10",
    "GPR": "GPR::NoiseAug_a10",
    "ElasticNet": "ElasticNet::NoiseAug_a25",
    "Lasso": "Lasso::NoiseAug_a30",
    "Ridge": "Ridge::NoiseAug_a25",
    "FeatureMLP": "FeatureMLP::NoiseAug_a20",
    "PLSR": "PLSR::NoiseAug_a30",
}

# B1_S12-sourced (current official 3-stat baseline)
B1_S12_MODEL_COL = {"FeatLSTM": "FeatLSTM", "FeatGRU": "FeatGRU"}

ALL_MODELS = list(B1_S12_MODEL_COL) + list(I5_MODEL_COL) + list(UNCHANGED_SOURCES)
N_BASE = len(ALL_MODELS)

# all-time-best RMSE per family, used for prior_i=softmax(-RMSE_i/tau) — updated in-place
# by set_i5_s2_path()/compute below once I5_S2's actual numbers are known.
FAMILY_RMSE: dict[str, float] = {
    "FeatLSTM": 0.093037, "FeatGRU": 0.096631,   # B1_S12
    "FeatTCN": 0.102023, "ReprGRU": 0.099082, "ReprLSTM": 0.105428, "WDCNN": 0.108735,  # unchanged
    # I5_S2 (2026-07-07, exec class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat), same arm as original pool:
    "BNN": 0.114289, "XGBoost": 0.119769, "SVR": 0.116892, "RandomForest": 0.121294,
    "GPR": 0.121048, "ElasticNet": 0.126343, "Lasso": 0.128450, "Ridge": 0.127526,
    "FeatureMLP": 0.120150, "PLSR": 0.131942,
}


def set_i5_s2_path(path: str) -> None:
    global I5_S2_PATH
    I5_S2_PATH = path


def load_pool_df() -> pd.DataFrame:
    if I5_S2_PATH is None:
        raise RuntimeError("call set_i5_s2_path(...) with the I5_S2 predictions.csv path first")
    frames = []
    b1 = pd.read_csv(ROOT / B1_S12_PATH)
    for family, col in B1_S12_MODEL_COL.items():
        sub = b1[b1["model"] == col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    i5 = pd.read_csv(ROOT / I5_S2_PATH)
    for family, col in I5_MODEL_COL.items():
        sub = i5[i5["model"] == col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    for family, (relpath, col) in UNCHANGED_SOURCES.items():
        df = pd.read_csv(ROOT / relpath)
        sub = df[df["model"] == col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    return pd.concat(frames, ignore_index=True)
