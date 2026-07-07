"""I16 16-model pool cache v2 — 3-stat_nomean(current A5) + EXTRAPOLATED_RUNS(C7R8),
now with I14_S4(MonoReg)/I15_S5(IMMD+MonoReg) also re-run for all 3 Run-level Sequential
models (FeatLSTM/FeatGRU/FeatTCN) under this protocol.

Selection rule (unchanged from the original pool's methodology): for each Run-sequential
model, take whichever of {plain I8-HPO-best (B1_S12/I8_S4), MonoReg-only (I14_S4),
IMMD+MonoReg (I15_S5)} scores lowest RMSE under this pass — this mirrors exactly how the
original I16 pool chose IMMD+MonoReg for FeatLSTM and MonoReg-only for FeatGRU (whichever
technique won per model), not a new post-hoc search. Under 3-stat+C7R8, IMMD+MonoReg
(I15_S5) wins for all three models:
  FeatLSTM: I14_S4=0.086352, I15_S5=0.084566(best), B1_S12=0.093037
  FeatGRU:  I14_S4=0.088233, I15_S5=0.086302(best), B1_S12=0.096631
  FeatTCN:  I14_S4=0.099789, I15_S5=0.091663(best), I8_S4 =0.102023

ReprGRU/ReprLSTM/WDCNN remain unchanged (I3 pretext roots still outside this redo's scope).
ML/DL-Tab 10 models remain from I5_S2 (same arm identifiers as before, unchanged from v1).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

I15_S5_PATH = "experiments/executions/class_I/I15/S5/2026-07-07_122810_immd_monoreg_3models_3stat/metrics/predictions.csv"
I5_S2_PATH = "experiments/executions/class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat/metrics/predictions.csv"

# All 3 Run-sequential models are sourced from I15_S5 (IMMD+MonoReg won uniformly)
SEQ_MODEL_COL: dict[str, str] = {"FeatLSTM": "FeatLSTM", "FeatGRU": "FeatGRU", "FeatTCN": "FeatTCN"}

UNCHANGED_SOURCES: dict[str, tuple[str, str]] = {
    "ReprGRU": ("experiments/executions/class_I/I3/S2/2026-06-24_100441_repr_gru_forecast_pretrain/metrics/predictions.csv", "ReprGRU_pretrained"),
    "ReprLSTM": ("experiments/executions/class_I/I3/S6/2026-06-24_121936_repr_lstm_forecast_pretrain/metrics/predictions.csv", "ReprLSTM_pretrained"),
    "WDCNN": ("experiments/executions/class_I/I3/S8/2026-06-26_170619_wdcnn_vb_pretrain/metrics/predictions.csv", "WDCNN_GRU_scratch"),
}

I5_MODEL_COL: dict[str, str] = {
    "BNN": "BNN::NoiseAug_a25", "XGBoost": "XGBoost::NoiseAug_a20", "SVR": "SVR::Baseline",
    "RandomForest": "RandomForest::NoiseAug_a10", "GPR": "GPR::NoiseAug_a10",
    "ElasticNet": "ElasticNet::NoiseAug_a25", "Lasso": "Lasso::NoiseAug_a30",
    "Ridge": "Ridge::NoiseAug_a25", "FeatureMLP": "FeatureMLP::NoiseAug_a20", "PLSR": "PLSR::NoiseAug_a30",
}

FAMILY_RMSE: dict[str, float] = {
    "FeatLSTM": 0.084566, "FeatGRU": 0.086302, "FeatTCN": 0.091663,   # I15_S5
    "ReprGRU": 0.099082, "ReprLSTM": 0.105428, "WDCNN": 0.108735,      # unchanged
    "BNN": 0.114289, "XGBoost": 0.119769, "SVR": 0.116892, "RandomForest": 0.121294,
    "GPR": 0.121048, "ElasticNet": 0.126343, "Lasso": 0.128450, "Ridge": 0.127526,
    "FeatureMLP": 0.120150, "PLSR": 0.131942,                          # I5_S2
}

ALL_MODELS = list(SEQ_MODEL_COL) + list(I5_MODEL_COL) + list(UNCHANGED_SOURCES)
N_BASE = len(ALL_MODELS)


def load_pool_df() -> pd.DataFrame:
    frames = []
    i15 = pd.read_csv(ROOT / I15_S5_PATH)
    for family, col in SEQ_MODEL_COL.items():
        sub = i15[i15["model"] == col].copy()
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
