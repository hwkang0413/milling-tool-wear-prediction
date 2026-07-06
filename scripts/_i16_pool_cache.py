"""I16 16-model pool 예측 캐시 — 서로 다른 실험(I3/I5/I8/I14/I15)의 predictions.csv를
표준 스키마(model, seed, case, run, vb_true, vb_pred, observed)로 통합한다.

CarryForward 제외, 각 모델의 정직한(honest, non-look-ahead, 4-stat 정책) all-time best
구성 사용 — scripts/plot_all_models_best_overlay.py의 best_per_family.csv와 동일 소스.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

POOL_SOURCES: dict[str, tuple[str, str]] = {
    "FeatLSTM": ("experiments/executions/class_I/I15/S3/2026-07-01_105942_immd_monoreg_featlstm_honest/metrics/predictions.csv", "FeatLSTM"),
    "FeatGRU": ("experiments/executions/class_I/I14/S3/2026-07-01_105107_monoreg_featgru_case1_included/metrics/predictions.csv", "FeatGRU"),
    "FeatTCN": ("experiments/executions/class_I/I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv", "FeatTCN"),
    "ReprGRU": ("experiments/executions/class_I/I3/S2/2026-06-24_100441_repr_gru_forecast_pretrain/metrics/predictions.csv", "ReprGRU_pretrained"),
    "ReprLSTM": ("experiments/executions/class_I/I3/S6/2026-06-24_121936_repr_lstm_forecast_pretrain/metrics/predictions.csv", "ReprLSTM_pretrained"),
    "WDCNN": ("experiments/executions/class_I/I3/S8/2026-06-26_170619_wdcnn_vb_pretrain/metrics/predictions.csv", "WDCNN_GRU_scratch"),
    "BNN": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "BNN::NoiseAug_a25"),
    "XGBoost": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "XGBoost::NoiseAug_a20"),
    "SVR": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "SVR::Baseline"),
    "RandomForest": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "RandomForest::NoiseAug_a10"),
    "GPR": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "GPR::NoiseAug_a10"),
    "ElasticNet": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "ElasticNet::NoiseAug_a25"),
    "Lasso": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "Lasso::NoiseAug_a30"),
    "Ridge": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "Ridge::NoiseAug_a25"),
    "FeatureMLP": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "FeatureMLP::NoiseAug_a20"),
    "PLSR": ("experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "PLSR::NoiseAug_a30"),
}

ALL_MODELS = list(POOL_SOURCES.keys())
N_BASE = len(ALL_MODELS)

# all-time best RMSE per family (scripts/plot_all_models_best_overlay.py 산출, honest 기준)
FAMILY_RMSE: dict[str, float] = {
    "FeatLSTM": 0.084666, "FeatGRU": 0.085404, "ReprGRU": 0.099082, "FeatTCN": 0.102023,
    "ReprLSTM": 0.105428, "WDCNN": 0.108735, "BNN": 0.112254, "XGBoost": 0.113932,
    "SVR": 0.117887, "RandomForest": 0.118689, "GPR": 0.118872, "ElasticNet": 0.119995,
    "Lasso": 0.120053, "Ridge": 0.124368, "FeatureMLP": 0.125037, "PLSR": 0.128167,
}


def load_pool_df() -> pd.DataFrame:
    frames = []
    for family, (relpath, model_col) in POOL_SOURCES.items():
        df = pd.read_csv(ROOT / relpath)
        sub = df[df["model"] == model_col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    return pd.concat(frames, ignore_index=True)
