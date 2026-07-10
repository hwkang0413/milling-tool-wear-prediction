"""I16 13-model pool cache — leakage-free rebuild (2026-07-08, 사용자 지시).

Repr* 계열(ReprGRU/ReprLSTM/ReprTCN/WDCNN) 제외 정책 적용 + Run-sequential 3종은
transductive(test-case forward-pass) 버전이 아니라 **train-only(leakage-free)** 버전만
사용 — I15_S5(IMMD+MonoReg, test-case)가 여전히 개별적으로는 가장 낮은 RMSE지만 사용자가
"test-case는 안 된다, leakage-free해야 한다"고 명시적으로 배제.

RS 3종: I14_S5(MonoReg-only, train-only)가 leakage-free 4-arm(None/MonoReg/IMMD/Both,
전부 train-only) 중 매 모델 최선 또는 동률 최선(IMMD-trainonly/Both-trainonly는 결합
시 오히려 None보다 나쁨 — ledger.yaml dl-seq-hpo/I8_S5 참조).

RI 10종: I5_S2 noise-aug ablation에서 각 모델의 **전체 arm(Baseline 포함) 중 실제
최저 RMSE**를 재검증해서 선택(구 _i16_pool_cache_3stat_v2.py의 I5_MODEL_COL 선택 중
다수가 실제 최저가 아니었음 — 예: XGBoost가 NoiseAug_a20을 썼는데 실제로는 Baseline이
훨씬 낮음, ElasticNet/Lasso도 마찬가지로 noise가 오히려 해로운데 noise arm을 썼음. 이번
재구축에서 전부 CSV에서 직접 최솟값 재확인해 수정).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

I14_S5_PATH = "experiments/executions/class_I/I14/S5/2026-07-08_190315_monoreg_trainonly_3models_3stat/metrics/predictions.csv"
I5_S2_PATH = "experiments/executions/class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat/metrics/predictions.csv"

# RS 3종 — 전부 I14_S5(MonoReg-only, train-only)에서 조달 (collect_key가 모델명 그대로)
SEQ_MODEL_COL: dict[str, str] = {"FeatLSTM": "FeatLSTM", "FeatGRU": "FeatGRU", "FeatTCN": "FeatTCN"}

# RI 10종 — I5_S2에서 CSV 직접 확인한 실제 최저 RMSE arm (2026-07-08 재검증)
I5_MODEL_COL: dict[str, str] = {
    "Ridge": "Ridge::NoiseAug_a15",
    "RandomForest": "RandomForest::NoiseAug_a15",
    "XGBoost": "XGBoost::Baseline",
    "SVR": "SVR::NoiseAug_a15",
    "Lasso": "Lasso::Baseline",
    "ElasticNet": "ElasticNet::Baseline",
    "PLSR": "PLSR::NoiseAug_a20",
    "GPR": "GPR::NoiseAug_a30",
    "FeatureMLP": "FeatureMLP::NoiseAug_a25",
    "BNN": "BNN::NoiseAug_a30",
}

FAMILY_RMSE: dict[str, float] = {
    "FeatLSTM": 0.086718, "FeatGRU": 0.088863, "FeatTCN": 0.101110,   # I14_S5, train-only
    "Ridge": 0.126752, "RandomForest": 0.121104, "XGBoost": 0.114674, "SVR": 0.115642,
    "Lasso": 0.126054, "ElasticNet": 0.121621, "PLSR": 0.131409, "GPR": 0.117352,
    "FeatureMLP": 0.120024, "BNN": 0.114202,                          # I5_S2, re-verified minima
}

ALL_MODELS = list(SEQ_MODEL_COL) + list(I5_MODEL_COL)
N_BASE = len(ALL_MODELS)


def load_pool_df() -> pd.DataFrame:
    frames = []
    i14 = pd.read_csv(ROOT / I14_S5_PATH)
    for family, col in SEQ_MODEL_COL.items():
        sub = i14[i14["model"] == col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    i5 = pd.read_csv(ROOT / I5_S2_PATH)
    for family, col in I5_MODEL_COL.items():
        sub = i5[i5["model"] == col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    return pd.concat(frames, ignore_index=True)
