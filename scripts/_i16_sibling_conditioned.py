"""I16_S9_T1/T2 공유 모듈 — Sibling-Conditioned(조건별) Prior.

NASA 15-case(scope)는 (DOC,feed,material) 조합마다 정확히 2개 replicate case를 갖는다
(Case15만 sibling=Case6이 CASE_SCOPE 밖이라 예외). 이 모듈은:
  1. sibling pair map(고정, 라벨과 무관 — DOC/feed/material만으로 결정되므로 A9 위반 아님)
  2. CASE_SCOPE_PAIRED(14-case, Case15 제외) — LOCV-14
  3. prior 계산 3종: global-nested(B0b, S9와 동일 방식이나 14-case scope), sibling-only(T1),
     shrinkage blend(T2)
을 제공한다. per-case RMSE 테이블은 I16_S9의 per_case_rmse_table()을 그대로 재사용(재계산 불필요).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# (DOC, feed, material) 조합별 sibling pair — datasets/nasa/process_info.csv에서 직접 확인
# (0.75,0.25,1):[3,11] (0.75,0.25,2):[7,13] (0.75,0.5,1):[2,12] (0.75,0.5,2):[8,14]
# (1.5,0.25,1):[4,10]  (1.5,0.5,1):[1,9]    (1.5,0.5,2):[5,16]  (1.5,0.25,2):[15](짝없음, 제외)
SIBLING_MAP: dict[int, int] = {
    1: 9, 9: 1, 2: 12, 12: 2, 3: 11, 11: 3, 4: 10, 10: 4,
    5: 16, 16: 5, 7: 13, 13: 7, 8: 14, 14: 8,
}
CASE_SCOPE_PAIRED = sorted(SIBLING_MAP.keys())  # 14 cases, Case15 제외


def compute_prior_global_nested(rmse_table: pd.DataFrame, exclude_case: int, tau: float,
                                 all_models: list[str]) -> np.ndarray:
    """B0b — I16_S9와 동일한 leave-one-case-out 평균(단 14-case scope 내에서만)."""
    excl = rmse_table.loc[rmse_table.index != exclude_case, all_models].mean(axis=0)
    rmse = excl.to_numpy()
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def compute_prior_sibling(rmse_table: pd.DataFrame, tc: int, tau: float,
                           all_models: list[str]) -> np.ndarray:
    """T1 — sibling(tc) 단 1개 case의 per-model RMSE만으로 prior 계산."""
    sib = SIBLING_MAP[tc]
    rmse = rmse_table.loc[sib, all_models].to_numpy()
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def compute_prior_blend(rmse_table: pd.DataFrame, tc: int, tau: float, alpha: float,
                         all_models: list[str]) -> np.ndarray:
    """T2 — global-nested(다른 12-case 평균)과 sibling-only를 alpha로 선형 결합.
    alpha=0 -> 순수 global-nested(B0b와 동일), alpha=1 -> 순수 sibling-only(T1과 동일).
    """
    sib = SIBLING_MAP[tc]
    other12 = [c for c in CASE_SCOPE_PAIRED if c != tc and c != sib]
    rmse_global = rmse_table.loc[other12, all_models].mean(axis=0).to_numpy()
    rmse_sib = rmse_table.loc[sib, all_models].to_numpy()
    rmse = (1.0 - alpha) * rmse_global + alpha * rmse_sib
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()
