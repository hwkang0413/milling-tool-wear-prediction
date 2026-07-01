"""모델 이름 분류 공통 모듈 — leaderboard의 `model` 컬럼을 (family, variant, is_ensemble)로
분해한다. `model` 문자열의 의미 체계가 실험마다 다르다:

  1. 순수 계열명            "FeatLSTM", "Ridge"
  2. 계열::변형             "FeatLSTM::NoiseAug_a15", "FeatGRU::Exclude_exit"
  3. 앙상블 arm 식별자      "prior_A", "kl_1.0", "S3_Both_I8/prior_A"(여러 모델의 조합 — 단일
                            계열이 없음)
  4. 계열명이 아예 없는 것  "Delta+Meta"(I1), "N=all"(E1), "GRU_ordered"(B4) — 실제로는 특정
                            아키텍처(대부분 FeatGRU)에 대한 ablation이지만 문자열만으로는
                            알 수 없음 → ledger.yaml의 `family_override`로 명시.

FAMILIES는 scripts/plot_all_models_best_overlay.py와 공유(중복 정의 금지).
"""
from __future__ import annotations

FAMILIES = [
    "FeatureMLP", "FeatLSTM", "FeatGRU", "FeatTCN", "BNN",
    "CarryForward", "RandomForest", "XGBoost", "Ridge", "Lasso",
    "ElasticNet", "PLSR", "GPR", "SVR",
    "WDCNN", "ReprGRU", "ReprLSTM", "ReprTCN",
]
_FAMILIES_BY_LEN = sorted(FAMILIES, key=len, reverse=True)

ENSEMBLE = "Ensemble"


def family_of(model: str) -> str | None:
    """model 문자열에서 알려진 계열 접두어를 찾는다(가장 긴 것부터 매칭). 못 찾으면 None."""
    for f in _FAMILIES_BY_LEN:
        if model.startswith(f):
            return f
    return None


def split_model(model: str, *, is_ensemble: bool = False, family_override: str | None = None) -> tuple[str, str]:
    """model 문자열 → (model_family, model_variant).

    우선순위: is_ensemble(ledger `kind: ensemble`) > family_override(ledger 수동 태깅)
    > 접두어 자동 매칭 > 매칭 실패 시 family="Unknown".
    """
    if is_ensemble:
        return ENSEMBLE, model
    if family_override:
        # family_override 대상 모델 문자열(예: "Delta+Meta", "N=all", "GRU_ordered")은
        # family 접두어를 포함하지 않음 — 문자열 전체가 이미 variant 설명이다.
        return family_override, model

    fam = family_of(model)
    if fam is None:
        return "Unknown", model
    variant = model[len(fam):].lstrip(":_") or "Baseline"
    return fam, variant
