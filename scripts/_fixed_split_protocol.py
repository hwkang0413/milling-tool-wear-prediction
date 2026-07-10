"""Shared fixed train/test split protocol for NASA milling — used by two external
papers this project benchmarks against (both use the identical split):

  - benchmark2026 (docs/papers/2026_A_Reproducible_Benchmark_for_Tool_Wear_Prediction_...)
    "the two most recent cases from each material type"
  - cumdesc2023 (docs/papers/2023_A cumulative descriptor enhanced ensemble...)
    same 4 held-out cases, explicitly listed

Both hold out cases {11, 12, 15, 16} as test, train on the rest of CASE_SCOPE.
This is NOT this project's own LOCV-15 protocol (single split, not 15 folds) — kept
separate and clearly labeled wherever used, so results are never confused with our
own leaderboard's LOCV-15 numbers.
"""
from __future__ import annotations

FIXED_SPLIT_TEST_CASES = [11, 12, 15, 16]


def fixed_split_train_cases(case_scope: list[int]) -> list[int]:
    return [c for c in case_scope if c not in FIXED_SPLIT_TEST_CASES]
