#!/usr/bin/env python3
"""B5 base prediction cache 사전 계산.

B5_S2/S5 등 GatingNet 계열 실험이 공통으로 필요로 하는 nested-LOOCV base 예측을
한 번 계산해 디스크에 저장한다. 이후 실험은 이 캐시를 읽어 base 재학습 없이 즉시 실행.

캐시 경로: experiments/executions/B5/.cache/base_pred_cache.pkl
내용: dict[(seed, tc)] = (oof_train, test_pred)
  oof_train : {model_name: {(case, run): float}}  — 14 OOF cases 예측
  test_pred : {model_name: {run: float}}            — held-out tc 예측

실행: python scripts/run_B5_precompute_base_cache.py   (~44분, 한 번만)
"""
from __future__ import annotations

import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_B6_S1_inverse_disagreement_sequence_weighted_ensemble as s1  # noqa: E402

CACHE_DIR  = ROOT / "experiments/executions/B5/.cache"
CACHE_PATH = CACHE_DIR / "base_pred_cache.pkl"

CASE_SCOPE = s1.CASE_SCOPE
SENSORS    = s1.SENSORS
SEEDS      = s1.SEEDS


def main() -> None:
    if CACHE_PATH.exists():
        print(f"Cache already exists: {CACHE_PATH}"); return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{datetime.now():%H:%M:%S}] Building base prediction cache...")
    print(f"  seeds={SEEDS}  cases={CASE_SCOPE}")

    import pandas as pd
    import torch

    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = s1.preprocess(process_df)
    full_cache, first_run = s1.build_full_raw_cache(signal_df, proc_clean)
    seq_cases, seq_input_dim = s1.build_sequences(full_cache, first_run, proc_clean)
    ml_feat_dfs = {m: s1.build_feat_df_for_mask(full_cache, first_run, proc_clean,
                                                  s1.label_to_mask(s1.ML_OWN_BEST[m]))
                   for m in s1.ML_MODELS}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device={device}")

    cache: dict = {}
    total = len(SEEDS) * len(CASE_SCOPE)
    done  = 0
    t0    = time.time()

    for seed in SEEDS:
        for tc in CASE_SCOPE:
            if tc not in seq_cases:
                done += 1; continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                oof_train, test_pred = s1.base_predictions_for_fold(
                    tc, seq_cases, seq_input_dim, ml_feat_dfs, device, seed)
            cache[(seed, tc)] = (oof_train, test_pred)
            done += 1
            elapsed = time.time() - t0
            eta = elapsed / done * (total - done)
            print(f"  [{done:>3}/{total}] seed={seed} tc={tc:>2}  "
                  f"elapsed={elapsed/60:.1f}min  ETA={eta/60:.1f}min", flush=True)

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = time.time() - t0
    print(f"\nSaved {len(cache)} entries → {CACHE_PATH}  [{elapsed/60:.1f}min]")


if __name__ == "__main__":
    main()
