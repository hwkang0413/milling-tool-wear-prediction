#!/usr/bin/env python3
"""I8_S2: HPO — FeatGRU architecture + noise_α (Optuna TPE, 50 trials, seed=0 proxy).

S1과 동일 탐색 공간, cell=GRU만 상이.
기준: B1 0.103496 / I5 NoiseAug_a25 0.089495 · 목표 < 0.085
"""
from __future__ import annotations

import json
import sys
import time as time_mod
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, SENSORS, META_FEATURES,
    build_raw_cases, preprocess,
)
from _i8_hpo_runner import run_hpo  # noqa: E402

MODEL_TYPE = "FeatGRU"
N_TRIALS   = 50


def main() -> None:
    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I8" / "S2" / f"{ts}_hpo_featgru"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I8_S2: HPO — FeatGRU ===")
    log(f"n_trials={N_TRIALS}, proxy=seed-0 LOCV-15 observed-VB RMSE")

    log("Loading data…")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases  = build_raw_cases(signal_df, proc_clean)
    log(f"Cases loaded: {sorted(all_cases)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    study_db = out_dir / "study.db"
    t0 = time_mod.time()
    result = run_hpo(MODEL_TYPE, all_cases, device, N_TRIALS, study_db, log)
    elapsed = time_mod.time() - t0

    log(f"\nDone in {elapsed:.0f}s")
    log(f"Best RMSE : {result['best_value']:.6f}")
    log(f"Best params: {result['best_params']}")

    summary = {
        "experiment": "I8_S2_hpo_featgru",
        "model": MODEL_TYPE,
        "n_trials": N_TRIALS,
        "proxy": "LOCV-15 seed=0",
        "best_value": result["best_value"],
        "best_params": result["best_params"],
        "best_trial": result["best_trial"],
        "elapsed_s": elapsed,
        "study_db": str(study_db),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)
    print(f"BEST_RMSE={result['best_value']:.6f}", flush=True)
    print(f"BEST_PARAMS={json.dumps(result['best_params'])}", flush=True)


if __name__ == "__main__":
    main()
