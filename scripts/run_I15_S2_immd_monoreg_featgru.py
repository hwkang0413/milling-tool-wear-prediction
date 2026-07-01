#!/usr/bin/env python3
"""I15_S2: FeatGRU + IMMD(I13) + MonoReg(I14) 결합, 3-way DWA로 자동 가중.

I8 HPO-best FeatGRU 구조/하이퍼파라미터 고정. I13의 실패 원인(고정 λc 스케줄)을
DWA로 해결한 채 IMMD를 재검증하고, I14의 monotonicity 정규화를 동시에 적용.
Case1 fold는 mono만 비활성화(IMMD는 유지).
LOCV-15, 5-seed. baseline = I8_S4 FeatGRU 5-seed RMSE=0.088087.
산출물 정책: predictions.csv + case별 vb_trajectories.
"""
from __future__ import annotations

import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS,
    build_raw_cases, preprocess, compute_sigma, obs_mask,
)
from _i15_immd_monoreg_runner import (  # noqa: E402
    fit_predict_rnn_immd_mono, DWA_TAU,
)
from _i13_immd_runner import IMMD_GAMMA  # noqa: E402
from _i14_monoreg_runner import MONO_MARGIN, MONO_TAU_D, MONO_EXCLUDED_CASES  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
MODEL_TYPE = "FeatGRU"
BASELINE_I8_RMSE = 0.08808652649449417  # I8_S4 5-seed mean
I14_RMSE = 0.08268647275897192  # I14_S2 (MonoReg only) 5-seed mean — current overall best

BEST_PARAMS = dict(
    hidden_size=128, num_layers=2, dropout=0.10250332782519057, head_hidden=32,
    lr=0.0010802651928861684, weight_decay=1.584086778692536e-05, noise_alpha=0.25,
)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I15" / "S2" / f"{ts}_immd_monoreg_featgru"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I15_S2: FeatGRU + IMMD + MonoReg (3-way DWA) ===")
    log(f"immd_gamma={IMMD_GAMMA} mono_margin={MONO_MARGIN} mono_tau_d={MONO_TAU_D} "
        f"dwa_tau={DWA_TAU} excluded_cases(mono only)={MONO_EXCLUDED_CASES}")
    log(f"Base params (I8 HPO-best): {BEST_PARAMS}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    noise_alpha = float(BEST_PARAMS["noise_alpha"])
    pred_rows: list[dict] = []
    seed_rmses: list[float] = []
    t_total = time_mod.time()

    for seed in SEEDS:
        fold_rmses: list[float] = []
        for tc in CASE_SCOPE:
            if tc not in all_cases:
                continue
            train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
            sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = fit_predict_rnn_immd_mono(
                    train, all_cases[tc], tc, MODEL_TYPE, sigma, device, seed,
                    hidden_size=int(BEST_PARAMS["hidden_size"]),
                    num_layers=int(BEST_PARAMS["num_layers"]),
                    dropout=float(BEST_PARAMS["dropout"]),
                    head_hidden=int(BEST_PARAMS["head_hidden"]),
                    lr=float(BEST_PARAMS["lr"]),
                    weight_decay=float(BEST_PARAMS["weight_decay"]),
                )

            runs = all_cases[tc]["runs"]
            collect(pred_rows, MODEL_TYPE, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(tc, runs)
            if omask.sum() == 0:
                continue
            from sklearn.metrics import mean_squared_error
            fold_rmses.append(float(np.sqrt(mean_squared_error(
                all_cases[tc]["vb"][omask], pred[omask]))))

        seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
        seed_rmses.append(seed_rmse)
        log(f"  seed={seed}  RMSE={seed_rmse:.6f}")

    elapsed = time_mod.time() - t_total
    rmse_mean = float(np.mean(seed_rmses))
    rmse_std = float(np.std(seed_rmses))
    delta_i8 = rmse_mean - BASELINE_I8_RMSE
    delta_i14 = rmse_mean - I14_RMSE
    log(f"\n[{MODEL_TYPE}+IMMD+MonoReg] mean={rmse_mean:.6f} std={rmse_std:.6f} "
        f"(Δ_I8={delta_i8:+.6f}, Δ_I14={delta_i14:+.6f}) [{elapsed:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="I15_S2: FeatGRU+IMMD+MonoReg VB Trajectory (5-seed)")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    summary = {
        "experiment": "I15_S2_immd_monoreg_featgru",
        "model": MODEL_TYPE,
        "seeds": SEEDS,
        "best_params": BEST_PARAMS,
        "immd_gamma": IMMD_GAMMA,
        "mono_hparams": {"margin": MONO_MARGIN, "tau_d": MONO_TAU_D, "dwa_tau": DWA_TAU,
                         "excluded_cases": sorted(MONO_EXCLUDED_CASES)},
        "baseline_i8_rmse": BASELINE_I8_RMSE,
        "i14_monoreg_only_rmse": I14_RMSE,
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
        "delta_i8": delta_i8,
        "delta_i14": delta_i14,
        "seed_rmses": seed_rmses,
        "elapsed_s": elapsed,
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
