#!/usr/bin/env python3
"""I15_S3: FeatLSTM + IMMD + MonoReg, Case1 예외 없는 "정직한" 재평가.

I15_S1은 mono 항을 I14와 동일하게 Case1에서 비활성화(MONO_EXCLUDED_CASES={1})했는데,
이 규칙 자체가 Case1이 비단조라는 사실(과거 오라클 분석에서 held-out 예측을 보고 확인)로
정해진 것이라 procedural leakage다 — 실전에서는 어떤 held-out case가 비단조인지 미리 알
방법이 없다. 이 스크립트는 그 예외를 없애고 모든 case에 동일하게 mono를 적용해 leakage
없는 수치를 구한다. 그 외 설정(IMMD, DWA, HPO-best 파라미터)은 I15_S1과 동일.

LOCV-15, 5-seed. baseline = I8_S4 0.087941 / I15_S1(Case1 제외, look-ahead) 0.084000.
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
from _i14_monoreg_runner import MONO_MARGIN, MONO_TAU_D  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
MODEL_TYPE = "FeatLSTM"
BASELINE_I8_RMSE = 0.08794114775427342  # I8_S4 5-seed mean
I15_S1_LOOKAHEAD_RMSE = 0.08399985  # I15_S1 (Case1 제외, look-ahead bias — 참고용, 공식 수치 아님)
EXCLUDED_CASES: set[int] = set()  # honest: 어떤 case도 예외 없음

BEST_PARAMS = dict(
    hidden_size=64, num_layers=4, dropout=0.19817977374853749, head_hidden=128,
    lr=0.003310704753633179, weight_decay=0.0005849744274292497, noise_alpha=0.2,
)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I15" / "S3" / f"{ts}_immd_monoreg_featlstm_honest"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I15_S3: FeatLSTM + IMMD + MonoReg (honest, no case exclusion) ===")
    log(f"immd_gamma={IMMD_GAMMA} mono_margin={MONO_MARGIN} mono_tau_d={MONO_TAU_D} "
        f"dwa_tau={DWA_TAU} excluded_cases={EXCLUDED_CASES} (S1 used {{1}}, look-ahead)")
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
                    excluded_cases=EXCLUDED_CASES,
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
    delta_lookahead = rmse_mean - I15_S1_LOOKAHEAD_RMSE
    log(f"\n[{MODEL_TYPE}+IMMD+MonoReg(honest)] mean={rmse_mean:.6f} std={rmse_std:.6f} "
        f"(Δ_I8={delta_i8:+.6f}, Δ_vs_S1_lookahead={delta_lookahead:+.6f}) [{elapsed:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I15_S3: FeatLSTM+IMMD+MonoReg (honest) VB Trajectory (5-seed)")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    summary = {
        "experiment": "I15_S3_immd_monoreg_featlstm_honest",
        "model": MODEL_TYPE,
        "seeds": SEEDS,
        "best_params": BEST_PARAMS,
        "immd_gamma": IMMD_GAMMA,
        "mono_hparams": {"margin": MONO_MARGIN, "tau_d": MONO_TAU_D, "dwa_tau": DWA_TAU,
                         "excluded_cases": sorted(EXCLUDED_CASES)},
        "baseline_i8_rmse": BASELINE_I8_RMSE,
        "i15_s1_lookahead_rmse": I15_S1_LOOKAHEAD_RMSE,
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
        "delta_i8": delta_i8,
        "delta_vs_s1_lookahead": delta_lookahead,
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
