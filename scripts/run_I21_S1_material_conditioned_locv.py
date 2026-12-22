#!/usr/bin/env python3
"""I21_S1: Material-Conditioned LOCV 학습 — 설계 옵션 1.

E2_S3(Case8 RCA)에서 "steel-only 학습 시 Case8 RMSE -4.82% 개선"을 확인했으나,
이 진단이 전체 15-case LOCV로 확장/재학습에 반영된 적은 없다. 이 실험은 그 확장:
매 fold마다 test case와 **동일 material**의 나머지 case로만 학습(다른 material은
완전히 제외).

  cast_iron(material=1): case 1,2,3,4,9,10,11,12 (8개)
  steel(material=2):      case 5,7,8,13,14,15,16 (7개, case6은 CASE_SCOPE 제외)

cast_iron 테스트 case → train 7 cast_iron cases (fold당 14→7, trade-off)
steel 테스트 case     → train 6 steel cases      (fold당 14→6, trade-off)

Leakage 안전: train pool을 material로 제한하는 것은 pre-registered 부분집합 규칙이지
자동탐색/HPO가 아님(feedback_locv_selection_bias_search_vs_manual 기준 무해). 모델
설정은 I8_S4 best FeatLSTM config(HPO는 풀링 학습 기준으로 이미 확정된 것 그대로 재사용,
material-conditioned 버전 전용 재탐색 없음) 그대로 사용 — I8 baseline(0.087941, 풀링
학습) 대비 비교가 목적.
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
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, build_raw_cases, preprocess, compute_sigma, obs_mask, SENSORS,
)
from _i8_hpo_runner import fit_predict_rnn_hpo  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

MODEL_TYPE = "FeatLSTM"
SEEDS = [0, 1, 2, 3, 4]
I8_BASELINE_RMSE = 0.087941
I8_S4_DIR = ROOT / "experiments/executions/class_I/I8/S4/2026-06-30_121525_best_confirm"

CAST_IRON = [1, 2, 3, 4, 9, 10, 11, 12]
STEEL     = [5, 7, 8, 13, 14, 15, 16]


def load_best_params() -> dict:
    data = json.loads((I8_S4_DIR / "logs" / "summary.json").read_text(encoding="utf-8"))
    return data["results"]["FeatLSTM"]["best_params"]


def material_train_ids(tc: int) -> list[int]:
    if tc in CAST_IRON:
        return [c for c in CAST_IRON if c != tc]
    return [c for c in STEEL if c != tc]


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I21" / "S1" / f"{ts}_material_conditioned_locv"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I21_S1: Material-Conditioned LOCV (FeatLSTM, I8_S4 best config) ===")
    log(f"cast_iron(n={len(CAST_IRON)}): {CAST_IRON}")
    log(f"steel(n={len(STEEL)}):      {STEEL}")

    best_params = load_best_params()
    noise_alpha = float(best_params.get("noise_alpha", 0.0))
    log(f"best_params(I8_S4 재사용, 재탐색 없음): {best_params}")

    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases  = build_raw_cases(signal_df, proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows: list[dict] = []
    fold_info = []
    t_total = time_mod.time()
    seed_rmses: list[float] = []

    for seed in SEEDS:
        fold_rmses: list[float] = []
        for tc in CASE_SCOPE:
            train_ids = material_train_ids(tc)
            train = {c: all_cases[c] for c in train_ids}
            sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = fit_predict_rnn_hpo(
                    train, all_cases[tc], MODEL_TYPE, sigma, device, seed,
                    hidden_size=int(best_params["hidden_size"]),
                    num_layers=int(best_params["num_layers"]),
                    dropout=float(best_params["dropout"]),
                    head_hidden=int(best_params["head_hidden"]),
                    lr=float(best_params["lr"]),
                    weight_decay=float(best_params["weight_decay"]),
                )

            runs = all_cases[tc]["runs"]
            collect(pred_rows, MODEL_TYPE, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(tc, runs)
            case_rmse = float("nan")
            if omask.sum() > 0:
                case_rmse = float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask])))
                fold_rmses.append(case_rmse)
            if seed == SEEDS[0]:
                fold_info.append({"case": tc, "material": "cast_iron" if tc in CAST_IRON else "steel",
                                  "n_train": len(train_ids), "train_ids": train_ids})

        seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
        seed_rmses.append(seed_rmse)
        log(f"  seed={seed}  RMSE={seed_rmse:.6f}")

    rmse_mean = float(np.mean(seed_rmses))
    rmse_std = float(np.std(seed_rmses))
    log(f"\n=== 전체 15-case RMSE (material-conditioned) ===")
    log(f"  Material-conditioned: {rmse_mean:.6f}±{rmse_std:.6f}")
    log(f"  I8 baseline(pooled):  {I8_BASELINE_RMSE:.6f}")
    log(f"  Delta: {rmse_mean - I8_BASELINE_RMSE:+.6f}  ({100.0*(rmse_mean-I8_BASELINE_RMSE)/I8_BASELINE_RMSE:+.2f}%)")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I21_S1: Material-Conditioned LOCV VB Trajectory (FeatLSTM)")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    pd.DataFrame(fold_info).to_csv(out_dir / "metrics" / "fold_info.csv", index=False)

    # material별 세분화 RMSE
    cast_metrics = locv_metrics_from_predictions(pred_df[pred_df["case"].isin(CAST_IRON)])
    steel_metrics = locv_metrics_from_predictions(pred_df[pred_df["case"].isin(STEEL)])
    log(f"\n  cast_iron subset RMSE: {cast_metrics['rmse_mean'].iloc[0]:.6f}")
    log(f"  steel subset RMSE:     {steel_metrics['rmse_mean'].iloc[0]:.6f}")

    summary = {
        "experiment": "I21_S1_material_conditioned_locv",
        "model": MODEL_TYPE, "best_params": best_params,
        "seeds": SEEDS,
        "rmse_mean": rmse_mean, "rmse_std": rmse_std, "seed_rmses": seed_rmses,
        "i8_baseline_rmse": I8_BASELINE_RMSE,
        "delta_vs_i8_baseline": rmse_mean - I8_BASELINE_RMSE,
        "cast_iron_rmse": float(cast_metrics["rmse_mean"].iloc[0]),
        "steel_rmse": float(steel_metrics["rmse_mean"].iloc[0]),
        "fold_info": fold_info,
        "total_elapsed_s": time_mod.time() - t_total,
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
