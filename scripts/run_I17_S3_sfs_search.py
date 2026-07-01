#!/usr/bin/env python3
"""I17_S3: Sequential Forward Selection(greedy)으로 48-dim pool에서 3~5개 feature subset 탐색.

GA는 폐기(사용자 지시). 다중공선성 필터(I17_S1 |r|>=0.95) 미적용 — 원본 48-dim pool
그대로 사용. Round 1(단일 feature 평가, 가장 노이즈 큰 단계)은 검증된 4종
(mean/rms/std/absmax x 4센서=16개)으로 제한해 시작점을 안정화. Round 2~5는 나머지
전체(신규 8종 포함)로 열어서 탐색.

모델/파이프라인은 I17_S2와 동일(I8 HPO-best FeatLSTM 아키텍처/하이퍼파라미터 고정,
raw-scale 노이즈 -> train-only 표준화 -> delta+meta). proxy 평가는 I8 HPO 관행과 동일
(seed=0, LOCV-15, 200 epoch). Round3/4/5 중 최저 proxy RMSE 조합을 5-seed로 최종 확인.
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
    CASE_SCOPE, META_FEATURES, NON_OBSERVED_RUNS, preprocess, obs_mask,
)
from run_I17_S2_reduced_pool_featlstm import S1_EXEC, build_reduced_cases, fit_predict  # noqa: E402
from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions,
    locv_metrics_excluding_case1, inference_timer,
)

MODEL_TYPE = "FeatLSTM"
PROXY_EPOCHS = 200
CONFIRM_SEEDS = [0, 1, 2, 3, 4]
BASELINE_I8_19DIM = 0.08794114775427342
NOISE_ALPHA = 0.2
TARGET_SIZES = (3, 4, 5)

BASE_STATS = ("mean", "rms", "std", "absmax")


def proxy_rmse(cols: list[str], feature_matrix: pd.DataFrame, proc_clean: pd.DataFrame,
               device: torch.device, seed: int = 0, epochs: int = PROXY_EPOCHS) -> float:
    input_dim = len(cols) + len(META_FEATURES)
    all_cases = build_reduced_cases(feature_matrix, cols, proc_clean)
    fold_rmses: list[float] = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred, _, _, _ = fit_predict(train, all_cases[tc], input_dim, NOISE_ALPHA, device, seed, epochs=epochs)
        runs = all_cases[tc]["runs"]
        omask = obs_mask(tc, runs)
        if omask.sum() == 0:
            continue
        fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
    return float(np.mean(fold_rmses)) if fold_rmses else float("nan")


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I17" / "S3" / f"{ts}_sfs_search"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I17_S3: Sequential Forward Selection (3~5-feature subset) ===")

    feature_matrix = pd.read_csv(S1_EXEC / "metrics" / "feature_matrix.csv")
    pool_cols = [c for c in feature_matrix.columns if c not in ("case", "run")]
    round1_pool = [c for c in pool_cols if c.split("_", 1)[1] in BASE_STATS]
    log(f"Full pool: {len(pool_cols)}-dim. Round1 restricted pool: {len(round1_pool)} ({round1_pool})")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    selected: list[str] = []
    remaining = list(pool_cols)
    history: list[dict] = []
    t_total = time_mod.time()

    for round_i in range(1, 6):
        candidates = round1_pool if round_i == 1 else remaining
        log(f"\n[Round {round_i}] {len(candidates)} candidates to evaluate")
        t_round = time_mod.time()
        best_feat, best_rmse = None, float("inf")
        round_results = []
        for i, feat in enumerate(candidates):
            trial = selected + [feat]
            r = proxy_rmse(trial, feature_matrix, proc_clean, device)
            round_results.append({"feature": feat, "rmse": r})
            if r < best_rmse:
                best_rmse, best_feat = r, feat
            if (i + 1) % 10 == 0 or (i + 1) == len(candidates):
                log(f"  [{i+1}/{len(candidates)}] ... current best={best_feat} rmse={best_rmse:.6f}")
        selected.append(best_feat)
        remaining = [c for c in pool_cols if c not in selected]
        elapsed_round = time_mod.time() - t_round
        log(f"  -> Round {round_i} winner: {best_feat}  subset={selected}  RMSE={best_rmse:.6f}  [{elapsed_round:.0f}s]")
        history.append({"round": round_i, "added": best_feat, "rmse": best_rmse,
                        "subset": selected.copy(), "all_candidates": round_results})
        (out / "logs" / f"round{round_i}_results.json").write_text(
            json.dumps(round_results, indent=2), encoding="utf-8")

    log(f"\nSFS trajectory total elapsed: {time_mod.time()-t_total:.0f}s")
    log("\n=== SFS trajectory summary ===")
    for h in history:
        log(f"  size={h['round']}  subset={h['subset']}  proxy_RMSE={h['rmse']:.6f}")

    candidates_35 = [h for h in history if h["round"] in TARGET_SIZES]
    best_h = min(candidates_35, key=lambda h: h["rmse"])
    log(f"\nBest among size {TARGET_SIZES}: size={best_h['round']} subset={best_h['subset']} "
        f"proxy_RMSE={best_h['rmse']:.6f}")

    # ── 5-seed 최종 확인 ──────────────────────────────────────────────────────
    log(f"\n[Confirm] 5-seed LOCV-15 for best subset: {best_h['subset']}")
    final_cols = best_h["subset"]
    input_dim = len(final_cols) + len(META_FEATURES)
    all_cases = build_reduced_cases(feature_matrix, final_cols, proc_clean)

    pred_rows: list[dict] = []
    seed_rmses: list[float] = []
    for seed in CONFIRM_SEEDS:
        fold_rmses = []
        for tc in CASE_SCOPE:
            train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred, _, _, _ = fit_predict(train, all_cases[tc], input_dim, NOISE_ALPHA, device, seed)
            runs = all_cases[tc]["runs"]
            collect(pred_rows, MODEL_TYPE, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(tc, runs)
            if omask.sum() == 0:
                continue
            fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
        seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
        seed_rmses.append(seed_rmse)
        log(f"  seed={seed}  RMSE={seed_rmse:.6f}")

    rmse_mean = float(np.mean(seed_rmses))
    rmse_std = float(np.std(seed_rmses))
    delta_i8 = rmse_mean - BASELINE_I8_19DIM
    log(f"\n[Final: {final_cols}] mean={rmse_mean:.6f} std={rmse_std:.6f} (Δ_I8_19dim={delta_i8:+.6f})")

    pred_df = save_predictions(pred_rows, out / "metrics")
    plot_case_trajectories(pred_df, out / "figures",
                           title=f"I17_S3: SFS best subset ({len(final_cols)}-dim) VB Trajectory")
    metrics_all = locv_metrics_from_predictions(pred_df)
    metrics_no1 = locv_metrics_excluding_case1(pred_df)
    metrics_all.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    metrics_no1.to_csv(out / "metrics" / "locv_metrics_case1_excluded.csv", index=False)
    log(f"  Case1 제외(14-case): RMSE={metrics_no1['rmse_mean'].iloc[0]:.6f} "
        f"R2={metrics_no1['r2_mean'].iloc[0]:.3f}")

    tc_ref = CASE_SCOPE[0]
    train_ref = {c: all_cases[c] for c in CASE_SCOPE if c != tc_ref}
    _, xt_ref, lt_ref, model_ref = fit_predict(train_ref, all_cases[tc_ref], input_dim, NOISE_ALPHA, device, 0, epochs=20)
    model_ref.eval()
    for _ in range(3):
        with torch.no_grad():
            model_ref(xt_ref, lt_ref)
    if device.type == "cuda":
        torch.cuda.synchronize()
    timing: dict = {}
    with inference_timer(timing, "inference_time_ms_total"):
        with torch.no_grad():
            for _ in range(20):
                model_ref(xt_ref, lt_ref)
        if device.type == "cuda":
            torch.cuda.synchronize()
    timing["inference_time_ms_per_call"] = timing["inference_time_ms_total"] / 20
    timing["inference_time_ms_per_run"] = timing["inference_time_ms_per_call"] / all_cases[tc_ref]["n_runs"]
    log(f"  Inference time: {timing['inference_time_ms_per_run']:.4f} ms/run")

    summary = {
        "experiment": "I17_S3_sfs_search",
        "round1_pool": round1_pool, "sfs_history": history,
        "best_subset": final_cols, "best_size": best_h["round"], "proxy_rmse": best_h["rmse"],
        "confirm_rmse_mean": rmse_mean, "confirm_rmse_std": rmse_std,
        "baseline_i8_19dim": BASELINE_I8_19DIM, "delta_i8_19dim": delta_i8,
        "seed_rmses": seed_rmses,
        "metrics_all_15case": metrics_all.to_dict("records")[0],
        "metrics_case1_excluded": metrics_no1.to_dict("records")[0],
        "inference_time": timing,
        "total_elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
