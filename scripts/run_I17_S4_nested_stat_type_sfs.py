#!/usr/bin/env python3
"""I17_S4: Nested LOCV Sequential Forward Selection — stat type(3~5개), 4센서 동일 적용.

I17_S3에서 발견된 selection leakage(feature 탐색에 outer 15-case 전체 성능을 fitness로
써서, 그 같은 15-case로 최종 성능을 보고 — Ambroise & McLachlan 2002류의 selection bias)를
막기 위해 **nested LOCV**로 재설계:

  outer LOCV-15: 각 case를 outer test로 지정
    -> inner SFS: 나머지 14개 case만으로 inner LOCV-14를 돌려 stat set 선택
       (outer test case는 inner 탐색 과정에 전혀 관여하지 않음)
    -> 그렇게 뽑힌(폴드마다 다를 수 있는) stat set으로 14개 case 전체 학습 -> outer test 예측

폴드마다 다른 stat set이 선택되는 것은 nested CV의 정상적인 특성(오히려 그게 leakage 없다는
증거). 보고되는 RMSE는 "이 SFS 절차 자체가 새로운 case에 얼마나 일반화되는지"의 정직한 추정치.

추가로, 실제 "배포용" 최종 stat set은 15-case 전체로 SFS를 한 번 더 돌려 별도로 산출하되,
그 set의 LOCV-15 성능을 다시 주장하지 않음(그러면 leakage 재발) — nested RMSE만이 공식
기대 성능 수치.

비용: outer 15-fold x inner SFS(42회 평가, 14-fold) ~= 15 x 42 x ~22s ~= 4시간.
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
from run_I17_S1_feature_pool_correlation import STAT_NAMES, SENSOR_ABBR  # noqa: E402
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
ALL_STAT_TYPES = list(STAT_NAMES)
SENSOR_ORDER = list(SENSOR_ABBR.values())


def cols_for_stats(stat_types: list[str]) -> list[str]:
    return [f"{s}_{stat}" for stat in stat_types for s in SENSOR_ORDER]


def inner_proxy_rmse(stat_types: list[str], inner_case_ids: list[int],
                     feature_matrix: pd.DataFrame, proc_clean: pd.DataFrame,
                     device: torch.device, seed: int = 0, epochs: int = PROXY_EPOCHS) -> float:
    """inner_case_ids(outer test case 제외한 14개)만으로 inner LOCV 수행."""
    cols = cols_for_stats(stat_types)
    input_dim = len(cols) + len(META_FEATURES)
    all_cases = build_reduced_cases(feature_matrix, cols, proc_clean)
    fold_rmses: list[float] = []
    for tc in inner_case_ids:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in inner_case_ids if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred, _, _, _ = fit_predict(train, all_cases[tc], input_dim, NOISE_ALPHA, device, seed, epochs=epochs)
        runs = all_cases[tc]["runs"]
        omask = obs_mask(tc, runs)
        if omask.sum() == 0:
            continue
        fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
    return float(np.mean(fold_rmses)) if fold_rmses else float("nan")


def run_sfs(inner_case_ids: list[int], feature_matrix: pd.DataFrame, proc_clean: pd.DataFrame,
           device: torch.device, log) -> tuple[list[str], list[dict]]:
    """SFS 5-round 실행, inner_case_ids만으로 fitness 계산. best 3~5-size stat set 반환."""
    round1_pool = [s for s in ALL_STAT_TYPES if s in BASE_STATS]
    selected: list[str] = []
    remaining = list(ALL_STAT_TYPES)
    history: list[dict] = []

    for round_i in range(1, 6):
        candidates = round1_pool if round_i == 1 else remaining
        best_stat, best_rmse = None, float("inf")
        for stat in candidates:
            trial = selected + [stat]
            r = inner_proxy_rmse(trial, inner_case_ids, feature_matrix, proc_clean, device)
            if r < best_rmse:
                best_rmse, best_stat = r, stat
        selected.append(best_stat)
        remaining = [s for s in ALL_STAT_TYPES if s not in selected]
        history.append({"round": round_i, "added": best_stat, "rmse": best_rmse,
                        "stat_set": selected.copy()})
        log(f"    round{round_i}: winner={best_stat}  stat_set={selected}  inner_RMSE={best_rmse:.6f}")

    candidates_35 = [h for h in history if h["round"] in TARGET_SIZES]
    best_h = min(candidates_35, key=lambda h: h["rmse"])
    return best_h["stat_set"], history


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I17" / "S4" / f"{ts}_nested_stat_type_sfs"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I17_S4: Nested LOCV Stat-type SFS (outer 15-fold x inner 14-fold SFS) ===")
    log(f"All stat types (12): {ALL_STAT_TYPES}")

    feature_matrix = pd.read_csv(S1_EXEC / "metrics" / "feature_matrix.csv")
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows: list[dict] = []
    outer_fold_stat_sets: dict[int, list[str]] = {}
    outer_fold_history: dict[int, list[dict]] = {}
    outer_fold_rmse: dict[int, float] = {}
    t_total = time_mod.time()

    for outer_tc in CASE_SCOPE:
        t_outer = time_mod.time()
        inner_case_ids = [c for c in CASE_SCOPE if c != outer_tc]
        log(f"\n[Outer fold: test case={outer_tc}] inner SFS over {len(inner_case_ids)} cases {inner_case_ids}")
        stat_set, history = run_sfs(inner_case_ids, feature_matrix, proc_clean, device, log)
        outer_fold_stat_sets[outer_tc] = stat_set
        outer_fold_history[outer_tc] = history
        elapsed_outer_sfs = time_mod.time() - t_outer
        log(f"  -> selected stat_set for outer test case {outer_tc}: {stat_set}  [{elapsed_outer_sfs:.0f}s]")

        final_cols = cols_for_stats(stat_set)
        input_dim = len(final_cols) + len(META_FEATURES)
        all_cases = build_reduced_cases(feature_matrix, final_cols, proc_clean)
        train = {c: all_cases[c] for c in inner_case_ids if c in all_cases}

        fold_seed_rmses = []
        for seed in CONFIRM_SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred, _, _, _ = fit_predict(train, all_cases[outer_tc], input_dim, NOISE_ALPHA, device, seed)
            runs = all_cases[outer_tc]["runs"]
            collect(pred_rows, MODEL_TYPE, seed, outer_tc, runs, all_cases[outer_tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(outer_tc, runs)
            if omask.sum() > 0:
                fold_seed_rmses.append(float(np.sqrt(mean_squared_error(
                    all_cases[outer_tc]["vb"][omask], pred[omask]))))
        outer_fold_rmse[outer_tc] = float(np.mean(fold_seed_rmses)) if fold_seed_rmses else float("nan")
        log(f"  -> outer test case {outer_tc} confirmed RMSE (5-seed mean): {outer_fold_rmse[outer_tc]:.6f}  "
            f"[total {time_mod.time()-t_outer:.0f}s]")

        # 중간 체크포인트 저장(장시간 실행 중 중단 대비)
        (out / "logs" / "checkpoint.json").write_text(json.dumps({
            "completed_outer_folds": list(outer_fold_rmse.keys()),
            "outer_fold_stat_sets": outer_fold_stat_sets,
            "outer_fold_rmse": outer_fold_rmse,
        }, indent=2, default=str), encoding="utf-8")
        (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    nested_rmse_mean = float(np.mean(list(outer_fold_rmse.values())))
    nested_rmse_std = float(np.std(list(outer_fold_rmse.values())))
    delta_i8 = nested_rmse_mean - BASELINE_I8_19DIM
    log(f"\n=== Nested LOCV result ===")
    log(f"Per-outer-fold RMSE: {outer_fold_rmse}")
    log(f"Per-outer-fold selected stat sets: {outer_fold_stat_sets}")
    log(f"Nested RMSE (honest estimate): mean={nested_rmse_mean:.6f} std={nested_rmse_std:.6f} "
        f"(Δ_I8_19dim={delta_i8:+.6f})  [total {time_mod.time()-t_total:.0f}s]")

    pred_df = save_predictions(pred_rows, out / "metrics")
    plot_case_trajectories(pred_df, out / "figures",
                           title="I17_S4: Nested LOCV Stat-type SFS VB Trajectory")
    metrics_all = locv_metrics_from_predictions(pred_df)
    metrics_no1 = locv_metrics_excluding_case1(pred_df)
    metrics_all.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    metrics_no1.to_csv(out / "metrics" / "locv_metrics_case1_excluded.csv", index=False)
    log(f"  Case1 제외(14-case): RMSE={metrics_no1['rmse_mean'].iloc[0]:.6f} "
        f"R2={metrics_no1['r2_mean'].iloc[0]:.3f}")

    # ── 배포용 "production" stat set: 15-case 전체로 SFS 한번 더(별도 산출, RMSE 재주장 안 함) ──
    log("\n[Production stat set] Running SFS once more using all 15 cases (for deployment reference only)")
    prod_stat_set, prod_history = run_sfs(CASE_SCOPE, feature_matrix, proc_clean, device, log)
    log(f"  Production stat set (all-15-case SFS, NOT to be reported as an unbiased RMSE): {prod_stat_set}")

    tc_ref = CASE_SCOPE[0]
    ref_cols = cols_for_stats(outer_fold_stat_sets[tc_ref])
    ref_dim = len(ref_cols) + len(META_FEATURES)
    ref_cases = build_reduced_cases(feature_matrix, ref_cols, proc_clean)
    train_ref = {c: ref_cases[c] for c in CASE_SCOPE if c != tc_ref}
    _, xt_ref, lt_ref, model_ref = fit_predict(train_ref, ref_cases[tc_ref], ref_dim, NOISE_ALPHA, device, 0, epochs=20)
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
    timing["inference_time_ms_per_run"] = timing["inference_time_ms_per_call"] / ref_cases[tc_ref]["n_runs"]
    log(f"  Inference time (reference fold={tc_ref}): {timing['inference_time_ms_per_run']:.4f} ms/run")

    summary = {
        "experiment": "I17_S4_nested_stat_type_sfs",
        "all_stat_types": ALL_STAT_TYPES,
        "outer_fold_stat_sets": outer_fold_stat_sets,
        "outer_fold_history": outer_fold_history,
        "outer_fold_rmse": outer_fold_rmse,
        "nested_rmse_mean": nested_rmse_mean, "nested_rmse_std": nested_rmse_std,
        "baseline_i8_19dim": BASELINE_I8_19DIM, "delta_i8_19dim": delta_i8,
        "production_stat_set": prod_stat_set, "production_sfs_history": prod_history,
        "note": "nested_rmse_mean is the honest, leakage-free performance estimate. "
                "production_stat_set is a separately-selected deployment set (all-15-case SFS) "
                "and its own LOCV-15 RMSE must NOT be re-claimed as unbiased.",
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
