#!/usr/bin/env python3
"""E3_S1: Cumulative Descriptor mechanism ablation (Mo, Wang, Zhang & Hu 2023).

docs/papers/2023_A cumulative descriptor enhanced ensemble deep neural networks
method for remaining useful life prediction of cutting tools.pdf. Precursor check
(사용자 지시, 2026-07-03) BEFORE committing the full paper's S-DNN(4 base learner +
Ridge-AdaBoost stacking) to B1 — reuses milling_experiment_framework.models.dl.
cumulative_descriptor.CumulativeDescriptor(이미 구현돼 있던 클래스, 프로젝트 초기
"segment-aware" 시절 잔존물) as the actual transform, keeping the downstream model
UNCHANGED so only the representation varies (fair mechanism ablation, matching the
paper's own Table 5 methodology: same architecture, raw vs cumulative features).

Two ways the paper applies the transform (분석 결과 서로 다른 축):
  - **Case1-style** (§3.1, 터빈): 손수 추출한 non-negative 피처(RMS 등)에 **run(slot) 축**으로
    누적(cross-run history) — 우리 쪽 재현: 4-stat(mean/rms/std/absmax) raw 벡터에
    Delta(첫 run 대비) 대신 **run 축 cumsum**을 적용.
  - **Case2-style** (§3.2, NASA): raw 센서 신호에 **직접** 적용 — 논문 설명상 run(9000 sample)
    내부 시간축으로 매 run마다 새로 시작(cross-run 정보 없음, run 내부 위치만 인코딩).
    우리 쪽 재현: raw 4센서 신호에 시간축 cumsum 적용 후 같은 4-stat 추출.

통제 변수: B1 공식 baseline과 동일(mask=45, EXTRAPOLATED_RUNS, LOCV-15 observed-VB-only).
다운스트림 모델은 최소 세트로 고정: **XGBoost**(Run-independent 대표, 1-seed 결정론)와
**FeatGRU**(Run-level Sequential 대표, 5-seed) — "표현만 바꿔도 격차가 좁혀지는가"를
직접 테스트. 논문의 전체 S-DNN(4-learner 앙상블 + Ridge-AdaBoost)은 이 파일럿에서
효과가 확인된 뒤에만 B1에 정식 편입(사용자 계획).

Output: experiments/executions/class_E/E3/S1/{timestamp}_cumulative_descriptor_ablation/
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions  # noqa: E402
from milling_experiment_framework.models.dl.cumulative_descriptor import CumulativeDescriptor  # noqa: E402
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS, SENSORS_4, EXCLUDED_RUNS, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    META_FEATURES, MASK, INPUT_DIM,
    preprocess, parse_signal, extract_features, obs_mask,
    build_raw_cache, build_delta_meta, cases_to_df, make_sklearn, fit_predict_rnn,
    run_carry_forward,
)
from sklearn.metrics import mean_squared_error

SEEDS = [0, 1, 2, 3, 4]
REPRESENTATIONS = ["baseline", "case1_cumulative", "case2_cumulative"]
DESCRIPTOR = CumulativeDescriptor(input_representation="cumulative")


# ─── Representation builders (all produce the standard "cases" dict: seq/vb/runs/n_runs) ──
def build_baseline_cases(signal_df, proc_clean):
    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)
    return build_delta_meta(raw_cache, first_run, proc_clean)


def build_case1_cases(signal_df, proc_clean):
    """Case1-style: run-axis cumulative sum of the 16-dim raw stat vector (replaces Delta)."""
    raw_cache, _ = build_raw_cache(signal_df, proc_clean)
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        key = (cid, rid)
        if key not in raw_cache:
            continue
        meta = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
        vb = float(row.VB) if not pd.isna(row.VB) else 0.0
        case_rows[cid].append({"run": rid, "raw": raw_cache[key], "vb": vb, "meta": meta})
    cases = {}
    for cid, rows in case_rows.items():
        if not rows:
            continue
        rs = sorted(rows, key=lambda r: r["run"])
        raw_seq = np.stack([r["raw"] for r in rs]).astype(np.float32)   # (n_runs, 16)
        cum_seq = DESCRIPTOR.transform_sequence(raw_seq)                # cumsum over run axis
        feats = [np.concatenate([cum_seq[i], rs[i]["meta"]]).astype(np.float32) for i in range(len(rs))]
        cases[cid] = {
            "seq": np.stack(feats),
            "vb": np.array([r["vb"] for r in rs], dtype=np.float32),
            "runs": np.array([r["run"] for r in rs], dtype=int),
            "n_runs": len(rs),
        }
    return cases


def build_case2_cases(signal_df, proc_clean):
    """Case2-style: within-run time-axis cumulative sum of raw 4-sensor signal, then re-extract
    the same 4 stats from the transformed signal (no cross-run history, resets every run)."""
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrs = [parse_signal(sr[s]) for s in SENSORS_4]
        base = min(len(a) for a in arrs)
        sig = np.stack([a[:base] for a in arrs], axis=1).astype(np.float32)   # (T, 4) channels-last
        cum_sig = DESCRIPTOR.transform_sequence(sig)                          # cumsum over time axis
        stats = np.concatenate([extract_features(cum_sig[:, k]) for k in range(cum_sig.shape[1])])
        meta = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
        vb = float(row.VB) if not pd.isna(row.VB) else 0.0
        case_rows[cid].append({"run": rid, "feat": np.concatenate([stats, meta]).astype(np.float32), "vb": vb})
    cases = {}
    for cid, rows in case_rows.items():
        if not rows:
            continue
        rs = sorted(rows, key=lambda r: r["run"])
        cases[cid] = {
            "seq": np.stack([r["feat"] for r in rs]),
            "vb": np.array([r["vb"] for r in rs], dtype=np.float32),
            "runs": np.array([r["run"] for r in rs], dtype=int),
            "n_runs": len(rs),
        }
    return cases


# ─── XGBoost LOCV, decoupling sklearn-model-selection name from the collected label ────────
def run_xgb_locv_named(cases, condition_name, seed, collector):
    feat_df = cases_to_df(cases)
    feature_cols = [f"f{k}" for k in range(INPUT_DIM)]
    rmses = []
    for tc in CASE_SCOPE:
        test_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        train_df = feat_df[feat_df["case_id"] != tc]
        if test_df.empty or train_df.empty:
            continue
        model = make_sklearn("XGBoost", seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train_df[feature_cols].values, train_df["VB"].values)
            y_pred = np.asarray(model.predict(test_df[feature_cols].values)).ravel()
        collect(collector, condition_name, seed, tc, test_df["run"].to_numpy(int),
                test_df["VB"].to_numpy(float), y_pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, test_df["run"].to_numpy(int))
        y_true, y_pred_obs = test_df["VB"].to_numpy(float)[obs], y_pred[obs]
        if len(y_true):
            rmses.append(float(np.sqrt(mean_squared_error(y_true, y_pred_obs))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── FeatGRU LOCV, same decoupling (fit_predict_rnn needs cell_type=="FeatGRU" literally) ──
def run_featgru_locv_named(cases, condition_name, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in cases]
        train = {c: cases[c] for c in train_ids}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_rnn(train, {tc: cases[tc]}, INPUT_DIM, "FeatGRU", device, seed)[tc]
        runs, vb = cases[tc]["runs"], cases[tc]["vb"]
        collect(collector, condition_name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments" / "executions" / "class_E" / "E3" / "S1" / f"{ts}_cumulative_descriptor_ablation{suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E3_S1: Cumulative Descriptor mechanism ablation (Mo et al. 2023) ===")
    log(f"Representations={REPRESENTATIONS}  Seeds={seeds}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    log("Building representations...")
    cases_by_rep = {
        "baseline": build_baseline_cases(signal_df, proc_clean),
        "case1_cumulative": build_case1_cases(signal_df, proc_clean),
        "case2_cumulative": build_case2_cases(signal_df, proc_clean),
    }
    for rep, cases in cases_by_rep.items():
        log(f"  {rep}: {len(cases)} cases built")

    pred_rows: list[dict] = []
    results: dict[str, dict] = {}
    t0 = time_mod.time()

    for rep in REPRESENTATIONS:
        cases = cases_by_rep[rep]
        name = f"XGBoost_{rep}"
        t1 = time_mod.time()
        rmse = run_xgb_locv_named(cases, name, seed=0, collector=pred_rows)
        results[name] = {"mean": rmse, "std": 0.0, "n_seed": 1}
        log(f"  {name:<28} mean={rmse:.6f}  [{time_mod.time()-t1:.0f}s]")
        save_predictions(pred_rows, out_dir / "metrics")

        name = f"FeatGRU_{rep}"
        t1 = time_mod.time()
        seed_rmses = [run_featgru_locv_named(cases, name, device, s, pred_rows) for s in seeds]
        mean_, std_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[name] = {"mean": mean_, "std": std_, "n_seed": len(seeds), "seed_rmses": seed_rmses}
        log(f"  {name:<28} mean={mean_:.6f}  std={std_:.6f}  [{time_mod.time()-t1:.0f}s]")
        save_predictions(pred_rows, out_dir / "metrics")

    cf_rmse = run_carry_forward(proc_clean, pred_rows)
    results["CarryForward"] = {"mean": cf_rmse, "std": 0.0, "n_seed": 1}
    log(f"CarryForward (reference): {cf_rmse:.6f}")

    # ── Delta table ───────────────────────────────────────────────────────────────────────
    log("\n=== Δ vs baseline (per model family) ===")
    delta_rows = []
    for model_family in ["XGBoost", "FeatGRU"]:
        base = results[f"{model_family}_baseline"]["mean"]
        for rep in REPRESENTATIONS:
            r = results[f"{model_family}_{rep}"]
            delta_abs = r["mean"] - base
            delta_rel = delta_abs / base * 100.0 if base else float("nan")
            log(f"  {model_family:<8} {rep:<20} mean={r['mean']:.6f}  Δ={delta_abs:+.6f} ({delta_rel:+.1f}%)")
            delta_rows.append({"model_family": model_family, "representation": rep,
                                "mean": r["mean"], "std": r["std"],
                                "delta_abs_vs_baseline": delta_abs, "delta_rel_pct_vs_baseline": delta_rel})
    pd.DataFrame(delta_rows).to_csv(out_dir / "metrics" / "delta_summary.csv", index=False)

    # ── Save CSVs, metrics, figures ──────────────────────────────────────────────────────
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    pd.DataFrame([{"model": m, **r} for m, r in results.items()]).to_csv(
        out_dir / "metrics" / "aggregate.csv", index=False)

    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="E3_S1: Cumulative Descriptor Ablation (XGBoost/FeatGRU x baseline/Case1/Case2)",
                           models=[f"{m}_{r}" for m in ["XGBoost", "FeatGRU"] for r in REPRESENTATIONS] + ["CarryForward"])
    log(f"Saved predictions.csv ({len(pred_df)} rows) + vb_trajectories + locv_metrics + delta_summary")

    summary = {
        "experiment": "E3_S1_cumulative_descriptor_ablation",
        "representations": REPRESENTATIONS, "seeds": seeds,
        "results": results, "delta": delta_rows,
        "execution_dir": str(out_dir),
        "total_elapsed_s": time_mod.time() - t0,
        "note": "Mechanism-only pilot (Mo et al. 2023 cumulative descriptor) under B1's official "
                "LOCV-15/EXTRAPOLATED_RUNS protocol, XGBoost+FeatGRU only -- precursor check before "
                "committing the full paper's S-DNN(4-learner + Ridge-AdaBoost stacking) to B1.",
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
