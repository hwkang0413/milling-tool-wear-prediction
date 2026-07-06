#!/usr/bin/env python3
"""B1_S8: Physics-informed recursive symbolic regression (Han, Awasthi & Bollas 2025).

Feasibility review(2026-07-03) 후 사용자 지시로 구현·B1(공식 baseline)에 편입. 원 논문:
"Physics-informed symbolic regression for tool wear and remaining useful life predictions
in manufacturing" (J. Manuf. Syst. 80, 2025) — docs/papers/2025_Physic-informed symbolic
regression...pdf. NASA milling 데이터셋(우리와 동일)에서 AC current 단일 센서의 FFT band
power를 "health indicator"(I)로 뽑아, 2단계 재귀 심볼릭회귀(GPTIPS/유전 프로그래밍)로:

    Feature model : ln(I_i)  = g(ln(I_{i-1}), T_i, D_i, F_i, H_i)
    Wear model    : ln(W_i)  = h(ln(W_{i-1}), Î_i,        D_i, F_i)

를 적합 — 여기서 T=cutting time, D=depth of cut, F=feed rate, H=workpiece hardness(proxy
=material). 두 모델 다 폐쇄형 수식(해석 가능)으로, 학습 시엔 이전 스텝 **실측값**을 쓰고
(feature model은 실측 I_{i-1}, wear model은 실측 W_{i-1}+**feature model이 만든 Î_i**),
테스트(추론) 시엔 자기 자신의 이전 예측을 재귀적으로 먹여 롤아웃한다(원 논문 Fig. 3/10과
동일 구조).

**원 논문과의 명시적 차이점(재현이 아니라 우리 프로토콜 위에서의 적응)**:
  1. GPTIPS(MATLAB) 대신 gplearn(순수 Python) 사용 — 이 환경엔 MATLAB·Julia(PySR 백엔드)가
     없어 유일하게 의존성 없이 설치 가능한 대안. 내부 GP 구현(선택/교차/변이 디테일)은 다름.
  2. **평가 프로토콜이 다름(가장 중요한 차이)**: 원 논문은 **case별 시간순 70/30(or 50/50,
     30/70) split**(같은 case의 초반 run으로 학습, 후반 run 예측 — 학습 시 그 case의 정보가
     이미 일부 유출됨). 본 구현은 우리 A1 정책(**LOCV-15**, held-out case는 완전 미노출)을
     그대로 적용 — held-out case의 I_0/W_0만 알고(I_0=자기 신호에서 직접 계산, W_0=0.0 도메인
     공리, CarryForward와 동일 취급) 전 구간을 재귀적으로 예측. 따라서 원 논문 RMSE(0.041~
     0.095)와 본 실행 RMSE는 **직접 비교 불가**(원 논문 쪽이 더 쉬운 태스크) — Limitations에
     명시 필요.
  3. 기저함수: 원 논문은 {+,-,×,÷,exp,ln} 제공하되 실제 발견된 수식(Eq.1/2)은 +,-,×,상수만
     사용 — 본 구현은 gplearn 기본 {add,sub,mul,div}만 사용(exp/log 커스텀 함수 미구현,
     발견된 해가 필요로 하지 않았으므로 실용적 생략).
  4. 정규화: 원 논문의 "ln(I)/ln(I_min)" 스킴을 정신은 유지하되 epsilon floor 적용(우리
     파이프라인은 첫 run VB=0.0을 명시적으로 채워 넣어 ln(0) 미정의 문제가 생기므로).
  5. 트리 깊이: 원 논문 max_tree_depth=2(하드 제약, GPTIPS 지원)를 gplearn은 하드 캡으로
     지원하지 않아 init_depth+parsimony_coefficient로 근사(소프트 제약).

Sensor/segment 등 나머지 A3~A8은 B1 공식 baseline과 동일(mask=45 4센서는 band power
계산엔 미사용 — 이 모델 고유 정의상 AC current 1채널만 사용, A3 예외로 ledger에 명시,
ReprGRU/ReprLSTM/WDCNN의 A5 예외와 같은 성격). EXTRAPOLATED_RUNS(Case7 Run8) 포함.

**재귀 롤아웃 초기값(W_0) 3-way 비교(2026-07-03, 사용자 지시)**: held-out case 전처리 후
"첫 관측 run" 실제 VB를 조사한 결과 12/15 case는 0.0이지만 Case2=0.14, Case4=0.08,
Case12=0.05로 유의미하게 다름(CarryForward의 "W_0=0.0 무조건 가정"이 이 3개 case에서
부정확). 세 초기화 방식을 동일 GP 모델(gp_feat/gp_wear, fold당 1회 학습)에 재사용해 비교:
  - **initA**: W_0=0.0 고정(CarryForward와 동일 컨벤션, 참고선)
  - **initB**: W_0=held-out case의 실제 관측 라벨(현재 마모 상태를 안다는 CBM 표준 가정 —
    leakage라기보다 재귀모델의 구조적 요구사항으로 해석)
  - **initC**: W_0=독립된 run-independent 모델(XGBoost, B1과 동일 설정)이 해당 시점에 대해
    추정한 값 — held-out case의 실제 라벨을 전혀 안 보는 가장 엄격한 기준
I_0(health indicator)는 세 변형 공통으로 held-out case 자기 신호에서 직접 계산(신호는 항상
관측되므로 라벨 리키지 아님) — 논쟁은 W_0에만 해당.

Output: experiments/executions/class_B/B1/S8/{timestamp}_physics_symbolic_regression/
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gplearn.genetic import SymbolicRegressor
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions  # noqa: E402
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS, EXCLUDED_RUNS, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS, MASK, INPUT_DIM,
    preprocess, parse_signal, obs_mask, run_carry_forward,
    build_raw_cache, build_delta_meta, cases_to_df, make_sklearn,
)

INIT_VARIANTS = ["initA", "initB", "initC"]  # A=0.0 const, B=true label, C=XGBoost estimate

SEEDS = [0, 1, 2, 3, 4]
EPS = 1e-3          # log-floor for I/W (avoids ln(0); paper's run1-wear=0 convention forces this)
GP_CFG = dict(
    population_size=300, generations=40, tournament_size=15,
    function_set=("add", "sub", "mul", "div"),
    init_depth=(2, 4), const_range=(-2.0, 2.0),
    parsimony_coefficient=0.003, stopping_criteria=1e-6,
    p_crossover=0.7, p_subtree_mutation=0.1, p_hoist_mutation=0.05, p_point_mutation=0.1,
    metric="mse", n_jobs=1, low_memory=True,
)


def band_power(sig: np.ndarray) -> float:
    """Total spectral energy (Parseval) of one run's AC-current signal — the paper's
    single-sensor 'health indicator' feature."""
    spec = np.fft.rfft(np.asarray(sig, dtype=np.float64))
    return float(np.sum(np.abs(spec) ** 2) / max(len(sig), 1))


def build_symreg_cases(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> dict:
    """Per-case ordered arrays: runs, vb (true W), bandpower (true I), T/D/F/H."""
    case_rows = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        ac = parse_signal(sr.iloc[0]["smcAC"])
        case_rows[cid].append({
            "run": rid, "vb": float(row.VB), "I": band_power(ac),
            "T": float(row.time), "D": float(row.DOC), "F": float(row.feed),
            "H": float(row.material),
        })
    cases = {}
    for cid, rows in case_rows.items():
        if not rows:
            continue
        rs = sorted(rows, key=lambda r: r["run"])
        cases[cid] = {k: np.array([r[k] for r in rs], dtype=np.float64)
                      for k in ("run", "vb", "I", "T", "D", "F", "H")}
        cases[cid]["n_runs"] = len(rs)
    return cases


def fit_norm(cases: dict, train_ids: list[int]) -> dict:
    """Max-normalization for T/D/F (paper: divide by max, range 0-1) + log-floor min for I/W."""
    T = np.concatenate([cases[c]["T"] for c in train_ids])
    D = np.concatenate([cases[c]["D"] for c in train_ids])
    F = np.concatenate([cases[c]["F"] for c in train_ids])
    I = np.concatenate([cases[c]["I"] for c in train_ids])
    W = np.concatenate([cases[c]["vb"] for c in train_ids])
    return {
        "Tmax": max(float(T.max()), 1e-8), "Dmax": max(float(D.max()), 1e-8),
        "Fmax": max(float(F.max()), 1e-8),
        "ln_I_min": float(np.log(max(I.min(), EPS))),
        "ln_W_min": float(np.log(max(W.min(), EPS))),
    }


def ln_norm_I(x, norm):
    return np.log(np.clip(x, EPS, None)) / norm["ln_I_min"]


def ln_norm_W(x, norm):
    return np.log(np.clip(x, EPS, None)) / norm["ln_W_min"]


def inv_ln_norm_I(x_norm, norm):
    return np.exp(x_norm * norm["ln_I_min"])


def inv_ln_norm_W(x_norm, norm):
    return np.exp(x_norm * norm["ln_W_min"])


def fit_symreg_fold(cases: dict, train_ids: list[int], norm: dict, seed: int):
    """Two-stage fit: feature model on truth, wear model on feature-model's own in-sample preds."""
    feat_rows, feat_y = [], []
    for cid in train_ids:
        c = cases[cid]
        n = c["n_runs"]
        for i in range(1, n):
            feat_rows.append([
                ln_norm_I(c["I"][i - 1], norm),
                c["T"][i] / norm["Tmax"], c["D"][i] / norm["Dmax"], c["F"][i] / norm["Fmax"],
                c["H"][i],
            ])
            feat_y.append(ln_norm_I(c["I"][i], norm))
    X_feat = np.array(feat_rows, dtype=np.float64)
    y_feat = np.array(feat_y, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp_feat = SymbolicRegressor(random_state=seed, **GP_CFG)
        gp_feat.fit(X_feat, y_feat)
        I_hat_in_sample = gp_feat.predict(X_feat)

    wear_rows, wear_y = [], []
    pos = 0
    for cid in train_ids:
        c = cases[cid]
        n = c["n_runs"]
        for i in range(1, n):
            wear_rows.append([
                ln_norm_W(c["vb"][i - 1], norm), I_hat_in_sample[pos],
                c["D"][i] / norm["Dmax"], c["F"][i] / norm["Fmax"],
            ])
            wear_y.append(ln_norm_W(c["vb"][i], norm))
            pos += 1
    X_wear = np.array(wear_rows, dtype=np.float64)
    y_wear = np.array(wear_y, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp_wear = SymbolicRegressor(random_state=seed, **GP_CFG)
        gp_wear.fit(X_wear, y_wear)

    return gp_feat, gp_wear


def fit_xgb_w0_estimate(feat_df: pd.DataFrame, feature_cols: list[str], test_id: int, seed: int) -> float:
    """initC: W_0 estimate from an independent run-independent model (XGBoost, same config as
    B1) trained on the *other* 14 cases' Delta+Meta features — never touches held-out labels."""
    train_df = feat_df[feat_df["case_id"] != test_id]
    test_row = feat_df[feat_df["case_id"] == test_id].sort_values("run").iloc[[0]]
    model = make_sklearn("XGBoost", seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train_df[feature_cols].values, train_df["VB"].values)
        pred = float(model.predict(test_row[feature_cols].values)[0])
    return max(pred, 0.0)


def recursive_predict(case_info: dict, gp_feat, gp_wear, norm: dict, w0: float) -> np.ndarray:
    """Roll out feature+wear models recursively over one (held-out) case's full run sequence.

    I_0 = case's own first-run band power (signal-derived, not a label -> not leakage, same for
    all three init variants). W_0 is the only thing that varies across initA/B/C (see docstring).
    """
    n = case_info["n_runs"]
    I_hat = np.zeros(n, dtype=np.float64)
    W_hat = np.zeros(n, dtype=np.float64)
    I_hat[0] = case_info["I"][0]
    W_hat[0] = w0
    for i in range(1, n):
        x_feat = np.array([[
            ln_norm_I(I_hat[i - 1], norm),
            case_info["T"][i] / norm["Tmax"], case_info["D"][i] / norm["Dmax"],
            case_info["F"][i] / norm["Fmax"], case_info["H"][i],
        ]])
        I_norm_pred = float(gp_feat.predict(x_feat)[0])
        I_hat[i] = inv_ln_norm_I(I_norm_pred, norm)

        x_wear = np.array([[
            ln_norm_W(W_hat[i - 1], norm), I_norm_pred,
            case_info["D"][i] / norm["Dmax"], case_info["F"][i] / norm["Fmax"],
        ]])
        W_norm_pred = float(gp_wear.predict(x_wear)[0])
        W_hat[i] = max(inv_ln_norm_W(W_norm_pred, norm), 0.0)
    return W_hat


def run_symreg_locv_seed(cases: dict, feat_df: pd.DataFrame, feature_cols: list[str],
                          seed: int, collector: list) -> dict[str, float]:
    """One seed's full LOCV-15 pass, evaluating all 3 W_0-initialization variants per fold
    (GP models fit once per fold and reused across the 3 rollouts -- only the rollout anchor
    differs, no extra GP fitting cost)."""
    rmses: dict[str, list[float]] = {v: [] for v in INIT_VARIANTS}
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in cases]
        norm = fit_norm(cases, train_ids)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp_feat, gp_wear = fit_symreg_fold(cases, train_ids, norm, seed)
            w0_by_variant = {
                "initA": 0.0,
                "initB": float(cases[tc]["vb"][0]),
                "initC": fit_xgb_w0_estimate(feat_df, feature_cols, tc, seed),
            }
            runs, vb = cases[tc]["run"].astype(int), cases[tc]["vb"]
            obs = obs_mask(tc, runs)
            for variant in INIT_VARIANTS:
                preds = recursive_predict(cases[tc], gp_feat, gp_wear, norm, w0_by_variant[variant])
                collect(collector, f"SymRegRecursive_{variant}", seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
                if obs.sum():
                    rmses[variant].append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return {v: (float(np.mean(r)) if r else float("nan")) for v, r in rmses.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    gp_cfg = dict(GP_CFG)
    if args.smoke:
        gp_cfg.update(population_size=60, generations=8)
        GP_CFG.update(gp_cfg)

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments" / "executions" / "class_B" / "B1" / "S8" / f"{ts}_physics_symbolic_regression{suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B1_S8: Physics-informed recursive symbolic regression (gplearn) ===")
    log(f"Seeds={seeds}  GP_CFG={GP_CFG}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    cases = build_symreg_cases(signal_df, proc_clean)
    log(f"Cases built: {len(cases)}")

    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)
    delta_cases = build_delta_meta(raw_cache, first_run, proc_clean)
    feat_df = cases_to_df(delta_cases)
    feature_cols = [f"f{k}" for k in range(INPUT_DIM)]
    log(f"Delta+Meta feature frame built for initC XGBoost anchor: {len(feat_df)} rows")

    pred_rows: list[dict] = []
    seed_rmses: dict[str, list[float]] = {v: [] for v in INIT_VARIANTS}
    t0 = time_mod.time()
    for seed in seeds:
        rmse_by_variant = run_symreg_locv_seed(cases, feat_df, feature_cols, seed, pred_rows)
        for v in INIT_VARIANTS:
            seed_rmses[v].append(rmse_by_variant[v])
        log(f"  seed={seed}  " + "  ".join(f"{v}={rmse_by_variant[v]:.6f}" for v in INIT_VARIANTS)
            + f"  [{time_mod.time()-t0:.0f}s]")
        # Incremental checkpoint.
        save_predictions(pred_rows, out_dir / "metrics")

    agg = {v: {"mean": float(np.mean(seed_rmses[v])), "std": float(np.std(seed_rmses[v])),
               "seed_rmses": seed_rmses[v]} for v in INIT_VARIANTS}
    log("\n=== Init-variant comparison (mean ± std over seeds) ===")
    for v in INIT_VARIANTS:
        log(f"  {v:<8} mean={agg[v]['mean']:.6f}  std={agg[v]['std']:.6f}")

    cf_rmse = run_carry_forward(proc_clean, pred_rows)
    log(f"CarryForward (reference): {cf_rmse:.6f}")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    metric_df_noc1 = locv_metrics_from_predictions(pred_df, exclude_cases={1})
    metric_df_noc1.to_csv(out_dir / "metrics" / "locv_metrics_excluding_case1.csv", index=False)

    agg_rows = [{"model": f"SymRegRecursive_{v}", "mean": agg[v]["mean"], "std": agg[v]["std"],
                 "n_seed": len(seeds)} for v in INIT_VARIANTS]
    agg_rows.append({"model": "CarryForward", "mean": cf_rmse, "std": 0.0, "n_seed": 1})
    pd.DataFrame(agg_rows).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)

    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="B1_S8: Symbolic Regression (initA/B/C) vs CarryForward",
                           models=[f"SymRegRecursive_{v}" for v in INIT_VARIANTS] + ["CarryForward"])
    log(f"Saved predictions.csv ({len(pred_df)} rows) + vb_trajectories + locv_metrics")

    summary = {
        "experiment": "B1_S8_physics_symbolic_regression",
        "seeds": seeds, "gp_cfg": {k: str(v) for k, v in GP_CFG.items()},
        "init_variants": {
            "initA": "W_0=0.0 constant (CarryForward convention)",
            "initB": "W_0=held-out case's true observed label (CBM 'known current state' assumption)",
            "initC": "W_0=independent XGBoost model's estimate (never touches held-out label)",
        },
        "results": {**{f"SymRegRecursive_{v}": agg[v] for v in INIT_VARIANTS},
                    "CarryForward": {"mean": cf_rmse, "std": 0.0, "seed_rmses": [cf_rmse]}},
        "execution_dir": str(out_dir),
        "total_elapsed_s": time_mod.time() - t0,
        "note": "Adapted from Han/Awasthi/Bollas 2025 (J.Manuf.Syst) under our LOCV-15 protocol "
                "(NOT the paper's per-case chronological 70/30 split) -- RMSE not directly "
                "comparable to the paper's reported 0.041-0.095. gplearn substituted for GPTIPS "
                "(MATLAB unavailable). See script docstring for full list of deviations, "
                "including the initA/B/C W_0-initialization ablation.",
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
