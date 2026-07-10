#!/usr/bin/env python3
"""I16_S9_T1: Sibling-Conditioned Prior — B0a/B0b baseline + T1(sibling-only) sweep.

아이디어: prior_i = softmax(-RMSE_i/tau)를 15-case(또는 14-case) 전체 평균이 아니라,
held-out case tc의 **sibling case(같은 DOC/feed/material 조합의 짝 case) 단 하나**의
per-model RMSE로 계산하면 case-국소 성능 반전(예: I16_S2가 진단한 case13의 FeatGRU
유독 나쁨)에 더 잘 적응할 수 있다는 가설. sibling map은 공정조건(라벨과 무관, 사전에
알려짐)만으로 결정되므로 A9(a)/(b) 위반 없음 — sibling(tc)은 항상 tc를 제외한 학습
case 안에 있다.

Case15는 sibling(Case6)이 CASE_SCOPE 밖이라 pair가 없어 **학습·테스트 양쪽에서 제외**
(사용자 지시) — LOCV-15가 아니라 **LOCV-14**(7 sibling pair)로 전환된다. 15-case
역사적 수치(I11=0.083059, I16_S9=0.088765 등)와 scope가 다르므로 직접 비교 불가 —
반드시 같은 14-case scope로 재계산한 fair baseline이 필요하다:
  - B0a: 개별 최고 base 모델(FeatLSTM train-only)을 14-case로 재집계
  - B0b: I16_S9와 동일한 global-nested(leave-one-out) prior, 단 14-case scope
T1(sibling-only)이 이 두 baseline을 이기는지가 핵심 질문.

Pool·GatingNet 구조·tau 5-arm·λ_KL=1.0·5-seed는 S7/S9와 완전히 동일(비교 가능성
유지) — prior 계산 방식과 CASE_SCOPE만 교체.
"""
from __future__ import annotations

import json
import sys
import time as time_mod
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

from _artifacts import plot_case_trajectories  # noqa: E402
import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from _i16_sibling_conditioned import (  # noqa: E402
    SIBLING_MAP, CASE_SCOPE_PAIRED, compute_prior_global_nested, compute_prior_sibling,
)
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
import run_I16_S1_full_pool_gating as gate_mod  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    GATE_CFG, LAMBDA_KL, PRIOR_ARMS, SEEDS, I11_RMSE,
    make_feature, train_gate, predict_gate, build_cache, macro_rmse_df,
)
from run_I16_S9_nested_leaveoneout_prior import per_case_rmse_table  # noqa: E402

gate_mod.ALL_MODELS = pool.ALL_MODELS
gate_mod.N_BASE = pool.N_BASE
gate_mod.CASE_SCOPE = CASE_SCOPE_PAIRED   # 14-case scope (Case15 제외)


def run_locv_with_prior_fn(cache, vb_map, meta_map, runpos, prior_fn, device) -> dict[int, pd.DataFrame]:
    """prior_fn(tc) -> np.ndarray(13,). fold마다 다른 prior를 계산해 KL 타겟으로 사용."""
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE_PAIRED:
            if (seed, tc) not in cache:
                continue
            prior_np = prior_fn(tc)
            prior = torch.tensor(prior_np, dtype=torch.float32)

            oof_train, test_pred = cache[(seed, tc)]
            common = set.intersection(*[set(oof_train[m].keys()) for m in pool.ALL_MODELS])
            Xtr, Ptr, ytr = [], [], []
            for (c, r) in sorted(common):
                if (c, r) not in vb_map:
                    continue
                preds = np.array([oof_train[m][(c, r)] for m in pool.ALL_MODELS], float)
                Xtr.append(make_feature(preds, runpos.get((c, r), 0.0), meta_map[c]))
                Ptr.append(preds); ytr.append(vb_map[(c, r)])
            if len(ytr) < 10:
                continue

            net, mu_x, sd_x = train_gate(np.array(Xtr), np.array(Ptr), np.array(ytr), prior, device, seed)

            test_runs = [r for r in test_pred[pool.ALL_MODELS[0]] if all(r in test_pred[m] for m in pool.ALL_MODELS)]
            Xte, Pte = [], []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in pool.ALL_MODELS], float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(preds)
            if not Xte:
                continue

            w_te, y_te = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            for i, r in enumerate(test_runs):
                rows.append({"seed": seed, "case": tc, "run": r, "y_true": vb_map[(tc, r)],
                            "y_final": float(y_te[i]), "observed": (tc, r) not in NON_OBSERVED_RUNS})
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames


def build_common(device):
    pool_df = pool.load_pool_df()
    pool_df = pool_df[pool_df["case"].isin(CASE_SCOPE_PAIRED)]
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE_PAIRED)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE_PAIRED:
        rs_runs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs_runs):
            runpos[(c, r)] = i / (len(rs_runs) - 1) if len(rs_runs) > 1 else 0.0
    return cache, vb_map, meta_map, runpos


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S9_T1" / f"{ts}_sibling_conditioned_prior"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S9_T1: Sibling-Conditioned Prior (14-case, sibling pairs only) ===")
    log(f"CASE_SCOPE_PAIRED ({len(CASE_SCOPE_PAIRED)}): {CASE_SCOPE_PAIRED}")
    log(f"SIBLING_MAP: {SIBLING_MAP}")

    rmse_table_15 = per_case_rmse_table()
    rmse_table = rmse_table_15.loc[CASE_SCOPE_PAIRED]
    log(f"\nPer-case RMSE table (14-case subset):\n{rmse_table.round(4).to_string()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache, vb_map, meta_map, runpos = build_common(device)
    log(f"Device: {device}")

    # --- B0a: 개별 최고 base 모델, 14-case 재집계 ---
    b0a_per_model = rmse_table.mean(axis=0)
    b0a_best_model = b0a_per_model.idxmin()
    b0a_rmse = float(b0a_per_model.min())
    log(f"\n=== B0a: 개별 최고 base 모델 (14-case) ===")
    log(f"  {b0a_best_model}: {b0a_rmse:.6f}  (15-case 값 참고: {pool.FAMILY_RMSE[b0a_best_model]:.6f})")

    all_pred_rows = []
    results = {"B0a": {"model": b0a_best_model, "rmse_mean": b0a_rmse, "rmse_std": 0.0}}

    # --- B0b: global-nested prior, 14-case scope ---
    log("\n=== B0b: Global-nested prior (14-case scope) ===")
    for arm_name, tau in PRIOR_ARMS.items():
        t0 = time_mod.time()
        prior_fn = lambda tc, _tau=tau: compute_prior_global_nested(rmse_table, tc, _tau, pool.ALL_MODELS)
        seed_frames = run_locv_with_prior_fn(cache, vb_map, meta_map, runpos, prior_fn, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        log(f"  [B0b_{arm_name}] tau={tau}  RMSE={mu:.6f}±{sd:.6f}  [{time_mod.time()-t0:.0f}s]")
        results[f"B0b_{arm_name}"] = {"tau": tau, "rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses}
        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = f"B0b_{arm_name}"
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    # --- T1: sibling-only prior, 14-case scope ---
    log("\n=== T1: Sibling-only conditioned prior (14-case scope) ===")
    for arm_name, tau in PRIOR_ARMS.items():
        t0 = time_mod.time()
        prior_fn = lambda tc, _tau=tau: compute_prior_sibling(rmse_table, tc, _tau, pool.ALL_MODELS)
        seed_frames = run_locv_with_prior_fn(cache, vb_map, meta_map, runpos, prior_fn, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        log(f"  [T1_{arm_name}] tau={tau}  RMSE={mu:.6f}±{sd:.6f}  [{time_mod.time()-t0:.0f}s]")
        results[f"T1_{arm_name}"] = {"tau": tau, "rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses}
        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = f"T1_{arm_name}"
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    b0b_best = min((k for k in results if k.startswith("B0b_")), key=lambda k: results[k]["rmse_mean"])
    t1_best = min((k for k in results if k.startswith("T1_")), key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY (14-case scope, fair comparison) ===")
    log(f"  B0a(best single model, {b0a_best_model}) = {b0a_rmse:.6f}")
    log(f"  B0b(global-nested) best = {b0b_best}: {results[b0b_best]['rmse_mean']:.6f}±{results[b0b_best]['rmse_std']:.6f}")
    log(f"  T1(sibling-only)   best = {t1_best}: {results[t1_best]['rmse_mean']:.6f}±{results[t1_best]['rmse_std']:.6f}")
    log(f"  Δ(T1_best - B0a) = {results[t1_best]['rmse_mean']-b0a_rmse:+.6f}")
    log(f"  Δ(T1_best - B0b_best) = {results[t1_best]['rmse_mean']-results[b0b_best]['rmse_mean']:+.6f}")
    log(f"  (참고, scope 다름) I11(15-case)={I11_RMSE:.6f}")

    plot_case_trajectories(pred_df, out / "figures", title="I16_S9_T1: Sibling-Conditioned Prior (B0a/B0b/T1)")

    summary = {
        "experiment": "I16_S9_T1_sibling_conditioned_prior",
        "case_scope_paired": CASE_SCOPE_PAIRED, "sibling_map": SIBLING_MAP,
        "results": results, "b0a_best_model": b0a_best_model, "b0a_rmse": b0a_rmse,
        "b0b_best_arm": b0b_best, "t1_best_arm": t1_best,
        "i11_15case_ref": I11_RMSE,
        "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
