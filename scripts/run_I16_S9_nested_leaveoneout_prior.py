#!/usr/bin/env python3
"""I16_S9: Nested (leave-one-case-out) prior — A9(b) leakage audit.

I16_S7의 prior_i = softmax(-RMSE_i/tau)는 RMSE_i를 **15-case 전체 집계 평균**으로
계산해 모든 fold에 동일하게 재사용한다. 그런데 이 RMSE_i 자체가 각 fold(tc) 자신의
held-out 오차를 1/15만큼 포함하므로, tc를 예측하는 fold도 "tc 자신의 성능"이 희석된
형태로 반영된 prior를 KL 정규화 타겟으로 받는다 — A9(b, 학습 시 held-out 데이터/라벨
전면 사용 금지)를 엄밀히 적용하면 위반이다(2026-07-09 사용자 지적).

이 실험은 fold별로 **자기 자신(tc)을 제외한 14-case 평균 RMSE**로 prior를 다시 계산해
(leave-one-case-out, 완전한 nested 구조) 실제로 결과가 달라지는지 확인한다. 재학습이나
base 모델 재실행은 불필요 — I14_S5(RS)/I5_S2(RI) predictions.csv에 이미 있는 case별
예측에서 case-level RMSE를 직접 계산해 매 fold 다른 prior를 만든다.

GatingNet 구조·tau 5-arm·λ_KL=1.0·5-seed는 I16_S7과 완전히 동일 — prior 계산 방식만
"고정 벡터 1개"에서 "fold별 다른 벡터"로 교체.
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
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
import run_I16_S1_full_pool_gating as gate_mod  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    LAMBDA_KL, PRIOR_ARMS, SEEDS, I11_RMSE,
    make_feature, train_gate, predict_gate, build_cache, macro_rmse_df,
)

gate_mod.ALL_MODELS = pool.ALL_MODELS
gate_mod.N_BASE = pool.N_BASE

I16_S7_RMSE = 0.085027   # prior_A_sharp(tau=0.01), 고정-prior(non-nested) 공식 수치


def per_case_rmse_table() -> pd.DataFrame:
    """(model, case) -> 5-seed 평균 RMSE. FAMILY_RMSE(전체 15-case 평균)의 원천 분해."""
    frames = []
    i14 = pd.read_csv(ROOT / pool.I14_S5_PATH)
    for family, col in pool.SEQ_MODEL_COL.items():
        sub = i14[i14["model"] == col].copy()
        sub["family"] = family
        frames.append(sub)
    i5 = pd.read_csv(ROOT / pool.I5_S2_PATH)
    for family, col in pool.I5_MODEL_COL.items():
        sub = i5[i5["model"] == col].copy()
        sub["family"] = family
        frames.append(sub)
    long = pd.concat(frames, ignore_index=True)
    long = long[long["observed"]]

    rows = []
    for (family, case, seed), g in long.groupby(["family", "case", "seed"]):
        rows.append({"family": family, "case": case, "seed": seed,
                     "rmse": float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"])))})
    per_seed = pd.DataFrame(rows)
    per_case = per_seed.groupby(["family", "case"])["rmse"].mean().reset_index()
    return per_case.pivot(index="case", columns="family", values="rmse")[pool.ALL_MODELS]


def compute_prior_nested(rmse_table: pd.DataFrame, exclude_case: int, tau: float) -> np.ndarray:
    excl = rmse_table[rmse_table.index != exclude_case].mean(axis=0)
    rmse = excl[pool.ALL_MODELS].to_numpy()
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def run_locv_nested(cache, vb_map, meta_map, runpos, rmse_table, tau, device) -> dict[int, pd.DataFrame]:
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in cache:
                continue
            prior_np = compute_prior_nested(rmse_table, tc, tau)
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


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S9" / f"{ts}_nested_leaveoneout_prior"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S9: Nested (leave-one-case-out) prior — A9(b) leakage audit ===")

    rmse_table = per_case_rmse_table()
    log(f"\nPer-case RMSE table (13 models x 15 cases):\n{rmse_table.round(4).to_string()}")
    full_mean = rmse_table.mean(axis=0)
    log("\nSanity check (15-case mean vs recorded FAMILY_RMSE):")
    for m in pool.ALL_MODELS:
        log(f"  {m:14s} recomputed={full_mean[m]:.6f}  recorded={pool.FAMILY_RMSE[m]:.6f}  "
            f"diff={full_mean[m]-pool.FAMILY_RMSE[m]:+.6f}")

    pool_df = pool.load_pool_df()
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs_runs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs_runs):
            runpos[(c, r)] = i / (len(rs_runs) - 1) if len(rs_runs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"\nDevice: {device}  lambda_kl={LAMBDA_KL}  I11={I11_RMSE}  I16_S7(non-nested)={I16_S7_RMSE}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for arm_name, tau in PRIOR_ARMS.items():
        t0 = time_mod.time()
        seed_frames = run_locv_nested(cache, vb_map, meta_map, runpos, rmse_table, tau, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta_i11 = mu - I11_RMSE
        log(f"[{arm_name}] tau={tau}  RMSE = {mu:.6f} ± {sd:.6f}  (Δ_I11={delta_i11:+.6f})  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"tau": tau, "rmse_mean": mu, "rmse_std": sd,
                             "seed_rmses": seed_rmses, "delta_i11": delta_i11}

        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = arm_name
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY (nested vs I16_S7 non-nested, same tau arms) ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:16s} tau={r['tau']:.3f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I11={r['delta_i11']:+.6f}{star}")
    log(f"\n  I11(전체 공식 best)         = {I11_RMSE:.6f}")
    log(f"  I16_S7(non-nested, prior_A_sharp) = {I16_S7_RMSE:.6f}")
    log(f"  I16_S9 best(nested, {best_arm}) = {results[best_arm]['rmse_mean']:.6f}")
    log(f"  Δ(nested best - S7)        = {results[best_arm]['rmse_mean']-I16_S7_RMSE:+.6f}")

    plot_case_trajectories(pred_df, out / "figures",
                           title="I16_S9: Nested (leave-one-case-out) Prior")

    rmse_table.to_csv(out / "metrics" / "per_case_rmse_table.csv")
    summary = {
        "experiment": "I16_S9_nested_leaveoneout_prior",
        "lambda_kl": LAMBDA_KL, "results": results, "best_arm": best_arm,
        "i11_ref": I11_RMSE, "i16_s7_ref": I16_S7_RMSE,
        "sanity_family_rmse_diff": {m: float(full_mean[m] - pool.FAMILY_RMSE[m]) for m in pool.ALL_MODELS},
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
