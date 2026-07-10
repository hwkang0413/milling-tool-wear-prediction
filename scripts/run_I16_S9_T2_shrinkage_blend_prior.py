#!/usr/bin/env python3
"""I16_S9_T2: Sibling-Conditioned Prior — Shrinkage Blend (안전장치).

T1(순수 sibling-only prior)이 B0a(개별 최고 모델, 14-case)·B0b(global-nested, 14-case)
둘 다보다 열위로 나왔다 — sibling 1개짜리 RMSE 추정치의 노이즈가 예상대로 컸다(사전
계획에서 명시한 리스크). 이 실험은 global-nested(다른 12-case 평균)와 sibling-only를
alpha로 선형 결합해 중간 지점이 더 나은지 확인하는 안전장치다.

    prior_i(tc) = softmax(-[(1-alpha)*RMSE_i(다른 12-case 평균) + alpha*RMSE_i(sibling)] / tau)
    alpha=0 -> 순수 B0b(global-nested)   alpha=1 -> 순수 T1(sibling-only)

tau는 T1 결과 기준 최선값(T1_prior_A_sharp, tau=0.01)으로 고정 — alpha 5-arm
{0.0, 0.25, 0.5, 0.75, 1.0}만 스윕(소규모 수동 그리드, 자동탐색 아님).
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402
import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from _i16_sibling_conditioned import CASE_SCOPE_PAIRED, compute_prior_blend  # noqa: E402
from run_I16_S1_full_pool_gating import SEEDS, I11_RMSE, macro_rmse_df  # noqa: E402
from run_I16_S9_nested_leaveoneout_prior import per_case_rmse_table  # noqa: E402
from run_I16_S9_T1_sibling_conditioned_prior import run_locv_with_prior_fn, build_common  # noqa: E402

TAU_FIXED = 0.01     # T1_prior_A_sharp(2026-07-09 T1 결과 기준 최선)
ALPHA_ARMS = [0.0, 0.25, 0.5, 0.75, 1.0]
B0A_RMSE = 0.090747   # FeatLSTM, 14-case
B0B_BEST_RMSE = 0.094069   # global-nested(tau=0.005) 14-case, T1 best와 tau 다름(참고용)
T1_BEST_RMSE = 0.094578    # sibling-only(tau=0.01) 14-case


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S9_T2" / f"{ts}_shrinkage_blend_prior"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S9_T2: Shrinkage Blend (global-nested <-> sibling-only), tau=0.01 fixed ===")
    log(f"alpha arms: {ALPHA_ARMS}")
    log(f"Reference: B0a(single best)={B0A_RMSE}, B0b_best(tau=0.005)={B0B_BEST_RMSE}, T1_best(tau=0.01)={T1_BEST_RMSE}")

    rmse_table_15 = per_case_rmse_table()
    rmse_table = rmse_table_15.loc[CASE_SCOPE_PAIRED]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache, vb_map, meta_map, runpos = build_common(device)
    log(f"Device: {device}")

    results = {}
    all_pred_rows = []
    for alpha in ALPHA_ARMS:
        arm_name = f"T2_alpha{alpha:.2f}"
        t0 = time_mod.time()
        prior_fn = lambda tc, _a=alpha: compute_prior_blend(rmse_table, tc, TAU_FIXED, _a, pool.ALL_MODELS)
        seed_frames = run_locv_with_prior_fn(cache, vb_map, meta_map, runpos, prior_fn, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        log(f"  [{arm_name}] alpha={alpha:.2f}  RMSE={mu:.6f}±{sd:.6f}  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"alpha": alpha, "rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses}
        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = arm_name
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:16s} alpha={r['alpha']:.2f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}{star}")
    log(f"\n  B0a(개별 최고 모델, 14-case) = {B0A_RMSE:.6f}")
    log(f"  B0b_best(global-nested, tau=0.005) = {B0B_BEST_RMSE:.6f}")
    log(f"  T1_best(sibling-only, tau=0.01)     = {T1_BEST_RMSE:.6f}")
    log(f"  T2_best({best_arm}) = {results[best_arm]['rmse_mean']:.6f}")
    log(f"  Δ(T2_best - B0a) = {results[best_arm]['rmse_mean']-B0A_RMSE:+.6f}")

    plot_case_trajectories(pred_df, out / "figures", title="I16_S9_T2: Shrinkage Blend (alpha sweep, tau=0.01)")

    summary = {
        "experiment": "I16_S9_T2_shrinkage_blend_prior",
        "tau_fixed": TAU_FIXED, "alpha_arms": ALPHA_ARMS, "results": results, "best_arm": best_arm,
        "b0a_ref": B0A_RMSE, "b0b_best_ref": B0B_BEST_RMSE, "t1_best_ref": T1_BEST_RMSE,
        "i11_15case_ref": I11_RMSE,
        "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
