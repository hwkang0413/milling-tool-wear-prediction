#!/usr/bin/env python3
"""I16_S7: Full-Pool Prior-KL GatingNet Ensemble — leakage-free 13-model rebuild
(2026-07-08, 사용자 지시).

Pool 재정의 2건을 동시 반영한 첫 실행:
  1. Repr* 계열(ReprGRU/ReprLSTM/ReprTCN/WDCNN) 제외 정책(2026-07-08) — pool 16→13.
  2. Run-sequential 3종은 test-case(transductive) 버전이 아니라 **train-only
     (leakage-free)** 버전만 사용 — I15_S5(IMMD+MonoReg, test-case)가 개별로는 가장
     낮은 RMSE지만 사용자가 명시적으로 배제("test-case는 안 돼, leakage-free해야
     한다"). I14_S5(MonoReg-only, train-only)가 leakage-free 4-arm 중 매 모델 최선/
     동률최선(ledger.yaml dl-seq-hpo/I8_S5 참조).

RI 10종은 I5_S2 noise-aug ablation에서 각 모델의 실제 최저 RMSE arm을 CSV에서 직접
재검증해 선택(`_i16_pool_cache_leakagefree_3stat.py` 참조 — 구 v2 pool cache는
XGBoost/ElasticNet/Lasso 등에서 실제 최저가 아닌 arm을 썼던 버그가 있었음, 이번에
같이 수정됨).

GatingNet 구조·prior 공식(softmax(-RMSE/tau))·5-arm tau 스윕·lambda_KL=1.0·5-seed는
run_I16_S1_full_pool_gating.py에서 그대로 재사용. build_cache/run_locv/train_gate가
모듈 전역 ALL_MODELS/N_BASE를 참조하므로(원래 16-모델 고정) 13-모델 pool로 몽키패치.

Output: experiments/executions/class_I/I16/S7/{timestamp}_full_pool_gating_leakagefree_13model/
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
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
import run_I16_S1_full_pool_gating as gate_mod  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    GatingNet, GATE_CFG, LAMBDA_KL, PRIOR_ARMS, SEEDS, I11_RMSE,
    make_feature, train_gate, predict_gate, build_cache, run_locv, macro_rmse_df,
)

# Monkey-patch the shared gating module's globals — build_cache/run_locv/train_gate
# resolve ALL_MODELS/N_BASE from run_I16_S1_full_pool_gating's own module namespace
# (late-binding free variables), not from whatever is imported into this script.
gate_mod.ALL_MODELS = pool.ALL_MODELS
gate_mod.N_BASE = pool.N_BASE


def compute_prior_leakagefree(tau: float) -> np.ndarray:
    rmse = np.array([pool.FAMILY_RMSE[m] for m in pool.ALL_MODELS])
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S7" / f"{ts}_full_pool_gating_leakagefree_13model"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S7: Full-Pool Prior-KL GatingNet, leakage-free 13-model pool (Repr* excluded) ===")
    log(f"ALL_MODELS ({pool.N_BASE}): {pool.ALL_MODELS}")
    log(f"lambda_kl={LAMBDA_KL}  I11(current official best)={I11_RMSE}")
    log(f"FAMILY_RMSE: {pool.FAMILY_RMSE}")

    pool_df = pool.load_pool_df()
    log(f"Pool loaded: {len(pool_df)} rows, models={sorted(pool_df['model'].unique())}")
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)   # includes EXTRAPOLATED_RUNS (Case7 Run8)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | GatingNet input_dim={pool.N_BASE + 1 + 1 + len(META_FEATURES)}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for arm_name, tau in PRIOR_ARMS.items():
        prior_np = compute_prior_leakagefree(tau)
        log(f"\n[{arm_name}] tau={tau}  prior={dict(zip(pool.ALL_MODELS, prior_np.round(3)))}")
        prior = torch.tensor(prior_np, dtype=torch.float32)
        t0 = time_mod.time()
        seed_frames = run_locv(cache, vb_map, meta_map, runpos, prior, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta_i11 = mu - I11_RMSE
        log(f"  RMSE = {mu:.6f} ± {sd:.6f}  (Δ_I11={delta_i11:+.6f})  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"tau": tau, "prior": prior_np.tolist(), "rmse_mean": mu,
                             "rmse_std": sd, "seed_rmses": seed_rmses, "delta_i11": delta_i11}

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
        log(f"  {arm:16s} tau={r['tau']:.3f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I11={r['delta_i11']:+.6f}{star}")
    log(f"\n  I11(current official best) = {I11_RMSE:.6f}")
    log(f"  I15_S5(test-case, individual best RS) — not used here, leakage-free only")

    plot_case_trajectories(pred_df, out / "figures",
                           title="I16_S7: Full-Pool GatingNet (leakage-free, 13-model)")

    summary = {
        "experiment": "I16_S7_full_pool_gating_leakagefree_13model",
        "models": pool.ALL_MODELS, "n_base": pool.N_BASE, "lambda_kl": LAMBDA_KL,
        "family_rmse": pool.FAMILY_RMSE,
        "results": results, "best_arm": best_arm,
        "i11_ref": I11_RMSE,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
