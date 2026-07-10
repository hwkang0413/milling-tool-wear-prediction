#!/usr/bin/env python3
"""I16_S12: A9(a) causal-leakage fix — replace normalized runpos with raw run index.

I16_S9(nested_leaveoneout_prior, current official 0.088765, A9(b)-fixed) still computes
its `runpos` gating-input feature as:

    runpos[(c, r)] = i / (len(rs) - 1)     # rs = that case's FULL run list

`len(rs)` is the case's true FINAL run count T_c. Using i/(T_c-1) at test time for the
held-out case requires knowing T_c -- i.e. knowing in advance how many total runs the
tool will get before it's retired, which is exactly the information the whole pipeline
exists to predict. This is a real A9(a) violation (2026-07-10 chat audit), present
identically in every gating-based ensemble script in the project (B5_S5/S6/S7/S8,
I6_S1/S2/S4, I11_S1, I12_S2/S3, I16 S1/S4/S5/S6/S7/S8/S9(all 3 variants)/S10/S11,
I22_S1, I23_S1/S2) -- I16_S9 is fixed here first since it's the current official
pointer and shares infra (make_feature/train_gate/predict_gate) with most of the rest.

Fix: replace runpos with the RAW (unnormalized) run index `i` (0-based position within
the case's runs observed so far) -- always knowable at prediction time, no dependence
on T_c. Everything else (GatingNet architecture, PRIOR_ARMS 5-tau sweep, lambda_kl=1.0,
5-seed, nested leave-one-case-out prior from I16_S9) is unchanged from
run_I16_S9_nested_leaveoneout_prior.py -- this isolates the runpos-definition fix as the
single variable. Note: GatingNet already standardizes its input per-fold
((X - mu)/sd fit on train rows only, see train_gate) -- so swapping a normalized [0,1]
feature for a raw integer-scale one does NOT require re-tuning (unlike the earlier
FeatGRU/FeatLSTM raw-input scaling case), since the network absorbs the scale change
internally.

Reference: I16_S9(leaky runpos) = 0.088765 (best arm, tau=0.005).

Output: experiments/executions/class_I/I16/S12/{timestamp}_runpos_causal_fix/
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
    LAMBDA_KL, PRIOR_ARMS, SEEDS, I11_RMSE,
    make_feature, train_gate, predict_gate, build_cache, macro_rmse_df,
)
from run_I16_S9_nested_leaveoneout_prior import (  # noqa: E402
    per_case_rmse_table, compute_prior_nested, run_locv_nested,
)

gate_mod.ALL_MODELS = pool.ALL_MODELS
gate_mod.N_BASE = pool.N_BASE

I16_S9_LEAKY_RMSE = 0.088765   # nested_leaveoneout_prior best arm, LEAKY runpos (this experiment's baseline)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S12" / f"{ts}_runpos_causal_fix"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S12: A9(a) fix — raw run index instead of normalized runpos ===")

    rmse_table = per_case_rmse_table()
    pool_df = pool.load_pool_df()
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}

    # ── A9(a) fix: raw (unnormalized) run index, no T_c dependence ────────────
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs_runs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs_runs):
            runpos[(c, r)] = float(i)   # was: i / (len(rs_runs) - 1)  <- leaky (needs T_c)
    log(f"runpos definition: raw index i (range observed: "
        f"{min(runpos.values()):.0f}..{max(runpos.values()):.0f}) — was i/(T_c-1) in [0,1]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"\nDevice: {device}  lambda_kl={LAMBDA_KL}  I11={I11_RMSE}  I16_S9(leaky)={I16_S9_LEAKY_RMSE}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for arm_name, tau in PRIOR_ARMS.items():
        t0 = time_mod.time()
        seed_frames = run_locv_nested(cache, vb_map, meta_map, runpos, rmse_table, tau, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta_i11 = mu - I11_RMSE
        delta_s9 = mu - I16_S9_LEAKY_RMSE
        log(f"[{arm_name}] tau={tau}  RMSE = {mu:.6f} ± {sd:.6f}  "
            f"(Δ_I11={delta_i11:+.6f}, Δ_S9leaky={delta_s9:+.6f})  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"tau": tau, "rmse_mean": mu, "rmse_std": sd,
                             "seed_rmses": seed_rmses, "delta_i11": delta_i11, "delta_s9_leaky": delta_s9}

        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = arm_name
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY (raw-index runpos vs I16_S9 leaky, same tau arms) ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:16s} tau={r['tau']:.3f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I11={r['delta_i11']:+.6f}  Δ_S9leaky={r['delta_s9_leaky']:+.6f}{star}")
    log(f"\n  I11(전체 공식 best)              = {I11_RMSE:.6f}")
    log(f"  I16_S9(leaky runpos, official)  = {I16_S9_LEAKY_RMSE:.6f}")
    log(f"  I16_S12 best(raw-index, {best_arm}) = {results[best_arm]['rmse_mean']:.6f}")
    log(f"  Δ(S12 best - S9 leaky)          = {results[best_arm]['rmse_mean']-I16_S9_LEAKY_RMSE:+.6f}")

    plot_case_trajectories(pred_df, out / "figures",
                           title="I16_S12: A9(a) fix — raw run index runpos")

    rmse_table.to_csv(out / "metrics" / "per_case_rmse_table.csv")
    summary = {
        "experiment": "I16_S12_runpos_causal_fix",
        "lambda_kl": LAMBDA_KL, "results": results, "best_arm": best_arm,
        "i11_ref": I11_RMSE, "i16_s9_leaky_ref": I16_S9_LEAKY_RMSE,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
