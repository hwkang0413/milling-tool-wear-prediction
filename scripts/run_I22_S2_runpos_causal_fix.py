#!/usr/bin/env python3
"""I22_S2: A9(a) causal-leakage fix for I22_S1 (Sequence GatingNet on I16 Full-Pool).

I22_S1 (official I22 leaderboard pointer, best=SeqGate_kl1.0, currently #1 project-wide)
computes its `runpos` gating-input feature as `i / (len(rs) - 1)`, where `len(rs)` is
the case's TRUE final run count -- only knowable once the tool is retired. A9(a)
violation (2026-07-10 chat audit), same pattern already fixed for I16/B5/I6/I11.

Fix scope note: I22_S1 ALSO reuses I16_S1's non-nested `compute_prior(tau)`, which is
built from FAMILY_RMSE computed as a single 15-case aggregate applied uniformly to every
fold -- the same A9(b) self-inclusion issue I16_S9 was built to fix. That is a separate,
larger issue (requires porting the nested leave-one-case-out prior AND migrating I22 off
the old 4-stat `_i16_pool_cache` pool onto the current leakage-free 3-stat 13-model
pool) -- NOT fixed here. This script only isolates the (a) runpos fix on I22_S1's
existing (pre-3-stat-migration, (b)-unfixed) pipeline, unchanged otherwise, so the
result is directly comparable to I22_S1's own number.

Fix: raw (unnormalized) run index `i` instead of i/(T_c-1). Reuses I22_S1's own
`run_locv`/`compute_prior`/`build_cache` verbatim -- only the runpos dict is recomputed.

Reference: I22_S1 SeqGate_kl1.0 (leaky runpos, and (b)-unaudited) = 0.081766.

Output: experiments/executions/class_I/I22/S2/{timestamp}_runpos_causal_fix/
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

from run_I5_S1_noise_aug_all_b1 import CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess  # noqa: E402
from _i16_pool_cache import load_pool_df, ALL_MODELS, N_BASE  # noqa: E402
from run_I16_S1_full_pool_gating import compute_prior, build_cache  # noqa: E402
from _artifacts import plot_case_trajectories  # noqa: E402
from run_I22_S1_seq_gating_full_pool import TAU_BEST, LAMBDA_ARMS, run_locv, macro_rmse_df  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
I22_S1_LEAKY_RMSE = 0.081766
I16_S1_RMSE = 0.080965


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I22" / "S2" / f"{ts}_runpos_causal_fix"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I22_S2: A9(a) fix — raw run index instead of normalized runpos ===")
    log("NOTE: A9(b) self-inclusion prior issue (shared with old I16_S1-S8) NOT fixed here — scoped to (a) only.")
    log(f"lambda_kl arms={LAMBDA_ARMS}  |  ref I22_S1(leaky)={I22_S1_LEAKY_RMSE}")

    pool_df = load_pool_df()
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
               for r in proc_clean.itertuples(index=False)}

    # ── A9(a) fix: raw (unnormalized) run index ───────────────────────────────
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = float(i)   # was: i / (len(rs) - 1)
    log(f"runpos definition: raw index i (range {min(runpos.values()):.0f}..{max(runpos.values()):.0f})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    prior_np = compute_prior(TAU_BEST)
    log(f"prior(tau={TAU_BEST}, non-nested — see NOTE above): {dict(zip(ALL_MODELS, prior_np.round(3)))}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for lam in LAMBDA_ARMS:
        arm_name = f"SeqGate_kl{lam}"
        t0 = time_mod.time()
        seed_frames = run_locv(cache, vb_map, meta_map, runpos, prior_np, lam, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta = mu - I22_S1_LEAKY_RMSE
        log(f"[{arm_name}] RMSE = {mu:.6f} ± {sd:.6f}  (Δ_S1leaky={delta:+.6f})  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"lambda_kl": lam, "rmse_mean": mu, "rmse_std": sd,
                             "seed_rmses": seed_rmses, "delta_s1_leaky": delta}

        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = arm_name
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY (raw-index runpos vs I22_S1 leaky) ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:16s} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  Δ_S1leaky={r['delta_s1_leaky']:+.6f}{star}")
    log(f"\n  I22_S1(leaky, official)  = {I22_S1_LEAKY_RMSE:.6f}")
    log(f"  I22_S2 best(raw-index)   = {results[best_arm]['rmse_mean']:.6f}")

    plot_case_trajectories(pred_df, out / "figures", title="I22_S2: A9(a) fix — raw run index runpos")

    summary = {
        "experiment": "I22_S2_runpos_causal_fix",
        "results": results, "best_arm": best_arm, "i22_s1_leaky_ref": I22_S1_LEAKY_RMSE,
        "b_issue_fixed": False,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
