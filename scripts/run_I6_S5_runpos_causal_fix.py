#!/usr/bin/env python3
"""I6_S5: A9(a) causal-leakage fix for I6_S1 (KL Ensemble: Noise-Aug FeatLSTM+FeatGRU+GPR).

I6_S1 (official I6 leaderboard pointer, best=prior_A) computes its `runpos` gating-input
feature as `i / (len(rs) - 1)`, where `len(rs)` is the case's TRUE final run count --
only knowable once the tool is retired. A9(a) violation (2026-07-10 chat audit), same
pattern already fixed for I16 (S12) and B5 (S9). I6's PRIOR_ARMS are hand-set static
vectors (not RMSE-derived) -- no A9(b) issue here.

Fix: raw (unnormalized) run index `i` instead of i/(T_c-1). Reuses I6_S1's own
`run_arm`/`build_pred_lookup` verbatim -- only the runpos dict is recomputed.

Reference: I6_S1 prior_A (leaky runpos) = 0.084386 (leaderboard value).

Output: experiments/executions/class_I/I6/S5/{timestamp}_runpos_causal_fix/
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

from scripts._artifacts import save_predictions, locv_metrics_from_predictions  # noqa: E402
from run_I6_S1_noise_aug_kl_ensemble import (  # noqa: E402
    CASE_SCOPE, META_FEATURES, PRIOR_ARMS, REF,
    build_pred_lookup, run_arm, preprocess,
)

# I6_S1's own I5_PREDS constant predates the 2026-07-01 class_* execution-dir grouping
# and no longer resolves -- point at the actual on-disk file (base predictions, computed
# upstream of runpos, unaffected by this fix).
I5_PREDS = ROOT / "experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"
MODEL_ARMS = {"FeatLSTM": "NoiseAug_a15", "FeatGRU": "NoiseAug_a25", "GPR": "NoiseAug_a10"}

I6_S1_LEAKY_RMSE = 0.084386


def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/class_I/I6/S5" / f"{ts}_runpos_causal_fix"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I6_S5: A9(a) fix — raw run index instead of normalized runpos ===")
    log(f"Prior arms: {list(PRIOR_ARMS.keys())}  |  ref I6_S1(leaky)={I6_S1_LEAKY_RMSE}")

    raw = pd.read_csv(I5_PREDS)
    raw["model_name"] = raw["model"].str.split("::").str[0]
    raw["arm_label"]  = raw["model"].str.split("::").str[1]
    mask = pd.Series(False, index=raw.index)
    for m, a in MODEL_ARMS.items():
        mask |= (raw["model_name"] == m) & (raw["arm_label"] == a)
    i5_sub = raw[mask].copy()
    lookup = build_pred_lookup(i5_sub)
    log(f"Lookup size: {len(lookup)}")

    proc_df    = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    proc_clean = preprocess(proc_df[proc_df["case"].isin(CASE_SCOPE)].copy())
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map: dict[int, np.ndarray] = {}
    for r in proc_clean.itertuples(index=False):
        c = int(r.case)
        if c not in meta_map:
            meta_map[c] = np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)

    # ── A9(a) fix: raw (unnormalized) run index ───────────────────────────────
    runpos: dict[tuple, float] = {}
    for c in CASE_SCOPE:
        rs = sorted(r for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = float(i)   # was: i / (len(rs) - 1)
    log(f"runpos definition: raw index i (range {min(runpos.values()):.0f}..{max(runpos.values()):.0f})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    t0 = time_mod.time()
    arm_results: dict = {}
    all_pred_rows: list[dict] = []
    for arm_name, prior_vec in PRIOR_ARMS.items():
        rmse_mean, rmse_std, seed_means, rows = run_arm(
            lookup, vb_map, meta_map, runpos, prior_vec, device, arm_name, log)
        arm_results[arm_name] = {"prior": prior_vec, "rmse_mean": rmse_mean,
                                 "rmse_std": rmse_std, "seed_rmses": seed_means}
        all_pred_rows.extend(rows)
        d_leaky = rmse_mean - I6_S1_LEAKY_RMSE
        log(f"  [{arm_name}] RMSE={rmse_mean:.6f}±{rmse_std:.6f}  Δ_S1leaky={d_leaky:+.6f}")

    elapsed = time_mod.time() - t0
    best_arm = min(arm_results, key=lambda k: arm_results[k]["rmse_mean"])
    log(f"\n=== SUMMARY (elapsed={elapsed:.0f}s) ===")
    for name, r in arm_results.items():
        star = " <- best" if name == best_arm else ""
        log(f"  {name:<10} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_S1leaky={r['rmse_mean']-I6_S1_LEAKY_RMSE:+.6f}{star}")

    pred_df = save_predictions(all_pred_rows, out / "metrics")
    met_df = locv_metrics_from_predictions(pred_df)
    met_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)

    summary = {
        "experiment": "I6_S5_runpos_causal_fix",
        "prior_arms": list(PRIOR_ARMS.keys()), "results": arm_results, "best_arm": best_arm,
        "i6_s1_leaky_ref": I6_S1_LEAKY_RMSE,
        "elapsed_s": elapsed, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
