#!/usr/bin/env python3
"""I11_S2: A9(a) causal-leakage fix for I11_S1 (HPO-best + GatingNet KL Ensemble).

I11_S1 (official I11 leaderboard pointer, best=S3_Both_I8/prior_A) computes its
`runpos` gating-input feature as `i / (len(rs) - 1)`, where `len(rs)` is the case's
TRUE final run count -- only knowable once the tool is retired. A9(a) violation
(2026-07-10 chat audit), same pattern already fixed for I16/B5/I6. I11's PRIOR_ARMS
are hand-set static vectors (not RMSE-derived) -- no A9(b) issue here.

Fix: raw (unnormalized) run index `i` instead of i/(T_c-1). Reuses I11_S1's own
`run_arm`/`build_combined_lookup`/`build_aux` verbatim -- only the runpos dict is
recomputed.

Reference: I11_S1 S3_Both_I8/prior_A (leaky runpos) = 0.083059 (leaderboard value,
current #2 project-wide official best).

Output: experiments/executions/class_I/I11/S2/{timestamp}_runpos_causal_fix/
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

from _artifacts import save_predictions, locv_metrics_from_predictions, plot_case_trajectories  # noqa: E402
from run_I11_S1_hpo_kl_ensemble import (  # noqa: E402
    CASE_SCOPE, META_FEATURES, SCENARIOS, PRIOR_ARMS,
    build_aux, build_combined_lookup, run_arm, preprocess,
)

# I11_S1's own path constants predate the 2026-07-01 class_* execution-dir grouping and
# no longer resolve -- point at the actual on-disk files (base predictions, computed
# upstream of runpos, unaffected by this fix).
I5_PREDS = ROOT / "experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"
I8_PREDS = ROOT / "experiments/executions/class_I/I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv"

I11_S1_LEAKY_RMSE = 0.083059


def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/class_I/I11/S2" / f"{ts}_runpos_causal_fix"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I11_S2: A9(a) fix — raw run index instead of normalized runpos ===")
    log(f"Scenarios: {list(SCENARIOS.keys())}  Prior arms: {list(PRIOR_ARMS.keys())}")
    log(f"ref I11_S1(leaky)={I11_S1_LEAKY_RMSE}")

    i5_raw = pd.read_csv(I5_PREDS)
    i5_raw["model_name"] = i5_raw["model"].str.split("::").str[0]
    i5_raw["arm_label"]  = i5_raw["model"].str.split("::").str[1]
    i8_raw = pd.read_csv(I8_PREDS)

    proc_df    = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    proc_clean = preprocess(proc_df[proc_df["case"].isin(CASE_SCOPE)].copy())
    vb_map, meta_map, _leaky_runpos = build_aux(proc_clean)
    log(f"vb_map: {len(vb_map)} entries")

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
    results: dict[str, dict] = {}
    all_pred_rows: list[dict] = []
    for scen_name, scen in SCENARIOS.items():
        lookup = build_combined_lookup(scen, i5_raw, i8_raw)
        log(f"\n[Scenario: {scen_name}] sources={scen}  lookup={len(lookup)}")
        for arm_name, prior_vec in PRIOR_ARMS.items():
            full_name = f"{scen_name}/{arm_name}"
            m, s, seed_rmses, rows = run_arm(lookup, vb_map, meta_map, runpos, prior_vec, device, full_name, log)
            results[full_name] = {"scenario": scen_name, "arm": arm_name, "prior": prior_vec,
                                  "rmse_mean": m, "rmse_std": s, "seed_rmses": seed_rmses}
            all_pred_rows.extend(rows)
            log(f"  → {full_name}  RMSE={m:.6f}±{s:.6f}  Δ_S1leaky={m-I11_S1_LEAKY_RMSE:+.6f}")

    elapsed = time_mod.time() - t0
    best_key = min(results, key=lambda k: results[k]["rmse_mean"])
    log(f"\n=== SUMMARY (elapsed={elapsed:.0f}s) ===")
    for key, r in sorted(results.items(), key=lambda x: x[1]["rmse_mean"]):
        star = " <- best" if key == best_key else ""
        log(f"  {key:<24} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_S1leaky={r['rmse_mean']-I11_S1_LEAKY_RMSE:+.6f}{star}")

    pred_df = save_predictions(all_pred_rows, out / "metrics")
    met_df = locv_metrics_from_predictions(pred_df)
    met_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    plot_models = [f"{s}/prior_A" for s in SCENARIOS]
    plot_case_trajectories(pred_df[pred_df["model"].isin(plot_models)], out / "figures",
                           title="I11_S2: A9(a) fix (prior_A)", models=plot_models)

    summary = {
        "experiment": "I11_S2_runpos_causal_fix",
        "scenarios": list(SCENARIOS.keys()), "prior_arms": list(PRIOR_ARMS.keys()),
        "results": results, "best_key": best_key, "i11_s1_leaky_ref": I11_S1_LEAKY_RMSE,
        "elapsed_s": elapsed, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
