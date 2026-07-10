#!/usr/bin/env python3
"""B5_S9: A9(a) causal-leakage fix for B5_S5 (GatingNet + FeatLSTM KL prior).

B5_S5 (official B5 leaderboard pointer, kl_1.0 arm) computes its `runpos` gating-input
feature as `i / (len(rs) - 1)`, where `len(rs)` is the case's TRUE final run count --
only knowable once the tool is retired, i.e. after the fact. This is an A9(a) violation
(2026-07-10 chat audit), identical to the one already fixed for I16 (S9->S12). B5_S5's
prior itself is a hand-set static vector (FeatLSTM=0.5, rest uniform) -- not RMSE-derived,
so it has no A9(b) self-inclusion issue (unlike I16/I22).

Fix: replace runpos with the raw (unnormalized) run index `i`. Reuses B5_S5's own
functions verbatim (train_gate/predict_gate/run_locv_arm/build_base_cache) -- only the
runpos dict passed in is changed, no retraining logic duplicated. GatingNet standardizes
its input per-fold internally, so this scale change needs no HPO re-tuning (same finding
as I16_S12).

Reference: B5_S5 kl_1.0 (leaky runpos) = 0.088358 (leaderboard value, seed-avg).

Output: experiments/executions/B5/S9/{timestamp}_runpos_causal_fix/
"""
from __future__ import annotations

import json
import pickle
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

import run_B6_S1_inverse_disagreement_sequence_weighted_ensemble as s1  # noqa: E402
from run_B5_S5_gating_with_lstm_prior import (  # noqa: E402
    ALL_MODELS, META_FEATURES, CASE_SCOPE, SEEDS, ARMS, REF,
    build_base_cache, run_locv_arm, macro_rmse_df,
)

# run_B5_S5's own CACHE_PATH constant (experiments/executions/B5/.cache/...) predates
# the 2026-07-01 class_* execution-dir grouping and no longer resolves -- point at the
# actual on-disk cache instead of triggering an unnecessary ~44min rebuild (this cache
# holds only base-model predictions, computed upstream of runpos, so reuse is exact).
CACHE_PATH = ROOT / "experiments/executions/class_B/B5/.cache/base_pred_cache.pkl"

B5_S5_LEAKY_RMSE = 0.088358


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/class_B/B5/S9" / f"{ts}_runpos_causal_fix"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== B5_S9: A9(a) fix — raw run index instead of normalized runpos ===")
    log(f"Arms: {list(ARMS.keys())}  |  ref B5_S5(leaky)={B5_S5_LEAKY_RMSE}")

    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + s1.SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = s1.preprocess(process_df)
    full_cache, first_run = s1.build_full_raw_cache(signal_df, proc_clean)
    seq_cases, seq_input_dim = s1.build_sequences(full_cache, first_run, proc_clean)
    ml_feat_dfs = {m: s1.build_feat_df_for_mask(full_cache, first_run, proc_clean,
                                                  s1.label_to_mask(s1.ML_OWN_BEST[m]))
                   for m in s1.ML_MODELS}

    vb_map   = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}

    # ── A9(a) fix: raw (unnormalized) run index, no T_c dependence ────────────
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = float(i)   # was: i / (len(rs) - 1)  <- leaky (needs T_c)
    log(f"runpos definition: raw index i (range {min(runpos.values()):.0f}..{max(runpos.values()):.0f})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | seq_cases={len(seq_cases)} | input_dim={seq_input_dim}")

    t_total = time_mod.time()
    if CACHE_PATH.exists():
        log("Loading base prediction cache from disk...")
        with open(CACHE_PATH, "rb") as f:
            base_cache = pickle.load(f)
        log(f"  loaded {len(base_cache)} entries")
    else:
        log("Cache not found — building (base predictions don't depend on runpos, ~44min)...")
        base_cache = build_base_cache(seq_cases, seq_input_dim, ml_feat_dfs,
                                      vb_map, meta_map, runpos, device, SEEDS, log)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH, "wb") as f:
            pickle.dump(base_cache, f, protocol=pickle.HIGHEST_PROTOCOL)

    arm_results: dict[str, dict] = {}
    all_frames: list[pd.DataFrame] = []
    for arm_name, lkl in ARMS.items():
        t_arm = time_mod.time()
        seed_frames = run_locv_arm(arm_name, lkl, arm_name == "bias_init",
                                   base_cache, vb_map, meta_map, runpos, device, SEEDS)
        seed_rmses = [macro_rmse_df(seed_frames[s], "y_final") for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        arm_results[arm_name] = {"lambda_kl": lkl, "rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses}
        log(f"  [{arm_name}] RMSE={mu:.6f}±{sd:.6f}  [{time_mod.time()-t_arm:.0f}s]")

        long = pd.concat(seed_frames.values(), ignore_index=True)
        num_cols = ["y_true", "y_final"] + [f"w_{m}" for m in ALL_MODELS]
        avg = (long.groupby(["arm", "case", "run", "observed"], as_index=False)[num_cols]
               .mean().sort_values(["case", "run"]).reset_index(drop=True))
        all_frames.append(avg)

    pred_df = pd.concat(all_frames, ignore_index=True)
    pred_df = pred_df.rename(columns={"arm": "model", "y_true": "vb_true", "y_final": "vb_pred"})
    pred_df["seed"] = 0
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(arm_results, key=lambda k: arm_results[k]["rmse_mean"])
    log("\n=== SUMMARY (raw-index runpos vs B5_S5 leaky) ===")
    for name, r in arm_results.items():
        star = " <- best" if name == best_arm else ""
        d_leaky = r["rmse_mean"] - B5_S5_LEAKY_RMSE
        log(f"  {name:<14} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  Δ_S5leaky={d_leaky:+.6f}{star}")

    summary = {
        "experiment": "B5_S9_runpos_causal_fix",
        "arms": list(ARMS.keys()), "results": arm_results, "best_arm": best_arm,
        "b5_s5_leaky_ref": B5_S5_LEAKY_RMSE,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
