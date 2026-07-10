#!/usr/bin/env python3
"""I23_S3: A9(a) causal-leakage fix for I23_S2 (Run-Position Dependent Weight Flattening).

I23_S2 (official I23 leaderboard pointer, best=flatten_a0.0) uses `runpos = i/(T_c-1)`
in TWO places: (1) as a GatingNet input feature (like every other gating script), and
(2) as the direct driver of the flattening formula `alpha(t) = alpha_max * runpos(t)`,
`w'(t) = (1-alpha)*w_gate(t) + alpha*uniform`. Both uses require T_c (the case's TRUE
final run count) -- only knowable once the tool is retired. A9(a) violation
(2026-07-10 chat audit).

Fix, in two parts (the two uses have different constraints):
  (1) Gate input feature: raw (unnormalized) run index `i` -- same fix as I16/B5/I6/I11/
      I22 (GatingNet standardizes its input per-fold, so this needs no re-tuning).
  (2) Flatten-formula driver: swapping in raw index would break the intended [0,1]
      interpolation (alpha could exceed 1 for late runs). Instead, per outer LOCV fold,
      estimate T_hat from the mean run-count of the 14 TRAIN-pool cases only (fold-safe
      -- their full trajectories are legitimately known training data, unlike the
      held-out case's), then `runpos_bounded(t) = min(i / (T_hat - 1), 1.0)`.

Fix scope note: I23_S2's `compute_prior_leakagefree` (FAMILY_RMSE computed as a single
15-case aggregate applied to every fold) still carries the same A9(b) self-inclusion
issue I16_S9 was built to fix -- NOT addressed here (would require porting the nested
leave-one-case-out prior, a separate larger change). This script isolates the (a) fix
only, everything else unchanged from I23_S2, so results stay directly comparable.

Reference: I23_S2 flatten_a0.0 (leaky runpos, (b)-unaudited) = 0.085061.

Output: experiments/executions/class_I/I23/S3/{timestamp}_runpos_causal_fix/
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

from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
import run_I16_S1_full_pool_gating as gate_mod  # noqa: E402
import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from run_I16_S1_full_pool_gating import build_cache, make_feature, train_gate, predict_gate  # noqa: E402
from run_I23_S2_runpos_weight_flattening_i16_s7 import compute_prior_leakagefree, flatten_weights  # noqa: E402
from _artifacts import plot_case_trajectories, locv_metrics_from_predictions, locv_metrics_excluding_case1  # noqa: E402

gate_mod.ALL_MODELS = pool.ALL_MODELS
gate_mod.N_BASE = pool.N_BASE

SEEDS = [0, 1, 2, 3, 4]
TAU_BEST = 0.01
ALPHA_ARMS = [0.0, 0.1, 0.2, 0.3, 0.4]
I23_S2_LEAKY_RMSE = 0.085061


def run_locv_with_weights_fixed(cache, vb_map, meta_map, prior: torch.Tensor, device):
    """I23_S2's run_locv_with_weights, with runpos causally fixed in both use sites."""
    per_fold: dict[tuple[int, int], dict] = {}
    for seed in SEEDS:
        for tc in CASE_SCOPE:
            if (seed, tc) not in cache:
                continue
            train_ids = [c for c in CASE_SCOPE if c != tc]

            # A9(a) fix (1): raw run index for the gate-input feature (global, all cases)
            runpos: dict[tuple[int, int], float] = {}
            for c in CASE_SCOPE:
                rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
                for i, r in enumerate(rs):
                    runpos[(c, r)] = float(i)

            # A9(a) fix (2): bounded flatten-driver, T_hat from TRAIN POOL only (fold-safe)
            train_run_counts = [len({r for (cc, r) in vb_map if cc == c}) for c in train_ids]
            t_hat = float(np.mean(train_run_counts))
            runpos_bounded: dict[tuple[int, int], float] = {}
            for c in CASE_SCOPE:
                rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
                for i, r in enumerate(rs):
                    runpos_bounded[(c, r)] = float(min(i / max(t_hat - 1, 1e-8), 1.0))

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

            w_te, _ = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            rp_te = np.array([runpos_bounded.get((tc, r), 0.0) for r in test_runs])
            per_fold[(seed, tc)] = {
                "runs": test_runs, "w": w_te, "P": np.array(Pte), "rp": rp_te,
                "y_true": np.array([vb_map[(tc, r)] for r in test_runs]),
            }
    return per_fold


def macro_rmse(rows: list[dict]) -> float:
    df = pd.DataFrame(rows)
    rs = [float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"])))
          for _, g in df[df["observed"]].groupby("case") if len(g)]
    return float(np.mean(rs)) if rs else float("nan")


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I23" / "S3" / f"{ts}_runpos_causal_fix"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I23_S3: A9(a) fix — raw index (gate) + train-pool-bounded runpos (flatten) ===")
    log("NOTE: A9(b) self-inclusion prior issue (shared with I16_S7) NOT fixed here — scoped to (a) only.")
    log(f"tau={TAU_BEST} | alpha_max arms={ALPHA_ARMS} | ref I23_S2(leaky)={I23_S2_LEAKY_RMSE}")

    pool_df = pool.load_pool_df()
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
               for r in proc_clean.itertuples(index=False)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    prior_np = compute_prior_leakagefree(TAU_BEST)
    prior_t = torch.tensor(prior_np, dtype=torch.float32)

    t0 = time_mod.time()
    per_fold = run_locv_with_weights_fixed(cache, vb_map, meta_map, prior_t, device)
    log(f"Gate trained once (5-seed x 15-fold): {time_mod.time()-t0:.0f}s")

    results = {}
    all_pred_rows = []
    for alpha_max in ALPHA_ARMS:
        arm_name = f"flatten_a{alpha_max:.1f}"
        rows = []
        for (seed, tc), d in per_fold.items():
            w_flat = flatten_weights(d["w"], d["rp"], alpha_max)
            y_flat = (w_flat * d["P"]).sum(axis=1)
            for i, r in enumerate(d["runs"]):
                rows.append({"model": arm_name, "seed": seed, "case": tc, "run": r,
                            "vb_true": float(d["y_true"][i]), "vb_pred": float(y_flat[i]),
                            "observed": (tc, r) not in NON_OBSERVED_RUNS})
        seed_rmses = [macro_rmse([r for r in rows if r["seed"] == seed]) for seed in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta = mu - I23_S2_LEAKY_RMSE
        log(f"  [{arm_name}] RMSE={mu:.6f}±{sd:.6f}  Δ_S2leaky={delta:+.6f}")
        results[arm_name] = {"alpha_max": alpha_max, "rmse_mean": mu, "rmse_std": sd,
                             "seed_rmses": seed_rmses, "delta_s2_leaky": delta}
        all_pred_rows.extend(rows)

    pred_df = pd.DataFrame(all_pred_rows)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:14s} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  Δ_S2leaky={r['delta_s2_leaky']:+.6f}{star}")

    metrics_all = locv_metrics_from_predictions(pred_df)
    metrics_no1 = locv_metrics_excluding_case1(pred_df)
    metrics_all.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    metrics_no1.to_csv(out / "metrics" / "locv_metrics_case1_excluded.csv", index=False)
    plot_case_trajectories(pred_df, out / "figures", title="I23_S3: A9(a) causal fix (alpha arms)")

    summary = {
        "experiment": "I23_S3_runpos_causal_fix",
        "results": results, "best_arm": best_arm, "i23_s2_leaky_ref": I23_S2_LEAKY_RMSE,
        "b_issue_fixed": False,
        "elapsed_s": time_mod.time() - t0, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
