#!/usr/bin/env python3
"""I16_S4: Full-Pool Prior-KL GatingNet Ensemble, current A5 (3-stat_nomean) + EXTRAPOLATED_RUNS.

I16_S1(2026-07-01) combined 16 models' all-time-best predictions via a prior-KL
GatingNet, achieving RMSE=0.080965 at tau=0.007 — but its FeatLSTM/FeatGRU/ML-noise-aug
components predate both the A5 3-stat_nomean conversion (2026-07-06) and, for most of
the ML models, the EXTRAPOLATED_RUNS/C7R8 Baseline Protocol adoption (2026-07-02).

This script re-runs I16 with those pieces updated to the current official protocol:
  - FeatLSTM/FeatGRU: B1_S12 (confirmed 3-stat + C7R8 official baseline: 0.093037/0.096631)
  - 10 ML/DL-Tab noise-aug models (Ridge/RandomForest/XGBoost/SVR/Lasso/ElasticNet/PLSR/
    GPR/FeatureMLP/BNN): I5_S2 (3-stat + C7R8 re-run of I5_S1), same arm identifier per
    model as the original pool (no re-selection of "best alpha" — that would reintroduce
    a selection-bias step not authorized by "change nothing but A5+C7R8")
  - FeatTCN, ReprGRU, ReprLSTM, WDCNN: UNCHANGED — their roots (I8 HPO, I3 pretext) were
    not part of this pass's ordered scope ([B4, I5, I16]), so they remain pre-A5-change/
    A5-exempt. This is a documented limitation of this specific re-run, not an omission.

Everything else (GatingNet architecture, prior formula prior_i=softmax(-RMSE_i/tau),
tau sweep, lambda_KL=1.0, 5-seed) is imported directly from
run_I16_S1_full_pool_gating.py and left untouched.

Reference: I16_S1 (old pool) = 0.080965 at tau=0.007 (Delta_I11=-0.002094).

Output: experiments/executions/class_I/I16/S4/{timestamp}_full_pool_gating_3stat/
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
import _i16_pool_cache_3stat as pool3  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
from run_I16_S1_full_pool_gating import (  # noqa: E402
    GatingNet, GATE_CFG, LAMBDA_KL, PRIOR_ARMS, SEEDS, I11_RMSE, ORACLE_16,
    make_feature, train_gate, predict_gate, build_cache, run_locv, macro_rmse_df,
)

I5_S2_PREDICTIONS = None   # set via --i5-s2-path CLI arg before running (non-smoke)


def compute_prior_3stat(tau: float) -> np.ndarray:
    rmse = np.array([pool3.FAMILY_RMSE[m] for m in pool3.ALL_MODELS])
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--i5-s2-path", required=True,
                    help="path to I5_S2's metrics/predictions.csv (relative to repo root)")
    args = ap.parse_args()
    pool3.set_i5_s2_path(args.i5_s2_path)

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S4" / f"{ts}_full_pool_gating_3stat"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S4: Full-Pool Prior-KL GatingNet, current A5 (3-stat_nomean) + C7R8 ===")
    log(f"ALL_MODELS ({pool3.N_BASE}): {pool3.ALL_MODELS}")
    log(f"lambda_kl={LAMBDA_KL}  I16_S1(old pool)=0.080965  I11={I11_RMSE}  oracle_16={ORACLE_16}")
    if any(v is None for v in pool3.FAMILY_RMSE.values()):
        raise RuntimeError("pool3.FAMILY_RMSE has unfilled (None) entries — fill in I5_S2 arm "
                           "RMSEs before running (see script docstring / ledger note).")

    pool_df = pool3.load_pool_df()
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
    log(f"Device: {device} | GatingNet input_dim={pool3.N_BASE + 1 + 1 + len(META_FEATURES)}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for arm_name, tau in PRIOR_ARMS.items():
        prior_np = compute_prior_3stat(tau)
        log(f"\n[{arm_name}] tau={tau}  prior={dict(zip(pool3.ALL_MODELS, prior_np.round(3)))}")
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
    log(f"\n  I16_S1(old pool, pre-A5-change) = 0.080965")
    log(f"  I11(current official best)     = {I11_RMSE:.6f}")
    log(f"  oracle-16(상한)                  = {ORACLE_16:.6f}")

    plot_case_trajectories(pred_df, out / "figures", title="I16_S4: Full-Pool GatingNet (3-stat+C7R8, prior arms)")

    summary = {
        "experiment": "I16_S4_full_pool_gating_3stat",
        "models": pool3.ALL_MODELS, "n_base": pool3.N_BASE, "lambda_kl": LAMBDA_KL,
        "family_rmse": pool3.FAMILY_RMSE,
        "unchanged_models_caveat": list(pool3.UNCHANGED_SOURCES),
        "results": results, "best_arm": best_arm,
        "i16_s1_old_pool_ref": 0.080965, "i11_ref": I11_RMSE, "oracle_16": ORACLE_16,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
