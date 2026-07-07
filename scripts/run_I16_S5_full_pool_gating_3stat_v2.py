#!/usr/bin/env python3
"""I16_S5: Full-Pool Prior-KL GatingNet Ensemble, current A5 (3-stat_nomean) + C7R8,
with I14_S4/I15_S5 also re-run for all 3 Run-sequential models.

I16_S4(2026-07-07) swapped in B1_S12's plain FeatLSTM/FeatGRU (no MonoReg/IMMD) because
I14/I15 hadn't been re-run yet — that caused a large regression (0.093046) driven by the
loss of the MonoReg/IMMD enhancement, not by 3-stat itself (documented in I16_S4's ledger
note). This script closes that gap: I14_S4 (MonoReg-only) and I15_S5 (IMMD+MonoReg) were
just re-run under 3-stat+C7R8 for all 3 Run-sequential models (FeatLSTM/FeatGRU/FeatTCN —
FeatTCN newly included this time, at the user's explicit request reversing I14/I15's
original "FeatTCN excluded" scope). For each model, I15_S5 (IMMD+MonoReg) wins uniformly:
  FeatLSTM=0.084566 (vs I14_S4=0.086352, B1_S12=0.093037)
  FeatGRU =0.086302 (vs I14_S4=0.088233, B1_S12=0.096631)
  FeatTCN =0.091663 (vs I14_S4=0.099789, I8_S4 =0.102023)

10 ML/DL-Tab models stay from I5_S2 (unchanged from S4). ReprGRU/ReprLSTM/WDCNN stay
unchanged (I3 pretext roots still outside this redo's scope).

Everything else (GatingNet architecture, prior formula, tau sweep, lambda_KL=1.0, 5-seed)
imported directly from run_I16_S1_full_pool_gating.py, untouched.

Reference: I16_S1 (original pool, pre-A5-change) = 0.080965 at tau=0.007.
Reference: I16_S4 (3-stat, plain FeatLSTM/FeatGRU, no MonoReg/IMMD) = 0.093046 (regression).

Output: experiments/executions/class_I/I16/S5/{timestamp}_full_pool_gating_3stat_v2/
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
import _i16_pool_cache_3stat_v2 as pool3  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
from run_I16_S1_full_pool_gating import (  # noqa: E402
    GatingNet, GATE_CFG, LAMBDA_KL, PRIOR_ARMS, SEEDS, I11_RMSE, ORACLE_16,
    make_feature, train_gate, predict_gate, build_cache, run_locv, macro_rmse_df,
)


def compute_prior_3stat(tau: float) -> np.ndarray:
    rmse = np.array([pool3.FAMILY_RMSE[m] for m in pool3.ALL_MODELS])
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S5" / f"{ts}_full_pool_gating_3stat_v2"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S5: Full-Pool Prior-KL GatingNet, A5(3-stat)+C7R8, with I14_S4/I15_S5 seq models ===")
    log(f"ALL_MODELS ({pool3.N_BASE}): {pool3.ALL_MODELS}")
    log(f"lambda_kl={LAMBDA_KL}  I16_S1(orig pool)=0.080965  I16_S4(plain seq, regression)=0.093046  "
        f"I11={I11_RMSE}  oracle_16={ORACLE_16}")
    log(f"FAMILY_RMSE: {pool3.FAMILY_RMSE}")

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
    log(f"\n  I16_S1(original pool)              = 0.080965")
    log(f"  I16_S4(3-stat, plain seq, regression) = 0.093046")
    log(f"  I11(current official best)         = {I11_RMSE:.6f}")
    log(f"  oracle-16(상한)                      = {ORACLE_16:.6f}")

    plot_case_trajectories(pred_df, out / "figures",
                           title="I16_S5: Full-Pool GatingNet (3-stat+C7R8+I14/I15 seq models)")

    summary = {
        "experiment": "I16_S5_full_pool_gating_3stat_v2",
        "models": pool3.ALL_MODELS, "n_base": pool3.N_BASE, "lambda_kl": LAMBDA_KL,
        "family_rmse": pool3.FAMILY_RMSE,
        "unchanged_models_caveat": list(pool3.UNCHANGED_SOURCES),
        "results": results, "best_arm": best_arm,
        "i16_s1_ref": 0.080965, "i16_s4_ref": 0.093046, "i11_ref": I11_RMSE, "oracle_16": ORACLE_16,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
