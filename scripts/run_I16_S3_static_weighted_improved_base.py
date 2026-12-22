#!/usr/bin/env python3
"""I16_S3: Static prior-weighted ensemble (no GatingNet training, no KL) with improved
FeatLSTM/FeatGRU base models (I1_S10 Absmax-only + Noise Aug alpha=0.10).

I16_S1 trained a GatingNet regularized toward a formula-based prior
(prior_i = softmax(-RMSE_i / tau)) via KL(w||prior), achieving 0.080965 at tau=0.007
with the *old* honest all-time-best FeatLSTM/FeatGRU (IMMD+MonoReg 0.084666 / MonoReg
0.085404, both pre-A5-change 4-stat/19-dim). This script asks two things at once:

  1. Does skipping the trained gate entirely and just using the static prior weights
     directly (no training, no KL loss — literally just softmax(-RMSE/tau) as fixed
     ensemble weights) come close to what the trained GatingNet achieved?
  2. What happens if FeatLSTM/FeatGRU in the pool are swapped for I1_S10's much
     stronger Absmax-only+NoiseAug(alpha=0.10) results (0.081749 / 0.082079,
     3-stat-era pool otherwise unchanged for the other 14 models)?

Method: reuse _i16_pool_cache.load_pool_df()'s 16-model honest pool (each model's
all-time-best predictions.csv), replace FeatLSTM/FeatGRU rows with I1_S10's
NoiseAug_a10 arm predictions, seed-average each model's predictions to one
(case, run) value (same convention as B5/B6_S1's E0 and I16 itself), then combine
with STATIC weights w_i = softmax(-RMSE_i/tau) — no gate network, no training, no KL
term. RMSE_i uses each model's documented all-time-best number (FeatLSTM/FeatGRU
updated to the I1_S10 values).

**Caveat (documented, not resolved by this script)**: the base numbers being combined
here (Absmax-only stat choice, alpha=0.10, and the tau sweep below) were all selected
using the *same* LOCV-15 fold set that also reports the numbers below — the same
selection-bias risk flagged for I1_S7-S10 and for I17's abandoned SFS track applies,
compounded across three selection axes now. Nothing here should be treated as an
official result until re-verified with a nested/held-out design.

Output: experiments/executions/class_I/I16/S3/{timestamp}_static_weighted_improved_base/
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import compute_metrics  # noqa: E402
from _i16_pool_cache import load_pool_df, ALL_MODELS, FAMILY_RMSE  # noqa: E402

I1_S10_PREDICTIONS = (ROOT / "experiments/executions/class_I/I1/S10/"
                      "2026-07-07_094526_absmax_noise_aug/metrics/predictions.csv")
I1_S10_NEW_RMSE = {"FeatLSTM": 0.081749, "FeatGRU": 0.082079}   # NoiseAug_a10 headline numbers
TAU_SWEEP = [0.005, 0.007, 0.01, 0.02, 0.05]
I16_S1_RMSE = 0.080965   # trained GatingNet+KL, tau=0.007, OLD FeatLSTM/FeatGRU
I20_RMSE = 0.080786      # PGA post-hoc on I16_S1


def seed_average(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    sub = df[df["model"].isin(models)]
    return (sub.groupby(["model", "case", "run"], as_index=False)
               .agg(vb_pred=("vb_pred", "mean"), vb_true=("vb_true", "first"),
                    observed=("observed", "first")))


def locv_metrics(ens: pd.DataFrame) -> dict:
    obs = ens[ens["observed"]]
    per_case = [compute_metrics(g["vb_true"], g["vb_pred"]) for _, g in obs.groupby("case")]
    return {"rmse": float(np.mean([m["rmse"] for m in per_case])),
            "r2": float(np.nanmean([m["r2"] for m in per_case])),
            "mae": float(np.mean([m["mae"] for m in per_case]))}


def static_weighted_ensemble(base: pd.DataFrame, models: list[str], rmse_dict: dict, tau: float):
    rmse = np.array([rmse_dict[m] for m in models])
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    w = w / w.sum()
    weights = dict(zip(models, w))
    wide = base.pivot_table(index=["case", "run"], columns="model", values="vb_pred")
    vb_true = base.groupby(["case", "run"])["vb_true"].first()
    observed = base.groupby(["case", "run"])["observed"].first()
    wsum = sum(wide[m] * weights[m] for m in models)
    ens = pd.DataFrame({"vb_pred": wsum, "vb_true": vb_true, "observed": observed}).reset_index()
    return locv_metrics(ens), weights


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/class_I/I16/S3" / f"{ts}_static_weighted_improved_base"
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    pool = load_pool_df()
    s10 = pd.read_csv(I1_S10_PREDICTIONS)
    lstm_new = s10[s10["model"] == "FeatLSTM::NoiseAug_a10"].copy(); lstm_new["model"] = "FeatLSTM"
    gru_new = s10[s10["model"] == "FeatGRU::NoiseAug_a10"].copy(); gru_new["model"] = "FeatGRU"
    cols = ["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]
    pool_swapped = pd.concat([pool[~pool["model"].isin(["FeatLSTM", "FeatGRU"])],
                              lstm_new[cols], gru_new[cols]], ignore_index=True)

    base = seed_average(pool_swapped, ALL_MODELS)
    family_rmse_updated = dict(FAMILY_RMSE)
    family_rmse_updated.update(I1_S10_NEW_RMSE)

    print("Per-model RMSE used for prior weights (table values, FeatLSTM/FeatGRU updated):")
    for m in ALL_MODELS:
        print(f"  {m:<12} {family_rmse_updated[m]:.6f}")

    rows = []
    for tau in TAU_SWEEP:
        m, w = static_weighted_ensemble(base, ALL_MODELS, family_rmse_updated, tau)
        rows.append({"tau": tau, **m, **{f"w_{k}": v for k, v in w.items()}})
        print(f"tau={tau:<6} RMSE={m['rmse']:.6f}  R2={m['r2']:.3f}")

    ens_simple = base.groupby(["case", "run"], as_index=False).agg(
        vb_pred=("vb_pred", "mean"), vb_true=("vb_true", "first"), observed=("observed", "first"))
    simple_metrics = locv_metrics(ens_simple)
    print(f"\nSimple unweighted mean (swapped pool, 16 models): RMSE={simple_metrics['rmse']:.6f}")
    print(f"Reference: I16_S1 trained GatingNet+KL (tau=0.007, old base) = {I16_S1_RMSE}")
    print(f"Reference: I20 (PGA on I16_S1) = {I20_RMSE}")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out / "metrics" / "static_weighted_tau_sweep.csv", index=False)
    best_row = res_df.loc[res_df["rmse"].idxmin()]

    summary = {
        "experiment": "I16_S3_static_weighted_improved_base",
        "method": "softmax(-RMSE/tau) static weights, NO GatingNet training, NO KL loss",
        "pool": ALL_MODELS,
        "swapped_models": {"FeatLSTM": "I1_S10 NoiseAug_a10 (Absmax-only+noise aug)",
                           "FeatGRU": "I1_S10 NoiseAug_a10 (Absmax-only+noise aug)"},
        "family_rmse_used": family_rmse_updated,
        "tau_sweep": res_df[["tau", "rmse", "r2", "mae"]].to_dict("records"),
        "best_tau": float(best_row["tau"]), "best_rmse": float(best_row["rmse"]),
        "simple_unweighted_mean_rmse": simple_metrics["rmse"],
        "reference_I16_S1_trained_gatingnet_old_base": I16_S1_RMSE,
        "reference_I20_pga": I20_RMSE,
        "caveat": ("Absmax stat choice, alpha=0.10, and this tau were all selected using "
                  "the same LOCV-15 fold set that also reports these numbers — same "
                  "selection-bias risk as I1_S7-S10 / I17 (abandoned). NOT an official "
                  "result until nested/held-out re-verification."),
    }
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest: tau={best_row['tau']} RMSE={best_row['rmse']:.6f}")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
