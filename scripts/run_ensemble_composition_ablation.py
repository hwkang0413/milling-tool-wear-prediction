#!/usr/bin/env python3
"""Ensemble composition ablation: does the ensemble need Run-level Sequential models?

Post-hoc re-combination of B1_S12's already-computed 16-model LOCV-15 predictions
(no retraining — each base model's held-out prediction was already produced under
proper leave-one-case-out training, so recombining them post-hoc stays LOCV-safe).
Isolates the contribution of *including* Run-level Sequential Approach models
(FeatGRU/FeatLSTM/FeatTCN/ReprGRU/ReprLSTM/WDCNN) in a simple **unweighted mean**
ensemble, by comparing three pool compositions:

  Run-independent-only : Ridge, RandomForest, XGBoost, SVR, FeatureMLP, BNN, GPR,
                          ElasticNet, Lasso, PLSR (10 models, no run-sequence modeling)
  Sequence-only         : FeatGRU, FeatLSTM, FeatTCN, ReprGRU, ReprLSTM, WDCNN (6 models)
  Full-pool (16)        : both groups combined (CarryForward excluded, matching I16's
                          pool definition)

Method (matches B5/B6_S1's E0 "mean ensemble" convention): each base model's
predictions are first averaged across its own seeds -> one prediction per (case, run)
per model; the ensemble prediction is then the unweighted mean across the models in
the given pool. Metrics use the standard protocol: observed-VB-only, per-case RMSE/R2/MAE
-> case-mean (scripts/_artifacts.compute_metrics).

This is a quick, no-training diagnostic — not (yet) a full experiment with its own
LOCV re-fit. It motivates a fuller planned ablation (see ledger.yaml
id=ensemble-composition-ablation): leave-one-model-out within each pool, and testing
whether a *weighted* combiner (e.g. I16's GatingNet) can close the gap for the
run-independent-only pool, or whether the gap is capacity-limited regardless of
combination method.

Output: experiments/eda/ensemble_composition_ablation/{timestamp}/
  metrics/composition_results.csv
  metrics/ensemble_predictions.csv   (per case/run/pool, for later reuse)
"""
from __future__ import annotations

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

SOURCE_PREDICTIONS = (ROOT / "experiments/executions/class_B/B1/S12/"
                      "2026-07-06_161520_all16_3stat_official_baseline/metrics/predictions.csv")

SEQUENCE_MODELS = ["FeatGRU", "FeatLSTM", "FeatTCN", "ReprGRU", "ReprLSTM", "WDCNN"]
RUN_INDEPENDENT_MODELS = ["Ridge", "RandomForest", "XGBoost", "SVR", "FeatureMLP",
                          "BNN", "GPR", "ElasticNet", "Lasso", "PLSR"]
POOLS = {
    "run_independent_only": RUN_INDEPENDENT_MODELS,
    "sequence_only": SEQUENCE_MODELS,
    "full_pool_16": RUN_INDEPENDENT_MODELS + SEQUENCE_MODELS,
}


def seed_average(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """(model, case, run) seed-averaged predictions — matches B5/B6_S1's E0 method."""
    sub = df[df["model"].isin(models)]
    return (sub.groupby(["model", "case", "run"], as_index=False)
               .agg(vb_pred=("vb_pred", "mean"), vb_true=("vb_true", "first"),
                    observed=("observed", "first")))


def pool_ensemble(base: pd.DataFrame) -> pd.DataFrame:
    """Unweighted mean across models -> one ensemble prediction per (case, run)."""
    return (base.groupby(["case", "run"], as_index=False)
                .agg(vb_pred=("vb_pred", "mean"), vb_true=("vb_true", "first"),
                     observed=("observed", "first")))


def locv_metrics(ens: pd.DataFrame) -> dict:
    obs = ens[ens["observed"]]
    per_case = [compute_metrics(g["vb_true"], g["vb_pred"]) for _, g in obs.groupby("case")]
    return {
        "rmse": float(np.mean([m["rmse"] for m in per_case])),
        "r2": float(np.nanmean([m["r2"] for m in per_case])),
        "mae": float(np.mean([m["mae"] for m in per_case])),
        "n_cases": len(per_case),
    }


def best_single_model(df: pd.DataFrame, models: list[str]) -> tuple[str, float]:
    base = seed_average(df, models)
    scores = {}
    for m in models:
        sub = base[base["model"] == m]
        scores[m] = locv_metrics(sub)["rmse"]
    best = min(scores, key=scores.get)
    return best, scores[best]


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "eda" / "ensemble_composition_ablation" / ts
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SOURCE_PREDICTIONS)
    print(f"Loaded {SOURCE_PREDICTIONS}")

    rows = []
    all_ens_rows = []
    for pool_name, models in POOLS.items():
        base = seed_average(df, models)
        ens = pool_ensemble(base)
        ens["pool"] = pool_name
        all_ens_rows.append(ens)
        m = locv_metrics(ens)
        rows.append({"pool": pool_name, "n_models": len(models), "models": ",".join(models), **m})
        print(f"{pool_name:<22} n_models={len(models):>2}  RMSE={m['rmse']:.6f}  R2={m['r2']:.3f}")

    best_model, best_rmse = best_single_model(df, RUN_INDEPENDENT_MODELS + SEQUENCE_MODELS)
    rows.append({"pool": "best_single_model", "n_models": 1, "models": best_model,
                "rmse": best_rmse, "r2": float("nan"), "mae": float("nan"), "n_cases": 15})
    print(f"{'best_single_model':<22} n_models= 1  RMSE={best_rmse:.6f}  ({best_model})")

    res_df = pd.DataFrame(rows).sort_values("rmse")
    res_df.to_csv(out / "metrics" / "composition_results.csv", index=False)
    pd.concat(all_ens_rows, ignore_index=True).to_csv(out / "metrics" / "ensemble_predictions.csv", index=False)

    print(f"\nSaved:\n  {out / 'metrics' / 'composition_results.csv'}\n"
          f"  {out / 'metrics' / 'ensemble_predictions.csv'}")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
