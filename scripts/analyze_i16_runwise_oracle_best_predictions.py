#!/usr/bin/env python3
"""Run-wise oracle routing over the I16_S7 best-prediction pool.

The pool is the leakage-free 13-model set from `_i16_pool_cache_leakagefree_3stat`:
each family contributes its best available prediction source/arm.  This script
uses ground-truth VB only as an oracle selector and reports the resulting upper
bound under the project's official observed-run macro RMSE.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402


def case_macro_rmse(df: pd.DataFrame, pred_col: str = "vb_pred") -> tuple[float, pd.DataFrame]:
    rows: list[dict] = []
    for case_id, g in df[df["observed"]].groupby("case", sort=True):
        rmse = float(np.sqrt(mean_squared_error(g["vb_true"], g[pred_col])))
        rows.append({"case": int(case_id), "case_rmse": rmse, "n_obs": int(len(g))})
    per_case = pd.DataFrame(rows)
    return float(per_case["case_rmse"].mean()), per_case


def summarize_models(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    for (model, seed, case_id), g in raw[raw["observed"]].groupby(["model", "seed", "case"], sort=True):
        rows.append(
            {
                "model": model,
                "seed": int(seed),
                "case": int(case_id),
                "case_rmse": float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"]))),
                "n_obs": int(len(g)),
            }
        )
    per_seed_case = pd.DataFrame(rows)
    seed_macro = (
        per_seed_case.groupby(["model", "seed"], as_index=False)
        .agg(macro_rmse=("case_rmse", "mean"))
        .sort_values(["macro_rmse", "model", "seed"])
    )
    summary = (
        seed_macro.groupby("model", as_index=False)
        .agg(mean=("macro_rmse", "mean"), std=("macro_rmse", "std"), best_seed=("seed", "first"))
        .sort_values("mean")
        .reset_index(drop=True)
    )
    return per_seed_case, summary


def runwise_oracle(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tmp = raw.copy()
    tmp["abs_error"] = (tmp["vb_pred"] - tmp["vb_true"]).abs()
    idx = tmp.groupby(["seed", "case", "run"], sort=True)["abs_error"].idxmin()
    selected = (
        tmp.loc[idx, ["seed", "case", "run", "observed", "vb_true", "model", "vb_pred", "abs_error"]]
        .rename(columns={"model": "selected_model", "vb_pred": "selected_vb_pred"})
        .sort_values(["seed", "case", "run"])
        .reset_index(drop=True)
    )

    seed_rows: list[dict] = []
    per_case_rows: list[pd.DataFrame] = []
    for seed, g in selected.groupby("seed", sort=True):
        macro, per_case = case_macro_rmse(g.rename(columns={"selected_vb_pred": "vb_pred"}), "vb_pred")
        seed_rows.append({"seed": int(seed), "macro_rmse": macro})
        per_case.insert(0, "seed", int(seed))
        per_case_rows.append(per_case)
    seed_macro = pd.DataFrame(seed_rows)
    per_seed_case = pd.concat(per_case_rows, ignore_index=True)
    return selected, seed_macro, per_seed_case


def seedmean_runwise_oracle(raw: pd.DataFrame) -> tuple[pd.DataFrame, float, pd.DataFrame]:
    seed_mean = (
        raw.groupby(["model", "case", "run"], as_index=False)
        .agg(vb_true=("vb_true", "first"), observed=("observed", "first"), vb_pred=("vb_pred", "mean"))
    )
    seed_mean["abs_error"] = (seed_mean["vb_pred"] - seed_mean["vb_true"]).abs()
    idx = seed_mean.groupby(["case", "run"], sort=True)["abs_error"].idxmin()
    selected = (
        seed_mean.loc[idx, ["case", "run", "observed", "vb_true", "model", "vb_pred", "abs_error"]]
        .rename(columns={"model": "selected_model", "vb_pred": "selected_vb_pred"})
        .sort_values(["case", "run"])
        .reset_index(drop=True)
    )
    macro, per_case = case_macro_rmse(selected.rename(columns={"selected_vb_pred": "vb_pred"}), "vb_pred")
    return selected, macro, per_case


def casewise_oracle(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    for (model, seed, case_id), g in raw[raw["observed"]].groupby(["model", "seed", "case"], sort=True):
        rows.append(
            {
                "model": model,
                "seed": int(seed),
                "case": int(case_id),
                "case_rmse": float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"]))),
                "n_obs": int(len(g)),
            }
        )
    per_seed_case = pd.DataFrame(rows)
    best = (
        per_seed_case.loc[per_seed_case.groupby(["seed", "case"])["case_rmse"].idxmin()]
        .sort_values(["seed", "case"])
        .reset_index(drop=True)
    )
    seed_macro = (
        best.groupby("seed", as_index=False)
        .agg(macro_rmse=("case_rmse", "mean"))
        .sort_values("seed")
        .reset_index(drop=True)
    )
    return best, seed_macro


def seedmean_casewise_oracle(raw: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    seed_mean = (
        raw.groupby(["model", "case", "run"], as_index=False)
        .agg(vb_true=("vb_true", "first"), observed=("observed", "first"), vb_pred=("vb_pred", "mean"))
    )
    rows: list[dict] = []
    for (model, case_id), g in seed_mean[seed_mean["observed"]].groupby(["model", "case"], sort=True):
        rows.append(
            {
                "model": model,
                "case": int(case_id),
                "case_rmse": float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"]))),
                "n_obs": int(len(g)),
            }
        )
    per_case = pd.DataFrame(rows)
    best = (
        per_case.loc[per_case.groupby("case")["case_rmse"].idxmin()]
        .sort_values("case")
        .reset_index(drop=True)
    )
    return best, float(best["case_rmse"].mean())


def selection_counts(selected: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    if group_cols is None:
        group_cols = []
    obs = selected[selected["observed"]].copy()
    counts = (
        obs.groupby(group_cols + ["selected_model"], as_index=False)
        .size()
        .rename(columns={"size": "n_selected_observed_runs"})
        .sort_values(group_cols + ["n_selected_observed_runs", "selected_model"], ascending=[True] * len(group_cols) + [False, True])
        .reset_index(drop=True)
    )
    total_cols = group_cols if group_cols else [lambda _: True]
    if group_cols:
        totals = counts.groupby(group_cols)["n_selected_observed_runs"].transform("sum")
    else:
        totals = counts["n_selected_observed_runs"].sum()
    counts["selection_share"] = counts["n_selected_observed_runs"] / totals
    return counts


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "analysis" / f"{ts}_i16_runwise_oracle_best_predictions"
    out.mkdir(parents=True, exist_ok=True)

    raw = pool.load_pool_df().copy()
    raw = raw[raw["model"].isin(pool.ALL_MODELS)].copy()
    raw["observed"] = raw["observed"].astype(bool)

    per_seed_case, model_summary = summarize_models(raw)
    selected, seed_macro, per_oracle_seed_case = runwise_oracle(raw)
    seedmean_selected, seedmean_macro, seedmean_per_case = seedmean_runwise_oracle(raw)
    casewise_best, casewise_seed_macro = casewise_oracle(raw)
    seedmean_casewise_best, seedmean_casewise_macro = seedmean_casewise_oracle(raw)

    rs_models = ["FeatLSTM", "FeatGRU", "FeatTCN"]
    rs_raw = raw[raw["model"].isin(rs_models)].copy()
    rs_selected, rs_seed_macro, _ = runwise_oracle(rs_raw)
    rs_seedmean_selected, rs_seedmean_macro, _ = seedmean_runwise_oracle(rs_raw)

    counts_seed = selection_counts(selected)
    counts_seed_case = selection_counts(selected, ["case"])
    counts_seedmean = selection_counts(seedmean_selected)
    counts_seedmean_case = selection_counts(seedmean_selected, ["case"])

    summary = {
        "analysis": "i16_runwise_oracle_best_predictions",
        "definition": "For each seed/case/run, select the model prediction with minimum absolute VB error; report observed-run case-macro RMSE.",
        "models": pool.ALL_MODELS,
        "family_rmse": pool.FAMILY_RMSE,
        "n_models": int(len(pool.ALL_MODELS)),
        "n_seeds": int(raw["seed"].nunique()),
        "n_case_runs_total": int(raw[["case", "run"]].drop_duplicates().shape[0]),
        "n_case_runs_observed": int(raw[raw["observed"]][["case", "run"]].drop_duplicates().shape[0]),
        "runwise_oracle_seed_macro_rmse_mean": float(seed_macro["macro_rmse"].mean()),
        "runwise_oracle_seed_macro_rmse_std": float(seed_macro["macro_rmse"].std(ddof=0)),
        "runwise_oracle_seed_macro_rmse_by_seed": {
            str(int(r.seed)): float(r.macro_rmse) for r in seed_macro.itertuples(index=False)
        },
        "seedmean_runwise_oracle_macro_rmse": float(seedmean_macro),
        "casewise_oracle_seed_macro_rmse_mean": float(casewise_seed_macro["macro_rmse"].mean()),
        "casewise_oracle_seed_macro_rmse_std": float(casewise_seed_macro["macro_rmse"].std(ddof=0)),
        "seedmean_casewise_oracle_macro_rmse": float(seedmean_casewise_macro),
        "rs3_runwise_oracle_seed_macro_rmse_mean": float(rs_seed_macro["macro_rmse"].mean()),
        "rs3_runwise_oracle_seed_macro_rmse_std": float(rs_seed_macro["macro_rmse"].std(ddof=0)),
        "rs3_seedmean_runwise_oracle_macro_rmse": float(rs_seedmean_macro),
        "best_single_model": {
            "model": str(model_summary.iloc[0]["model"]),
            "macro_rmse_mean": float(model_summary.iloc[0]["mean"]),
            "macro_rmse_std": float(model_summary.iloc[0]["std"]),
        },
        "output_dir": str(out),
    }

    raw.to_csv(out / "pool_predictions_raw.csv", index=False)
    per_seed_case.to_csv(out / "model_per_seed_case_rmse.csv", index=False)
    model_summary.to_csv(out / "model_macro_summary.csv", index=False)
    selected.to_csv(out / "runwise_oracle_selected_by_seed.csv", index=False)
    seed_macro.to_csv(out / "runwise_oracle_seed_macro_rmse.csv", index=False)
    per_oracle_seed_case.to_csv(out / "runwise_oracle_per_seed_case_rmse.csv", index=False)
    seedmean_selected.to_csv(out / "runwise_oracle_selected_seedmean.csv", index=False)
    seedmean_per_case.to_csv(out / "runwise_oracle_seedmean_per_case_rmse.csv", index=False)
    casewise_best.to_csv(out / "casewise_oracle_best_by_seed_case.csv", index=False)
    casewise_seed_macro.to_csv(out / "casewise_oracle_seed_macro_rmse.csv", index=False)
    seedmean_casewise_best.to_csv(out / "casewise_oracle_best_seedmean.csv", index=False)
    rs_selected.to_csv(out / "rs3_runwise_oracle_selected_by_seed.csv", index=False)
    rs_seed_macro.to_csv(out / "rs3_runwise_oracle_seed_macro_rmse.csv", index=False)
    rs_seedmean_selected.to_csv(out / "rs3_runwise_oracle_selected_seedmean.csv", index=False)
    counts_seed.to_csv(out / "runwise_oracle_selection_counts_by_seedpool.csv", index=False)
    counts_seed_case.to_csv(out / "runwise_oracle_selection_counts_by_case_seedpool.csv", index=False)
    counts_seedmean.to_csv(out / "runwise_oracle_selection_counts_seedmean.csv", index=False)
    counts_seedmean_case.to_csv(out / "runwise_oracle_selection_counts_by_case_seedmean.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\nSeed-wise run oracle:")
    print(seed_macro.to_string(index=False))
    print("\nSeed-mean run oracle per case:")
    print(seedmean_per_case.to_string(index=False))
    print("\nObserved-run model selection counts (seed-wise oracle pool):")
    print(counts_seed.to_string(index=False))
    print(f"\nEXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
