#!/usr/bin/env python3
"""Group-level RS/RI ensemble revisit for the I16_S7 leakage-free pool.

Two analyses are produced:
1. Group-level stacking: treat RS_mean and RI_mean as two experts, then train a
   LOCV meta model.  A variance/meta version adds RS/RI disagreement features.
2. Group-prior sweep: evaluate fixed RS-total weights and inverse-std
   confidence weights, including the proposed 10/13 RS vs 3/13 RI prior.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE,
    META_FEATURES,
    preprocess,
)

RS_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN"]
RI_MODELS = [m for m in pool.ALL_MODELS if m not in RS_MODELS]
SEEDS = [0, 1, 2, 3, 4]
PROPOSED_ALPHA = 10.0 / 13.0
RIDGE_ALPHAS = np.logspace(-4, 4, 33)


def macro_rmse(df: pd.DataFrame, pred_col: str = "vb_pred") -> tuple[float, pd.DataFrame]:
    rows: list[dict] = []
    for case_id, g in df[df["observed"]].groupby("case", sort=True):
        rows.append(
            {
                "case": int(case_id),
                "case_rmse": float(np.sqrt(mean_squared_error(g["vb_true"], g[pred_col]))),
                "n_obs": int(len(g)),
            }
        )
    per_case = pd.DataFrame(rows)
    return float(per_case["case_rmse"].mean()), per_case


def summarize_prediction_frame(df: pd.DataFrame, model_name: str) -> dict:
    seed_rows: list[dict] = []
    case_frames: list[pd.DataFrame] = []
    for seed, g in df.groupby("seed", sort=True):
        rmse, per_case = macro_rmse(g)
        seed_rows.append({"model": model_name, "seed": int(seed), "macro_rmse": rmse})
        per_case.insert(0, "seed", int(seed))
        per_case.insert(0, "model", model_name)
        case_frames.append(per_case)
    seed_df = pd.DataFrame(seed_rows)
    return {
        "model": model_name,
        "rmse_mean": float(seed_df["macro_rmse"].mean()),
        "rmse_std": float(seed_df["macro_rmse"].std(ddof=0)),
        "seed_df": seed_df,
        "case_df": pd.concat(case_frames, ignore_index=True),
    }


def build_group_df(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (seed, case_id, run_id), g in raw.groupby(["seed", "case", "run"], sort=True):
        preds = {str(r.model): float(r.vb_pred) for r in g.itertuples(index=False)}
        if not all(m in preds for m in RS_MODELS + RI_MODELS):
            continue
        rs = np.array([preds[m] for m in RS_MODELS], dtype=float)
        ri = np.array([preds[m] for m in RI_MODELS], dtype=float)
        rec = {
            "seed": int(seed),
            "case": int(case_id),
            "run": int(run_id),
            "vb_true": float(g["vb_true"].iloc[0]),
            "observed": bool(g["observed"].iloc[0]),
            "rs_mean": float(rs.mean()),
            "ri_mean": float(ri.mean()),
            "rs_std": float(rs.std(ddof=0)),
            "ri_std": float(ri.std(ddof=0)),
            "rs_min": float(rs.min()),
            "rs_max": float(rs.max()),
            "ri_min": float(ri.min()),
            "ri_max": float(ri.max()),
        }
        rec["signed_gap_rs_minus_ri"] = rec["rs_mean"] - rec["ri_mean"]
        rec["abs_gap_rs_ri"] = abs(rec["signed_gap_rs_minus_ri"])
        rec["std_gap_rs_minus_ri"] = rec["rs_std"] - rec["ri_std"]
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["seed", "case", "run"]).reset_index(drop=True)


def attach_runpos_and_meta(group_df: pd.DataFrame) -> pd.DataFrame:
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)

    meta_map = {
        int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
        for r in proc_clean.itertuples(index=False)
    }
    runpos: dict[tuple[int, int], float] = {}
    for case_id, g in proc_clean.groupby("case"):
        runs = sorted(int(r) for r in g["run"])
        for i, run_id in enumerate(runs):
            runpos[(int(case_id), run_id)] = i / (len(runs) - 1) if len(runs) > 1 else 0.0

    out = group_df.copy()
    out["runpos"] = [runpos.get((int(r.case), int(r.run)), 0.0) for r in out.itertuples(index=False)]
    for i, mf in enumerate(META_FEATURES):
        out[f"meta_{mf}"] = [meta_map[int(r.case)][i] for r in out.itertuples(index=False)]
    return out


def prediction_from_alpha(group_df: pd.DataFrame, alpha: float, model_name: str) -> pd.DataFrame:
    out = group_df[["seed", "case", "run", "vb_true", "observed"]].copy()
    out["vb_pred"] = alpha * group_df["rs_mean"] + (1.0 - alpha) * group_df["ri_mean"]
    out["model"] = model_name
    return out[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]]


def prediction_from_inverse_std(
    group_df: pd.DataFrame,
    alpha: float,
    power: float,
    eps: float,
    model_name: str,
) -> pd.DataFrame:
    rs_conf = 1.0 / np.power(group_df["rs_std"].to_numpy(float) + eps, power)
    ri_conf = 1.0 / np.power(group_df["ri_std"].to_numpy(float) + eps, power)
    rs_w = alpha * rs_conf
    ri_w = (1.0 - alpha) * ri_conf
    denom = rs_w + ri_w
    w_rs = np.divide(rs_w, denom, out=np.zeros_like(rs_w), where=denom > 0)

    out = group_df[["seed", "case", "run", "vb_true", "observed"]].copy()
    out["vb_pred"] = w_rs * group_df["rs_mean"].to_numpy(float) + (1.0 - w_rs) * group_df["ri_mean"].to_numpy(float)
    out["model"] = model_name
    out["effective_rs_weight"] = w_rs
    return out[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed", "effective_rs_weight"]]


def run_fixed_alpha_sweep(group_df: pd.DataFrame, alphas: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []
    keep_alphas = {0.0, 0.5, PROPOSED_ALPHA, 1.0}
    for alpha in alphas:
        pred = prediction_from_alpha(group_df, float(alpha), f"group_fixed_alpha_{alpha:.6f}")
        summary = summarize_prediction_frame(pred, "fixed_alpha")
        rows.append(
            {
                "method": "fixed_alpha",
                "alpha_rs_total": float(alpha),
                "power": 0.0,
                "eps": np.nan,
                "rmse_mean": summary["rmse_mean"],
                "rmse_std": summary["rmse_std"],
            }
        )
        if any(abs(float(alpha) - k) < 1e-12 for k in keep_alphas):
            pred_frames.append(pred)
    return pd.DataFrame(rows).sort_values("rmse_mean").reset_index(drop=True), pd.concat(pred_frames, ignore_index=True)


def run_inverse_std_sweep(
    group_df: pd.DataFrame,
    alphas: np.ndarray,
    powers: list[float],
    eps_values: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    best_pred: pd.DataFrame | None = None
    best_rmse = float("inf")
    proposed_pred_frames: list[pd.DataFrame] = []
    for power in powers:
        for eps in eps_values:
            for alpha in alphas:
                pred = prediction_from_inverse_std(
                    group_df,
                    float(alpha),
                    float(power),
                    float(eps),
                    f"group_invstd_alpha_{alpha:.6f}_p{power:g}_eps{eps:g}",
                )
                summary = summarize_prediction_frame(pred.drop(columns=["effective_rs_weight"]), "inverse_std")
                row = {
                    "method": "inverse_std",
                    "alpha_rs_total": float(alpha),
                    "power": float(power),
                    "eps": float(eps),
                    "rmse_mean": summary["rmse_mean"],
                    "rmse_std": summary["rmse_std"],
                    "effective_rs_weight_mean": float(pred[pred["observed"]]["effective_rs_weight"].mean()),
                    "effective_rs_weight_std": float(pred[pred["observed"]]["effective_rs_weight"].std(ddof=0)),
                }
                rows.append(row)
                if row["rmse_mean"] < best_rmse:
                    best_rmse = row["rmse_mean"]
                    best_pred = pred.copy()
                if abs(float(alpha) - PROPOSED_ALPHA) < 1e-12:
                    proposed_pred_frames.append(pred.copy())
    assert best_pred is not None
    return pd.DataFrame(rows).sort_values("rmse_mean").reset_index(drop=True), pd.concat([best_pred] + proposed_pred_frames, ignore_index=True)


def run_group_stacker(group_df: pd.DataFrame, feature_cols: list[str], model_name: str) -> pd.DataFrame:
    rows: list[dict] = []
    for seed in SEEDS:
        seed_df = group_df[group_df["seed"] == seed].copy()
        for test_case in CASE_SCOPE:
            train = seed_df[seed_df["case"] != test_case]
            test = seed_df[seed_df["case"] == test_case].copy()
            if train.empty or test.empty:
                continue
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
            model.fit(train[feature_cols].to_numpy(float), train["vb_true"].to_numpy(float))
            pred = model.predict(test[feature_cols].to_numpy(float))
            for row, y_hat in zip(test.itertuples(index=False), pred):
                rows.append(
                    {
                        "model": model_name,
                        "seed": int(row.seed),
                        "case": int(row.case),
                        "run": int(row.run),
                        "vb_true": float(row.vb_true),
                        "vb_pred": float(y_hat),
                        "observed": bool(row.observed),
                    }
                )
    return pd.DataFrame(rows).sort_values(["model", "seed", "case", "run"]).reset_index(drop=True)


def _train_macro_for_alpha(train: pd.DataFrame, alpha: float, observed_only: bool) -> float:
    tmp = train.copy()
    tmp["vb_pred"] = alpha * tmp["rs_mean"] + (1.0 - alpha) * tmp["ri_mean"]
    if observed_only:
        tmp = tmp[tmp["observed"]].copy()
    values = []
    for _, g in tmp.groupby("case", sort=True):
        if len(g):
            values.append(float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"]))))
    return float(np.mean(values)) if values else float("inf")


def run_constrained_alpha_stacker(
    group_df: pd.DataFrame,
    alpha_grid: np.ndarray,
    model_name: str,
    observed_only_train: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    alpha_rows: list[dict] = []
    for seed in SEEDS:
        seed_df = group_df[group_df["seed"] == seed].copy()
        for test_case in CASE_SCOPE:
            train = seed_df[seed_df["case"] != test_case]
            test = seed_df[seed_df["case"] == test_case].copy()
            if train.empty or test.empty:
                continue
            scores = np.array([_train_macro_for_alpha(train, float(a), observed_only_train) for a in alpha_grid])
            best_alpha = float(alpha_grid[int(np.argmin(scores))])
            alpha_rows.append(
                {
                    "model": model_name,
                    "seed": int(seed),
                    "test_case": int(test_case),
                    "alpha_rs_total": best_alpha,
                    "train_macro_rmse": float(scores.min()),
                    "observed_only_train": bool(observed_only_train),
                }
            )
            pred = best_alpha * test["rs_mean"].to_numpy(float) + (1.0 - best_alpha) * test["ri_mean"].to_numpy(float)
            for row, y_hat in zip(test.itertuples(index=False), pred):
                rows.append(
                    {
                        "model": model_name,
                        "seed": int(row.seed),
                        "case": int(row.case),
                        "run": int(row.run),
                        "vb_true": float(row.vb_true),
                        "vb_pred": float(y_hat),
                        "observed": bool(row.observed),
                    }
                )
    return (
        pd.DataFrame(rows).sort_values(["model", "seed", "case", "run"]).reset_index(drop=True),
        pd.DataFrame(alpha_rows).sort_values(["model", "seed", "test_case"]).reset_index(drop=True),
    )


def seed_mean_summary(pred_df: pd.DataFrame, model_name: str) -> dict:
    seed_mean = (
        pred_df.groupby(["model", "case", "run"], as_index=False)
        .agg(vb_true=("vb_true", "first"), observed=("observed", "first"), vb_pred=("vb_pred", "mean"))
    )
    rmse, per_case = macro_rmse(seed_mean)
    return {"model": model_name, "seedmean_rmse": rmse, "seedmean_per_case": per_case}


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "analysis" / f"{ts}_i16_group_stack_and_sweep"
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    raw = pool.load_pool_df()
    group_df = attach_runpos_and_meta(build_group_df(raw))
    meta_cols = [f"meta_{mf}" for mf in META_FEATURES]

    alpha_grid = np.array(sorted(set(np.linspace(0.0, 1.0, 101).round(8).tolist() + [PROPOSED_ALPHA])))
    fixed_sweep, fixed_key_preds = run_fixed_alpha_sweep(group_df, alpha_grid)
    invstd_sweep, invstd_key_preds = run_inverse_std_sweep(
        group_df,
        alpha_grid,
        powers=[0.5, 1.0, 2.0],
        eps_values=[0.001, 0.005, 0.01, 0.02, 0.05],
    )

    stack_means_cols = ["rs_mean", "ri_mean"]
    stack_var_cols = [
        "rs_mean",
        "ri_mean",
        "rs_std",
        "ri_std",
        "signed_gap_rs_minus_ri",
        "abs_gap_rs_ri",
        "std_gap_rs_minus_ri",
        "runpos",
        *meta_cols,
    ]
    stack_means = run_group_stacker(group_df, stack_means_cols, "group_stack_ridge_means")
    stack_varmeta = run_group_stacker(group_df, stack_var_cols, "group_stack_ridge_varmeta")
    stack_alpha_obs, stack_alpha_obs_details = run_constrained_alpha_stacker(
        group_df,
        alpha_grid,
        "group_stack_constrained_alpha_observed_train",
        observed_only_train=True,
    )
    stack_alpha_all, stack_alpha_all_details = run_constrained_alpha_stacker(
        group_df,
        alpha_grid,
        "group_stack_constrained_alpha_all_train",
        observed_only_train=False,
    )

    method_summaries: list[dict] = []
    method_seed_frames: list[pd.DataFrame] = []
    method_case_frames: list[pd.DataFrame] = []
    for name, pred in [
        ("group_mean_rs_only", prediction_from_alpha(group_df, 1.0, "group_mean_rs_only")),
        ("group_mean_ri_only", prediction_from_alpha(group_df, 0.0, "group_mean_ri_only")),
        ("group_fixed_alpha_10_13", prediction_from_alpha(group_df, PROPOSED_ALPHA, "group_fixed_alpha_10_13")),
        ("group_stack_constrained_alpha_observed_train", stack_alpha_obs),
        ("group_stack_constrained_alpha_all_train", stack_alpha_all),
        ("group_stack_ridge_means", stack_means),
        ("group_stack_ridge_varmeta", stack_varmeta),
    ]:
        s = summarize_prediction_frame(pred, name)
        sm = seed_mean_summary(pred, name)
        method_summaries.append(
            {
                "model": name,
                "rmse_mean": s["rmse_mean"],
                "rmse_std": s["rmse_std"],
                "seedmean_rmse": sm["seedmean_rmse"],
            }
        )
        method_seed_frames.append(s["seed_df"])
        method_case_frames.append(s["case_df"])

    best_fixed = fixed_sweep.iloc[0].to_dict()
    proposed_fixed = fixed_sweep[np.isclose(fixed_sweep["alpha_rs_total"], PROPOSED_ALPHA)].iloc[0].to_dict()
    best_invstd = invstd_sweep.iloc[0].to_dict()
    proposed_invstd_best = invstd_sweep[np.isclose(invstd_sweep["alpha_rs_total"], PROPOSED_ALPHA)].iloc[0].to_dict()

    summary = {
        "analysis": "i16_group_stack_and_sweep",
        "pool": "I16_S7 leakage-free 13-model best-prediction pool",
        "rs_models": RS_MODELS,
        "ri_models": RI_MODELS,
        "proposed_alpha_rs_total": PROPOSED_ALPHA,
        "proposed_alpha_ri_total": 1.0 - PROPOSED_ALPHA,
        "proposed_per_model_weight": {
            "rs_each": PROPOSED_ALPHA / len(RS_MODELS),
            "ri_each": (1.0 - PROPOSED_ALPHA) / len(RI_MODELS),
            "rs_to_ri_per_model_ratio": (PROPOSED_ALPHA / len(RS_MODELS)) / ((1.0 - PROPOSED_ALPHA) / len(RI_MODELS)),
        },
        "method_summary": sorted(method_summaries, key=lambda x: x["rmse_mean"]),
        "constrained_alpha_observed_train": {
            "alpha_mean": float(stack_alpha_obs_details["alpha_rs_total"].mean()),
            "alpha_std": float(stack_alpha_obs_details["alpha_rs_total"].std(ddof=0)),
            "alpha_min": float(stack_alpha_obs_details["alpha_rs_total"].min()),
            "alpha_max": float(stack_alpha_obs_details["alpha_rs_total"].max()),
        },
        "constrained_alpha_all_train": {
            "alpha_mean": float(stack_alpha_all_details["alpha_rs_total"].mean()),
            "alpha_std": float(stack_alpha_all_details["alpha_rs_total"].std(ddof=0)),
            "alpha_min": float(stack_alpha_all_details["alpha_rs_total"].min()),
            "alpha_max": float(stack_alpha_all_details["alpha_rs_total"].max()),
        },
        "fixed_alpha_best": best_fixed,
        "fixed_alpha_at_10_13": proposed_fixed,
        "inverse_std_best": best_invstd,
        "inverse_std_best_at_10_13": proposed_invstd_best,
        "output_dir": str(out),
    }

    group_df.to_csv(data_dir / "group_features_by_seed_case_run.csv", index=False)
    fixed_sweep.to_csv(data_dir / "fixed_alpha_sweep.csv", index=False)
    invstd_sweep.to_csv(data_dir / "inverse_std_sweep.csv", index=False)
    fixed_key_preds.to_csv(data_dir / "fixed_alpha_key_predictions.csv", index=False)
    invstd_key_preds.to_csv(data_dir / "inverse_std_key_predictions.csv", index=False)
    pd.concat([stack_means, stack_varmeta, stack_alpha_obs, stack_alpha_all], ignore_index=True).to_csv(
        data_dir / "group_stacker_predictions.csv",
        index=False,
    )
    pd.concat([stack_alpha_obs_details, stack_alpha_all_details], ignore_index=True).to_csv(
        data_dir / "constrained_alpha_by_fold.csv",
        index=False,
    )
    pd.DataFrame(method_summaries).sort_values("rmse_mean").to_csv(data_dir / "method_summary.csv", index=False)
    pd.concat(method_seed_frames, ignore_index=True).to_csv(data_dir / "method_seed_macro_rmse.csv", index=False)
    pd.concat(method_case_frames, ignore_index=True).to_csv(data_dir / "method_per_seed_case_rmse.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\nMethod summary:")
    print(pd.DataFrame(method_summaries).sort_values("rmse_mean").to_string(index=False))
    print("\nFixed alpha sweep top 10:")
    print(fixed_sweep.head(10).to_string(index=False))
    print("\nInverse-std sweep top 10:")
    print(invstd_sweep.head(10).to_string(index=False))
    print(f"\nEXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
