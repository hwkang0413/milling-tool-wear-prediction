#!/usr/bin/env python3
"""Official I16 trajectory overlays without RS/RI averaging.

Creates:
  - RS-group model overlay (FeatLSTM/FeatGRU/FeatTCN)
  - RI-group model overlay (10 run-independent models)
  - All 13 base-model overlay
  - One case-grid trajectory figure per base model

Each case subplot uses an independent y-axis scale so Case 13 does not compress
the rest of the grid.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402

DEFAULT_ENSEMBLE = (
    ROOT
    / "experiments/executions/class_I/I16/S9/2026-07-09_102154_nested_leaveoneout_prior/metrics/predictions.csv"
)
DEFAULT_ENSEMBLE_MODEL = "prior_D_supersharp"

RS_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN"]
RI_MODELS = [m for m in pool.ALL_MODELS if m not in RS_MODELS]
MODEL_ORDER = RS_MODELS + RI_MODELS

MODEL_COLORS = {
    "FeatLSTM": "#1f77b4",
    "FeatGRU": "#2a6fbb",
    "FeatTCN": "#6aa0d8",
    "Ridge": "#8c564b",
    "RandomForest": "#9467bd",
    "XGBoost": "#d77b35",
    "SVR": "#ff7f0e",
    "Lasso": "#bcbd22",
    "ElasticNet": "#17becf",
    "PLSR": "#e377c2",
    "GPR": "#7f7f7f",
    "FeatureMLP": "#aec7e8",
    "BNN": "#ffbb78",
    "Official ensemble": "#5b3fbb",
}
MODEL_MARKERS = {
    "FeatLSTM": "o",
    "FeatGRU": "s",
    "FeatTCN": "^",
    "Ridge": "8",
    "RandomForest": "X",
    "XGBoost": "D",
    "SVR": "v",
    "Lasso": "*",
    "ElasticNet": "<",
    "PLSR": "p",
    "GPR": "h",
    "FeatureMLP": ">",
    "BNN": "P",
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def macro_rmse(seed_df: pd.DataFrame) -> float:
    case_rmses = [
        float(mean_squared_error(g["vb_true"], g["vb_pred"]) ** 0.5)
        for _, g in seed_df[seed_df["observed"]].groupby("case")
        if len(g)
    ]
    return float(np.mean(case_rmses)) if case_rmses else float("nan")


def load_base_long() -> pd.DataFrame:
    df = pool.load_pool_df().copy()
    df["series"] = df["model"]
    df["series_type"] = "base_model"
    df["group"] = np.where(df["model"].isin(RS_MODELS), "RS", "RI")
    return df[["series", "series_type", "group", "seed", "case", "run", "vb_true", "vb_pred", "observed"]]


def load_ensemble(ensemble_path: Path, ensemble_model: str) -> pd.DataFrame:
    df = pd.read_csv(_require(ensemble_path))
    df = df[df["model"] == ensemble_model].copy()
    if df.empty:
        raise ValueError(f"No rows for {ensemble_model!r} in {ensemble_path}")
    df["series"] = "Official ensemble"
    df["series_type"] = "official_ensemble"
    df["group"] = "All"
    return df[["series", "series_type", "group", "seed", "case", "run", "vb_true", "vb_pred", "observed"]]


def seed_mean(long: pd.DataFrame) -> pd.DataFrame:
    return (
        long.groupby(["series", "series_type", "group", "case", "run"], as_index=False)
        .agg(
            vb_true=("vb_true", "first"),
            vb_pred_mean=("vb_pred", "mean"),
            vb_pred_std=("vb_pred", "std"),
            observed=("observed", "first"),
            n_seed=("seed", "nunique"),
        )
        .sort_values(["case", "run", "series"])
        .reset_index(drop=True)
    )


def rmse_summary(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (series, series_type, group), g in long.groupby(["series", "series_type", "group"], sort=False):
        seed_rmses = [macro_rmse(s) for _, s in g.groupby("seed")]
        rows.append(
            {
                "series": series,
                "series_type": series_type,
                "group": group,
                "rmse_mean": float(np.mean(seed_rmses)),
                "rmse_std": float(np.std(seed_rmses)),
                "n_seed": len(seed_rmses),
            }
        )
    out = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(["Official ensemble"] + MODEL_ORDER)}
    out["order"] = out["series"].map(order).fillna(999).astype(int)
    return out.sort_values(["order", "series"]).drop(columns=["order"])


def truth_for_case(case_df: pd.DataFrame) -> pd.DataFrame:
    return (
        case_df.drop_duplicates(["case", "run"])[["run", "vb_true", "observed"]]
        .sort_values("run")
        .reset_index(drop=True)
    )


def set_case_ylim(ax: plt.Axes, case_df: pd.DataFrame, series: list[str], include_ensemble: bool) -> None:
    truth = truth_for_case(case_df)
    ys = [truth["vb_true"].to_numpy(float)]
    plot_series = list(series)
    if include_ensemble:
        plot_series.append("Official ensemble")
    for name in plot_series:
        sub = case_df[case_df["series"] == name]
        if len(sub):
            ys.append(sub["vb_pred_mean"].to_numpy(float))
    y = np.concatenate([v for v in ys if len(v)])
    lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
    pad = max(0.035, (hi - lo) * 0.12)
    ax.set_ylim(max(-0.08, lo - pad), hi + pad)


def plot_case_grid(
    mean_df: pd.DataFrame,
    series: list[str],
    out_path: Path,
    title: str,
    include_ensemble: bool = True,
    model_alpha: float = 0.9,
) -> None:
    cases = sorted(mean_df["case"].unique())
    ncols = 5
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10.5), sharey=False)
    axes = np.asarray(axes).reshape(-1)

    for ax, case in zip(axes, cases):
        case_all = mean_df[mean_df["case"] == case].sort_values("run")
        truth = truth_for_case(case_all)
        obs = truth[truth["observed"]]
        unobs = truth[~truth["observed"]]

        ax.plot(truth["run"], truth["vb_true"], color="#a3acba", lw=1.0, label="VB true")
        ax.scatter(obs["run"], obs["vb_true"], color="#111827", s=18, zorder=8, label="Observed VB")
        if len(unobs):
            ax.scatter(unobs["run"], unobs["vb_true"], facecolor="white", edgecolor="#9ca3af", s=16, zorder=7)

        for name in series:
            sub = case_all[case_all["series"] == name].sort_values("run")
            if sub.empty:
                continue
            ax.plot(
                sub["run"],
                sub["vb_pred_mean"],
                color=MODEL_COLORS.get(name, "#555555"),
                marker=MODEL_MARKERS.get(name, "o"),
                ms=2.6,
                lw=1.2,
                alpha=model_alpha,
                label=name,
            )

        if include_ensemble:
            ens = case_all[case_all["series"] == "Official ensemble"].sort_values("run")
            if len(ens):
                ax.plot(
                    ens["run"],
                    ens["vb_pred_mean"],
                    color=MODEL_COLORS["Official ensemble"],
                    marker="o",
                    ms=3.0,
                    lw=2.2,
                    alpha=0.95,
                    zorder=9,
                    label="Official ensemble",
                )

        set_case_ylim(ax, case_all, series, include_ensemble)
        ax.set_title(f"Case {int(case)}", fontsize=10)
        ax.grid(color="#e5e7eb", lw=0.7, alpha=0.8)
        ax.set_xlabel("Run", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)

    for ax in axes[len(cases):]:
        ax.axis("off")
    axes[0].set_ylabel("VB / Prediction", fontsize=10)

    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(legend_labels, legend_handles))
    wanted = ["Observed VB", "VB true"] + series + (["Official ensemble"] if include_ensemble else [])
    max_cols = min(6, max(1, len(wanted)))
    fig.legend(
        [by_label[k] for k in wanted if k in by_label],
        [k for k in wanted if k in by_label],
        loc="upper center",
        ncol=max_cols,
        frameon=True,
        bbox_to_anchor=(0.5, 0.995),
        fontsize=9,
    )
    fig.suptitle(title, y=1.03, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_all_models(mean_df: pd.DataFrame, out_path: Path) -> None:
    cases = sorted(mean_df["case"].unique())
    ncols = 5
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10.5), sharey=False)
    axes = np.asarray(axes).reshape(-1)

    for ax, case in zip(axes, cases):
        case_all = mean_df[mean_df["case"] == case].sort_values("run")
        truth = truth_for_case(case_all)
        obs = truth[truth["observed"]]
        unobs = truth[~truth["observed"]]
        ax.plot(truth["run"], truth["vb_true"], color="#a3acba", lw=1.0, label="VB true")
        ax.scatter(obs["run"], obs["vb_true"], color="#111827", s=18, zorder=8, label="Observed VB")
        if len(unobs):
            ax.scatter(unobs["run"], unobs["vb_true"], facecolor="white", edgecolor="#9ca3af", s=16, zorder=7)

        for name in MODEL_ORDER:
            sub = case_all[case_all["series"] == name].sort_values("run")
            if sub.empty:
                continue
            is_rs = name in RS_MODELS
            ax.plot(
                sub["run"],
                sub["vb_pred_mean"],
                color="#2f6fbb" if is_rs else "#d77b35",
                marker=MODEL_MARKERS.get(name, "o"),
                ms=2.2,
                lw=1.0 if is_rs else 0.85,
                alpha=0.48 if is_rs else 0.30,
                label="RS model" if is_rs else "RI model",
            )

        ens = case_all[case_all["series"] == "Official ensemble"].sort_values("run")
        if len(ens):
            ax.plot(
                ens["run"],
                ens["vb_pred_mean"],
                color=MODEL_COLORS["Official ensemble"],
                marker="o",
                ms=3.0,
                lw=2.35,
                alpha=0.95,
                zorder=9,
                label="Official ensemble",
            )

        set_case_ylim(ax, case_all, MODEL_ORDER, include_ensemble=True)
        ax.set_title(f"Case {int(case)}", fontsize=10)
        ax.grid(color="#e5e7eb", lw=0.7, alpha=0.8)
        ax.set_xlabel("Run", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)

    for ax in axes[len(cases):]:
        ax.axis("off")
    axes[0].set_ylabel("VB / Prediction", fontsize=10)
    handles = [
        plt.Line2D([0], [0], color="#111827", marker="o", lw=0, label="Observed VB"),
        plt.Line2D([0], [0], color="#a3acba", lw=1.0, label="VB true"),
        plt.Line2D([0], [0], color="#2f6fbb", lw=1.4, label="RS model"),
        plt.Line2D([0], [0], color="#d77b35", lw=1.4, label="RI model"),
        plt.Line2D([0], [0], color=MODEL_COLORS["Official ensemble"], lw=2.4, label="Official ensemble"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Official I16: All 13 Base Models Overlay + Official Ensemble", y=1.03, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--ensemble-model", default=DEFAULT_ENSEMBLE_MODEL)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiments/analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_i16_official_group_model_overlays",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    metrics_dir = out_dir / "metrics"
    fig_dir = out_dir / "figures"
    per_model_dir = fig_dir / "per_model"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    per_model_dir.mkdir(parents=True, exist_ok=True)

    base = load_base_long()
    ensemble = load_ensemble(args.ensemble, args.ensemble_model)
    long = pd.concat([ensemble, base], ignore_index=True)
    mean_df = seed_mean(long)
    summary = rmse_summary(long)

    long.to_csv(metrics_dir / "official_i16_model_overlay_predictions_long.csv", index=False)
    mean_df.to_csv(metrics_dir / "official_i16_model_overlay_seed_mean.csv", index=False)
    summary.to_csv(metrics_dir / "official_i16_model_overlay_rmse_summary.csv", index=False)

    plot_case_grid(
        mean_df,
        RS_MODELS,
        fig_dir / "official_i16_rs_models_overlay",
        "Official I16: RS Model Trajectory Overlay",
        include_ensemble=True,
        model_alpha=0.95,
    )
    plot_case_grid(
        mean_df,
        RI_MODELS,
        fig_dir / "official_i16_ri_models_overlay",
        "Official I16: RI Model Trajectory Overlay",
        include_ensemble=True,
        model_alpha=0.82,
    )
    plot_all_models(mean_df, fig_dir / "official_i16_all_13_models_overlay")

    for model in MODEL_ORDER:
        plot_case_grid(
            mean_df,
            [model],
            per_model_dir / f"{_safe_stem(model)}_trajectory",
            f"Official I16: {model} Trajectory",
            include_ensemble=True,
            model_alpha=0.95,
        )

    print(out_dir)


if __name__ == "__main__":
    main()
