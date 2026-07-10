#!/usr/bin/env python3
"""Overlay official I16 trajectories: RS, RI, individual models, and All ensemble.

Default official execution is the current ledger pointer for I16:
I16_S9 nested leave-one-out prior, best arm prior_D_supersharp.

Outputs:
  - RS/RI mean vs All ensemble case-grid overlay
  - 13 individual base models vs All ensemble case-grid overlay
  - seed-mean trajectory CSV
  - macro RMSE summary CSV
"""
from __future__ import annotations

import argparse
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

SERIES_ORDER = ["All ensemble", "RS mean", "RI mean"] + MODEL_ORDER
GROUP_COLORS = {
    "All ensemble": "#6f4eb5",
    "RS mean": "#2f6fbb",
    "RI mean": "#d77b35",
    "Truth": "#111827",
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


def macro_rmse(seed_df: pd.DataFrame, pred_col: str = "vb_pred") -> float:
    case_rmses = [
        float(mean_squared_error(g["vb_true"], g[pred_col]) ** 0.5)
        for _, g in seed_df[seed_df["observed"]].groupby("case")
        if len(g)
    ]
    return float(np.mean(case_rmses)) if case_rmses else float("nan")


def load_base_long() -> pd.DataFrame:
    df = pool.load_pool_df().copy()
    df["series"] = df["model"]
    df["series_type"] = "model"
    df["group"] = np.where(df["model"].isin(RS_MODELS), "RS", "RI")
    return df[["series", "series_type", "group", "seed", "case", "run", "vb_true", "vb_pred", "observed"]]


def load_ensemble(ensemble_path: Path, ensemble_model: str) -> pd.DataFrame:
    df = pd.read_csv(_require(ensemble_path))
    df = df[df["model"] == ensemble_model].copy()
    if df.empty:
        raise ValueError(f"No rows for ensemble model {ensemble_model!r} in {ensemble_path}")
    df["series"] = "All ensemble"
    df["series_type"] = "all_ensemble"
    df["group"] = "All"
    return df[["series", "series_type", "group", "seed", "case", "run", "vb_true", "vb_pred", "observed"]]


def make_group_means(base: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for label, models, group in [
        ("RS mean", RS_MODELS, "RS"),
        ("RI mean", RI_MODELS, "RI"),
    ]:
        sub = base[base["series"].isin(models)].copy()
        mean = (
            sub.groupby(["seed", "case", "run"], as_index=False)
            .agg(
                vb_true=("vb_true", "first"),
                vb_pred=("vb_pred", "mean"),
                observed=("observed", "first"),
            )
        )
        mean["series"] = label
        mean["series_type"] = "group_mean"
        mean["group"] = group
        frames.append(mean[["series", "series_type", "group", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    return pd.concat(frames, ignore_index=True)


def seed_mean(long: pd.DataFrame) -> pd.DataFrame:
    out = (
        long.groupby(["series", "series_type", "group", "case", "run"], as_index=False)
        .agg(
            vb_true=("vb_true", "first"),
            vb_pred_mean=("vb_pred", "mean"),
            vb_pred_std=("vb_pred", "std"),
            observed=("observed", "first"),
            n_seed=("seed", "nunique"),
        )
    )
    out["series_order"] = out["series"].map({s: i for i, s in enumerate(SERIES_ORDER)}).fillna(999).astype(int)
    return out.sort_values(["case", "run", "series_order", "series"]).drop(columns=["series_order"])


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
    df = pd.DataFrame(rows)
    df["series_order"] = df["series"].map({s: i for i, s in enumerate(SERIES_ORDER)}).fillna(999).astype(int)
    return df.sort_values(["series_order", "series"]).drop(columns=["series_order"])


def _truth_for_case(case_df: pd.DataFrame) -> pd.DataFrame:
    return (
        case_df.drop_duplicates(["case", "run"])[["run", "vb_true", "observed"]]
        .sort_values("run")
        .reset_index(drop=True)
    )


def plot_group_overlay(mean_df: pd.DataFrame, fig_dir: Path, title_suffix: str) -> None:
    cases = sorted(mean_df["case"].unique())
    ncols = 5
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10.5), sharey=True)
    axes = np.asarray(axes).reshape(-1)

    plot_series = ["All ensemble", "RS mean", "RI mean"]
    for ax, case in zip(axes, cases):
        case_all = mean_df[mean_df["case"] == case].sort_values("run")
        truth = _truth_for_case(case_all)
        obs = truth[truth["observed"]]
        unobs = truth[~truth["observed"]]
        ax.plot(truth["run"], truth["vb_true"], color="#9ca3af", lw=1.0, label="VB true")
        ax.scatter(obs["run"], obs["vb_true"], color=GROUP_COLORS["Truth"], s=18, zorder=6, label="Observed VB")
        if len(unobs):
            ax.scatter(unobs["run"], unobs["vb_true"], facecolor="white", edgecolor="#9ca3af", s=16, zorder=5)

        for series in plot_series:
            sub = case_all[case_all["series"] == series].sort_values("run")
            if sub.empty:
                continue
            color = GROUP_COLORS[series]
            ax.plot(sub["run"], sub["vb_pred_mean"], color=color, lw=2.0, marker="o", ms=3.0, label=series)
            std = sub["vb_pred_std"].fillna(0.0).to_numpy(float)
            if np.nanmax(std) > 0:
                y = sub["vb_pred_mean"].to_numpy(float)
                x = sub["run"].to_numpy(float)
                ax.fill_between(x, y - std, y + std, color=color, alpha=0.08, linewidth=0)

        ax.set_title(f"Case {int(case)}", fontsize=10)
        ax.grid(color="#e5e7eb", lw=0.7, alpha=0.8)
        ax.set_xlabel("Run", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)

    for ax in axes[len(cases):]:
        ax.axis("off")
    axes[0].set_ylabel("VB / Prediction", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    wanted = ["Observed VB", "VB true", "All ensemble", "RS mean", "RI mean"]
    fig.legend([unique[k] for k in wanted if k in unique], [k for k in wanted if k in unique],
               loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Official I16 Overlay: RS / RI / All Trajectories {title_suffix}", y=1.03, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fig_dir / "official_i16_rs_ri_all_overlay.png", dpi=220, bbox_inches="tight")
    fig.savefig(fig_dir / "official_i16_rs_ri_all_overlay.svg", bbox_inches="tight")
    plt.close(fig)


def plot_individual_overlay(mean_df: pd.DataFrame, fig_dir: Path, title_suffix: str) -> None:
    cases = sorted(mean_df["case"].unique())
    ncols = 5
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10.5), sharey=True)
    axes = np.asarray(axes).reshape(-1)

    for ax, case in zip(axes, cases):
        case_all = mean_df[mean_df["case"] == case].sort_values("run")
        truth = _truth_for_case(case_all)
        obs = truth[truth["observed"]]
        unobs = truth[~truth["observed"]]
        ax.plot(truth["run"], truth["vb_true"], color="#9ca3af", lw=1.0, label="VB true")
        ax.scatter(obs["run"], obs["vb_true"], color=GROUP_COLORS["Truth"], s=18, zorder=8, label="Observed VB")
        if len(unobs):
            ax.scatter(unobs["run"], unobs["vb_true"], facecolor="white", edgecolor="#9ca3af", s=16, zorder=7)

        for model in MODEL_ORDER:
            sub = case_all[case_all["series"] == model].sort_values("run")
            if sub.empty:
                continue
            is_rs = model in RS_MODELS
            color = "#2f6fbb" if is_rs else "#d77b35"
            alpha = 0.36 if is_rs else 0.24
            lw = 1.05 if is_rs else 0.85
            ax.plot(
                sub["run"],
                sub["vb_pred_mean"],
                color=color,
                lw=lw,
                alpha=alpha,
                marker=MODEL_MARKERS.get(model, "o"),
                ms=2.5,
                label=model,
            )

        ens = case_all[case_all["series"] == "All ensemble"].sort_values("run")
        ax.plot(
            ens["run"],
            ens["vb_pred_mean"],
            color=GROUP_COLORS["All ensemble"],
            lw=2.3,
            marker="o",
            ms=3.2,
            zorder=9,
            label="All ensemble",
        )
        ax.set_title(f"Case {int(case)}", fontsize=10)
        ax.grid(color="#e5e7eb", lw=0.7, alpha=0.8)
        ax.set_xlabel("Run", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)

    for ax in axes[len(cases):]:
        ax.axis("off")
    axes[0].set_ylabel("VB / Prediction", fontsize=10)

    group_handles = [
        plt.Line2D([0], [0], color="#2f6fbb", lw=1.6, label="RS individual"),
        plt.Line2D([0], [0], color="#d77b35", lw=1.6, label="RI individual"),
        plt.Line2D([0], [0], color=GROUP_COLORS["All ensemble"], lw=2.4, label="All ensemble"),
        plt.Line2D([0], [0], color=GROUP_COLORS["Truth"], marker="o", lw=0, label="Observed VB"),
    ]
    fig.legend(handles=group_handles, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Official I16 Overlay: Individual Models + All Ensemble {title_suffix}", y=1.03, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fig_dir / "official_i16_individual_models_all_overlay.png", dpi=220, bbox_inches="tight")
    fig.savefig(fig_dir / "official_i16_individual_models_all_overlay.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--ensemble-model", default=DEFAULT_ENSEMBLE_MODEL)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiments/analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_official_i16_rs_ri_model_all_overlay",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    data_dir = out_dir / "metrics"
    fig_dir = out_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    base = load_base_long()
    group_means = make_group_means(base)
    ensemble = load_ensemble(args.ensemble, args.ensemble_model)
    long = pd.concat([ensemble, group_means, base], ignore_index=True)
    mean_df = seed_mean(long)
    summary = rmse_summary(long)

    long.to_csv(data_dir / "official_i16_overlay_predictions_long.csv", index=False)
    mean_df.to_csv(data_dir / "official_i16_overlay_seed_mean.csv", index=False)
    summary.to_csv(data_dir / "official_i16_overlay_rmse_summary.csv", index=False)

    title_suffix = f"({args.ensemble_model})"
    plot_group_overlay(mean_df, fig_dir, title_suffix)
    plot_individual_overlay(mean_df, fig_dir, title_suffix)

    print(out_dir)


if __name__ == "__main__":
    main()
