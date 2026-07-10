#!/usr/bin/env python3
"""Overlay I16_S10 stacking, FeatLSTM, and XGBoost predictions by case.

The baseline models are aligned with the leakage-free I16 pool used by S10:
  - FeatLSTM: I14_S5 MonoReg train-only
  - XGBoost: I5_S2 XGBoost::Baseline

Usage:
  venv312/bin/python scripts/plot_i16_s10_stacking_featlstm_xgboost_overlay.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_STACKING = ROOT / "experiments/executions/class_I/I16/S10/2026-07-09_104152_stacking_direct_vb_regression/metrics/predictions.csv"
DEFAULT_FEATLSTM = ROOT / "experiments/executions/class_I/I14/S5/2026-07-08_190315_monoreg_trainonly_3models_3stat/metrics/predictions.csv"
DEFAULT_XGBOOST = ROOT / "experiments/executions/class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat/metrics/predictions.csv"

MODEL_ORDER = ["Stacking", "FeatLSTM", "XGBoost"]
MODEL_COLORS = {
    "Stacking": "#6f4eb5",
    "FeatLSTM": "#2f6fbb",
    "XGBoost": "#d77b35",
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_predictions(stacking_path: Path, featlstm_path: Path, xgboost_path: Path) -> pd.DataFrame:
    stack = pd.read_csv(_require(stacking_path))
    stack = stack[stack["model"] == "stacking_direct"].copy()
    stack["model"] = "Stacking"
    stack["source_model"] = "I16_S10 stacking_direct"

    lstm = pd.read_csv(_require(featlstm_path))
    lstm = lstm[lstm["model"] == "FeatLSTM"].copy()
    lstm["model"] = "FeatLSTM"
    lstm["source_model"] = "I14_S5 FeatLSTM MonoReg train-only"

    xgb = pd.read_csv(_require(xgboost_path))
    xgb = xgb[xgb["model"] == "XGBoost::Baseline"].copy()
    xgb["model"] = "XGBoost"
    xgb["source_model"] = "I5_S2 XGBoost::Baseline"

    df = pd.concat([stack, lstm, xgb], ignore_index=True)
    df["model_order"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return df.sort_values(["model_order", "seed", "case", "run"]).reset_index(drop=True)


def summarize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in df[df["observed"]].groupby("model", sort=False):
        seed_rmses = []
        for _, s in g.groupby("seed"):
            case_rmses = [
                float(mean_squared_error(cg["vb_true"], cg["vb_pred"]) ** 0.5)
                for _, cg in s.groupby("case")
                if len(cg)
            ]
            seed_rmses.append(float(np.mean(case_rmses)))
        rows.append(
            {
                "model": model,
                "rmse_mean": float(np.mean(seed_rmses)),
                "rmse_std": float(np.std(seed_rmses)),
                "n_seed": len(seed_rmses),
                "source_model": g["source_model"].iloc[0],
            }
        )
    out = pd.DataFrame(rows)
    out["model_order"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return out.sort_values("model_order").drop(columns=["model_order"])


def make_mean_prediction_table(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "case", "run"]
    mean_df = (
        df.groupby(keys, as_index=False)
        .agg(
            vb_true=("vb_true", "first"),
            vb_pred_mean=("vb_pred", "mean"),
            vb_pred_std=("vb_pred", "std"),
            observed=("observed", "first"),
            n_seed=("seed", "nunique"),
            source_model=("source_model", "first"),
        )
    )
    mean_df["model_order"] = mean_df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return mean_df.sort_values(["case", "run", "model_order"]).drop(columns=["model_order"])


def plot_overlay(mean_df: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted(mean_df["case"].unique())
    ncols = 5
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10.5), sharey=True)
    axes = np.asarray(axes).reshape(-1)

    for ax, case in zip(axes, cases):
        case_all = mean_df[mean_df["case"] == case].sort_values("run")
        truth = case_all.drop_duplicates(["case", "run"])[["run", "vb_true", "observed"]].sort_values("run")
        obs = truth[truth["observed"]]
        unobs = truth[~truth["observed"]]

        ax.plot(truth["run"], truth["vb_true"], color="#2b2b2b", lw=1.0, alpha=0.35, label="VB true")
        ax.scatter(obs["run"], obs["vb_true"], color="#111827", s=18, zorder=5, label="Observed VB")
        if len(unobs):
            ax.scatter(unobs["run"], unobs["vb_true"], facecolor="white", edgecolor="#9ca3af", s=16, zorder=4)

        for model in MODEL_ORDER:
            sub = case_all[case_all["model"] == model].sort_values("run")
            if sub.empty:
                continue
            ax.plot(
                sub["run"],
                sub["vb_pred_mean"],
                color=MODEL_COLORS[model],
                lw=1.8,
                marker="o",
                ms=3.2,
                alpha=0.92,
                label=model,
            )
            std = sub["vb_pred_std"].fillna(0.0).to_numpy(float)
            if np.nanmax(std) > 0:
                y = sub["vb_pred_mean"].to_numpy(float)
                x = sub["run"].to_numpy(float)
                ax.fill_between(x, y - std, y + std, color=MODEL_COLORS[model], alpha=0.09, linewidth=0)

        ax.set_title(f"Case {int(case)}", fontsize=10)
        ax.grid(color="#e5e7eb", lw=0.7, alpha=0.8)
        ax.set_xlabel("Run", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)

    for ax in axes[len(cases):]:
        ax.axis("off")

    axes[0].set_ylabel("VB / Prediction", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        [unique[k] for k in ["Observed VB", "VB true", "Stacking", "FeatLSTM", "XGBoost"] if k in unique],
        [k for k in ["Observed VB", "VB true", "Stacking", "FeatLSTM", "XGBoost"] if k in unique],
        loc="upper center",
        ncol=5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.suptitle("I16_S10 Stacking vs FeatLSTM vs XGBoost: Case-wise VB Trajectories", y=1.03, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fig_dir / "stacking_featlstm_xgboost_overlay.png", dpi=220, bbox_inches="tight")
    fig.savefig(fig_dir / "stacking_featlstm_xgboost_overlay.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacking", type=Path, default=DEFAULT_STACKING)
    parser.add_argument("--featlstm", type=Path, default=DEFAULT_FEATLSTM)
    parser.add_argument("--xgboost", type=Path, default=DEFAULT_XGBOOST)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiments/analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_i16_s10_stacking_featlstm_xgboost_overlay",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = load_predictions(args.stacking, args.featlstm, args.xgboost)
    mean_df = make_mean_prediction_table(df)
    metrics = summarize_metrics(df)

    df.to_csv(metrics_dir / "overlay_predictions_long.csv", index=False)
    mean_df.to_csv(metrics_dir / "overlay_predictions_seed_mean.csv", index=False)
    metrics.to_csv(metrics_dir / "overlay_rmse_summary.csv", index=False)
    plot_overlay(mean_df, out_dir)

    print(out_dir)


if __name__ == "__main__":
    main()
