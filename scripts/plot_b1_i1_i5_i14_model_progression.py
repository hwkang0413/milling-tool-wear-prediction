#!/usr/bin/env python3
"""Plot per-model RMSE progression across B1, I1, I5, and I14 MonoReg.

The plot is intended to inspect which intervention contributes the largest
performance change by model family.

Usage:
  venv312/bin/python scripts/plot_b1_i1_i5_i14_model_progression.py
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
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]

B1_PATH = ROOT / "experiments/executions/class_B/B1/S12/2026-07-06_161520_all16_3stat_official_baseline/metrics/aggregate.csv"
I1_S6_PATH = ROOT / "experiments/executions/class_I/I1/S6/2026-07-06_140551_feature_component_3stat/metrics/aggregate_rmse.csv"
I1_S11_PATH = ROOT / "experiments/executions/class_I/I1/S11/2026-07-08_181751_feature_component_9models_3stat/metrics/aggregate_rmse.csv"
I5_PATH = ROOT / "experiments/executions/class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat/metrics/locv_metrics.csv"
I14_PATH = ROOT / "experiments/executions/class_I/I14/S5/2026-07-08_190315_monoreg_trainonly_3models_3stat/metrics/locv_metrics.csv"

RS_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN"]
RI_MODELS = [
    "XGBoost",
    "SVR",
    "BNN",
    "RandomForest",
    "ElasticNet",
    "FeatureMLP",
    "GPR",
    "Lasso",
    "PLSR",
    "Ridge",
]
MODEL_ORDER = RS_MODELS + RI_MODELS
FAMILY = {m: "RS" for m in RS_MODELS} | {m: "RI" for m in RI_MODELS}

STAGE_ORDER = ["B1", "I1", "I5", "I14(MonoReg)"]
STAGE_LABELS = {
    "B1": "B1",
    "I1": "I1",
    "I5": "I5",
    "I14(MonoReg)": "I14\n(MonoReg)",
}

FAMILY_COLORS = {"RS": "#2f6fbb", "RI": "#d77b35"}
MARKERS = {
    "FeatLSTM": "o",
    "FeatGRU": "s",
    "FeatTCN": "^",
    "XGBoost": "D",
    "SVR": "v",
    "BNN": "P",
    "RandomForest": "X",
    "ElasticNet": "<",
    "FeatureMLP": ">",
    "GPR": "h",
    "Lasso": "*",
    "PLSR": "p",
    "Ridge": "8",
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_b1() -> pd.DataFrame:
    df = pd.read_csv(_require(B1_PATH))
    df = df[df["model"].isin(MODEL_ORDER)].copy()
    df["stage"] = "B1"
    df["setting"] = "Delta+Meta 3stat baseline"
    df = df.rename(columns={"mean": "rmse_mean", "std": "rmse_std"})
    return df[["stage", "model", "setting", "rmse_mean", "rmse_std", "n_seed"]]


def load_i1_best() -> pd.DataFrame:
    s6 = pd.read_csv(_require(I1_S6_PATH))
    s11 = pd.read_csv(_require(I1_S11_PATH))
    df = pd.concat([s6, s11], ignore_index=True)
    df = df[df["model"].isin(MODEL_ORDER)].copy()
    idx = df.groupby("model")["mean"].idxmin()
    best = df.loc[idx].copy()
    best["stage"] = "I1"
    best = best.rename(columns={"condition": "setting", "mean": "rmse_mean", "std": "rmse_std"})
    return best[["stage", "model", "setting", "rmse_mean", "rmse_std", "n_seed"]]


def load_i5_best() -> pd.DataFrame:
    df = pd.read_csv(_require(I5_PATH))
    parts = df["model"].str.split("::", n=1, expand=True)
    df["base_model"] = parts[0]
    df["setting"] = parts[1]
    df = df[df["base_model"].isin(MODEL_ORDER)].copy()
    idx = df.groupby("base_model")["rmse_mean"].idxmin()
    best = df.loc[idx].copy()
    best["stage"] = "I5"
    best = best.drop(columns=["model"]).rename(columns={"base_model": "model"})
    return best[["stage", "model", "setting", "rmse_mean", "rmse_std", "n_seed"]]


def load_i14_monoreg() -> pd.DataFrame:
    df = pd.read_csv(_require(I14_PATH))
    df = df[df["model"].isin(RS_MODELS)].copy()
    df["stage"] = "I14(MonoReg)"
    df["setting"] = "MonoReg train-only"
    return df[["stage", "model", "setting", "rmse_mean", "rmse_std", "n_seed"]]


def load_progression() -> pd.DataFrame:
    df = pd.concat([load_b1(), load_i1_best(), load_i5_best(), load_i14_monoreg()], ignore_index=True)
    df["family"] = df["model"].map(FAMILY)
    df["model_order"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    df["stage_order"] = df["stage"].map({s: i for i, s in enumerate(STAGE_ORDER)})
    df = df.sort_values(["model_order", "stage_order"]).reset_index(drop=True)

    b1 = df[df["stage"] == "B1"][["model", "rmse_mean"]].rename(columns={"rmse_mean": "b1_rmse"})
    df = df.merge(b1, on="model", how="left")
    df["delta_vs_b1"] = df["rmse_mean"] - df["b1_rmse"]
    df["pct_vs_b1"] = df["delta_vs_b1"] / df["b1_rmse"] * 100.0
    return df


def save_outputs(df: pd.DataFrame, out_dir: Path) -> None:
    metrics_dir = out_dir / "metrics"
    figures_dir = out_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(metrics_dir / "model_progression_long.csv", index=False)

    wide_rmse = df.pivot(index="model", columns="stage", values="rmse_mean").reindex(index=MODEL_ORDER, columns=STAGE_ORDER)
    wide_setting = df.pivot(index="model", columns="stage", values="setting").reindex(index=MODEL_ORDER, columns=STAGE_ORDER)
    wide_rmse.to_csv(metrics_dir / "model_progression_rmse_wide.csv")
    wide_setting.to_csv(metrics_dir / "model_progression_setting_wide.csv")

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    x_map = {stage: i for i, stage in enumerate(STAGE_ORDER)}

    for model in MODEL_ORDER:
        sub = df[df["model"] == model].sort_values("stage_order")
        x = sub["stage"].map(x_map).to_numpy(dtype=float)
        y = sub["rmse_mean"].to_numpy(dtype=float)
        err = sub["rmse_std"].fillna(0.0).to_numpy(dtype=float)
        color = FAMILY_COLORS[FAMILY[model]]
        marker = MARKERS[model]
        ax.plot(x, y, color=color, lw=1.35, alpha=0.82, marker=marker, ms=6.5, label=model)
        ax.errorbar(x, y, yerr=err, color=color, alpha=0.35, lw=0.0, elinewidth=1.0, capsize=2.2)

    ax.set_xticks(range(len(STAGE_ORDER)))
    ax.set_xticklabels([STAGE_LABELS[s] for s in STAGE_ORDER], fontsize=11)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Model-wise RMSE Progression: B1 -> I1 -> I5 -> I14(MonoReg)", fontsize=13, pad=12)
    ax.grid(axis="y", color="#d8dee9", lw=0.8, alpha=0.8)
    ax.grid(axis="x", color="#eef2f7", lw=0.6, alpha=0.8)
    ax.set_xlim(-0.18, len(STAGE_ORDER) - 0.82)
    ax.set_ylim(0.082, 0.138)

    family_handles = [
        Line2D([0], [0], color=FAMILY_COLORS["RS"], lw=2.0, label="RS"),
        Line2D([0], [0], color=FAMILY_COLORS["RI"], lw=2.0, label="RI"),
    ]
    family_legend = ax.legend(handles=family_handles, title="Group", loc="upper left", frameon=True)
    ax.add_artist(family_legend)

    model_handles = [
        Line2D([0], [0], color=FAMILY_COLORS[FAMILY[m]], marker=MARKERS[m], lw=1.2, ms=6.2, label=m)
        for m in MODEL_ORDER
    ]
    ax.legend(
        handles=model_handles,
        title="Model",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        ncol=1,
        fontsize=9,
        title_fontsize=10,
    )

    note = "I1/I5 use per-model best arm; I14 applies only to RS models."
    ax.text(0.0, -0.18, note, transform=ax.transAxes, fontsize=9, color="#4b5563")
    fig.tight_layout(rect=(0, 0.03, 0.82, 1))
    fig.savefig(figures_dir / "model_progression_rmse.png", dpi=220)
    fig.savefig(figures_dir / "model_progression_rmse.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiments/analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_b1_i1_i5_i14_model_progression",
    )
    args = parser.parse_args()
    df = load_progression()
    save_outputs(df, args.out_dir)
    print(args.out_dir)


if __name__ == "__main__":
    main()
