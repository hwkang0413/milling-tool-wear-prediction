#!/usr/bin/env python3
"""B1_S14 label-completion ablation visualizations.

Creates publication/report-ready artifacts for the S14 augmentation ablation:

1) model x arm RMSE dot plot
2) delta-vs-None heatmap
3) RI vs RS family summary
4) None -> InterpOnly -> Both dumbbell plot

Usage:
  venv312/bin/python scripts/plot_b1_s14_augmentation_ablation.py
  venv312/bin/python scripts/plot_b1_s14_augmentation_ablation.py --out-dir <dir>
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
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_S14_EXEC = (
    ROOT
    / "experiments/executions/class_B/B1/S14/2026-07-08_142802_augmentation_ablation"
)
DEFAULT_BOTH_EXEC = (
    ROOT
    / "experiments/executions/class_B/B1/S12/2026-07-06_161520_all16_3stat_official_baseline"
)

ARM_ORDER = ["None", "InterpOnly", "ExtrapOnly", "Both"]
DELTA_ARM_ORDER = ["InterpOnly", "ExtrapOnly", "Both"]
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
FAMILY_COLORS = {"RS": "#2f6fbb", "RI": "#d77b35"}
ARM_COLORS = {
    "None": "#6b7280",
    "InterpOnly": "#2f6fbb",
    "ExtrapOnly": "#d77b35",
    "Both": "#2f8f5b",
}


def load_summary(s14_exec: Path, both_exec: Path) -> pd.DataFrame:
    s14_path = s14_exec / "metrics/locv_metrics.csv"
    both_path = both_exec / "metrics/locv_metrics.csv"
    if not s14_path.exists():
        raise FileNotFoundError(s14_path)
    if not both_path.exists():
        raise FileNotFoundError(both_path)

    s14 = pd.read_csv(s14_path)
    parts = s14["model"].str.split("::", n=1, expand=True)
    s14["model"] = parts[0]
    s14["arm"] = parts[1]
    s14["source_execution"] = str(s14_exec)

    both = pd.read_csv(both_path)
    both = both[both["model"].isin(MODEL_ORDER)].copy()
    both["arm"] = "Both"
    both["source_execution"] = str(both_exec)

    keep = [
        "model",
        "arm",
        "rmse_mean",
        "rmse_std",
        "r2_mean",
        "r2_std",
        "mae_mean",
        "mae_std",
        "n_seed",
        "source_execution",
    ]
    df = pd.concat([s14[keep], both[keep]], ignore_index=True)
    df = df[df["model"].isin(MODEL_ORDER) & df["arm"].isin(ARM_ORDER)].copy()
    df["family"] = df["model"].map(FAMILY)
    df["model_order"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    df["arm_order"] = df["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})

    none_rmse = (
        df[df["arm"] == "None"][["model", "rmse_mean"]]
        .rename(columns={"rmse_mean": "none_rmse"})
        .set_index("model")
    )
    df = df.join(none_rmse, on="model")
    df["delta_rmse_vs_none"] = df["rmse_mean"] - df["none_rmse"]
    df["delta_pct_vs_none"] = df["delta_rmse_vs_none"] / df["none_rmse"] * 100.0
    return df.sort_values(["model_order", "arm_order"]).reset_index(drop=True)


def make_wide(df: pd.DataFrame, value: str) -> pd.DataFrame:
    wide = df.pivot(index="model", columns="arm", values=value)
    return wide.reindex(index=MODEL_ORDER, columns=ARM_ORDER)


def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"{stem}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_arm_model_rmse(df: pd.DataFrame, fig_dir: Path) -> None:
    plot_df = df.copy()
    fig, ax = plt.subplots(figsize=(10.8, 6.8))
    y_base = np.arange(len(MODEL_ORDER))
    offsets = {"None": -0.27, "InterpOnly": -0.09, "ExtrapOnly": 0.09, "Both": 0.27}

    for arm in ARM_ORDER:
        g = plot_df[plot_df["arm"] == arm].set_index("model").reindex(MODEL_ORDER)
        ax.scatter(
            g["rmse_mean"],
            y_base + offsets[arm],
            s=44,
            color=ARM_COLORS[arm],
            label=arm,
            zorder=3,
        )
        for yi, row in enumerate(g.itertuples()):
            if np.isfinite(row.rmse_std) and row.rmse_std > 0:
                ax.errorbar(
                    row.rmse_mean,
                    yi + offsets[arm],
                    xerr=row.rmse_std,
                    color=ARM_COLORS[arm],
                    lw=0.8,
                    capsize=2,
                    alpha=0.75,
                    zorder=2,
                )

    ax.axhline(len(RS_MODELS) - 0.5, color="#cfd4dc", lw=1.2)
    ax.set_yticks(y_base)
    ax.set_yticklabels(MODEL_ORDER, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("LOCV RMSE [mm] (lower is better)")
    ax.set_title("B1_S14 label-completion ablation: RMSE by model and arm")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
    ax.text(
        0.995,
        0.90,
        "Both reuses B1_S12 official values",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#555555",
    )
    save_fig(fig, fig_dir, "b1_s14_arm_model_rmse")


def plot_delta_heatmap(df: pd.DataFrame, fig_dir: Path) -> None:
    wide = make_wide(df, "delta_pct_vs_none").reindex(columns=DELTA_ARM_ORDER)
    data = wide.to_numpy(dtype=float)
    vmin = min(-14.0, float(np.nanmin(data)))
    vmax = max(3.0, float(np.nanmax(data)))
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(data, cmap="RdYlGn_r", norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(DELTA_ARM_ORDER)))
    ax.set_xticklabels(["InterpOnly", "ExtrapOnly", "Both"], fontsize=9)
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER, fontsize=9)
    ax.set_title("B1_S14 RMSE change vs None")
    ax.set_xlabel("label-completion arm")
    ax.set_ylabel("model")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            color = "white" if value < -8.0 or value > 2.0 else "black"
            ax.text(j, i, f"{value:+.1f}%", ha="center", va="center", fontsize=8, color=color)

    ax.axhline(len(RS_MODELS) - 0.5, color="white", lw=1.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("RMSE change vs None [%]")
    save_fig(fig, fig_dir, "b1_s14_delta_heatmap")


def plot_family_summary(df: pd.DataFrame, fig_dir: Path) -> pd.DataFrame:
    family = (
        df.groupby(["family", "arm"], as_index=False)
        .agg(rmse_mean=("rmse_mean", "mean"), delta_pct_vs_none=("delta_pct_vs_none", "mean"))
    )
    family["family_order"] = family["family"].map({"RS": 0, "RI": 1})
    family["arm_order"] = family["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
    family = family.sort_values(["family_order", "arm_order"]).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})

    width = 0.18
    x = np.arange(2)
    for idx, arm in enumerate(ARM_ORDER):
        vals = []
        for fam in ["RS", "RI"]:
            vals.append(float(family[(family["family"] == fam) & (family["arm"] == arm)]["rmse_mean"].iloc[0]))
        axes[0].bar(x + (idx - 1.5) * width, vals, width=width, color=ARM_COLORS[arm], label=arm)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["RS (n=3)", "RI (n=10)"])
    axes[0].set_ylabel("mean LOCV RMSE [mm]")
    axes[0].set_title("Family mean RMSE")
    axes[0].grid(axis="y", alpha=0.25)

    delta_arms = ["InterpOnly", "ExtrapOnly", "Both"]
    width2 = 0.24
    for idx, arm in enumerate(delta_arms):
        vals = []
        for fam in ["RS", "RI"]:
            vals.append(float(family[(family["family"] == fam) & (family["arm"] == arm)]["delta_pct_vs_none"].iloc[0]))
        axes[1].bar(x + (idx - 1) * width2, vals, width=width2, color=ARM_COLORS[arm], label=arm)
        for xi, value in zip(x + (idx - 1) * width2, vals):
            va = "top" if value < 0 else "bottom"
            y = value - 0.25 if value < 0 else value + 0.15
            axes[1].text(xi, y, f"{value:+.1f}%", ha="center", va=va, fontsize=8)
    axes[1].axhline(0, color="#333333", lw=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["RS (n=3)", "RI (n=10)"])
    axes[1].set_ylabel("mean RMSE change vs None [%]")
    axes[1].set_title("Family mean improvement")
    axes[1].grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("B1_S14: label completion selectively benefits run-level sequential models", y=1.03)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_fig(fig, fig_dir, "b1_s14_family_summary")
    return family


def plot_dumbbell(df: pd.DataFrame, fig_dir: Path) -> None:
    wide = make_wide(df, "rmse_mean")
    y = np.arange(len(MODEL_ORDER))
    fig, ax = plt.subplots(figsize=(9.8, 6.8))
    x_min = float(np.nanmin(wide[["None", "InterpOnly", "Both"]].to_numpy()))
    x_max = float(np.nanmax(wide[["None", "InterpOnly", "Both"]].to_numpy()))

    for yi, model in enumerate(MODEL_ORDER):
        row = wide.loc[model]
        family = FAMILY[model]
        values = [float(row["None"]), float(row["InterpOnly"]), float(row["Both"])]
        delta_pct = (row["Both"] / row["None"] - 1) * 100
        ax.plot(
            values,
            [yi, yi, yi],
            color=FAMILY_COLORS[family],
            alpha=0.45,
            lw=2.0,
            zorder=1,
        )
        ax.scatter(row["None"], yi, s=40, color=ARM_COLORS["None"], zorder=3)
        ax.scatter(row["InterpOnly"], yi, s=46, color=ARM_COLORS["InterpOnly"], zorder=4)
        ax.scatter(row["Both"], yi, s=52, color=ARM_COLORS["Both"], zorder=5)
        if delta_pct <= 0:
            label_x = min(values) - 0.0015
            ha = "right"
        else:
            label_x = max(values) + 0.0015
            ha = "left"
        ax.text(label_x, yi, f"{delta_pct:+.1f}%", ha=ha, va="center", fontsize=8)

    ax.axhline(len(RS_MODELS) - 0.5, color="#cfd4dc", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(MODEL_ORDER, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("LOCV RMSE [mm] (lower is better)")
    ax.set_title("B1_S14 improvement path: None -> InterpOnly -> Both")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(x_min - 0.007, x_max + 0.006)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ARM_COLORS["None"], label="None", markersize=7),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ARM_COLORS["InterpOnly"], label="InterpOnly", markersize=7),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ARM_COLORS["Both"], label="Both", markersize=7),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8)
    save_fig(fig, fig_dir, "b1_s14_effect_dumbbell")


def write_readme(out_root: Path, s14_exec: Path, both_exec: Path, family: pd.DataFrame) -> None:
    def get(fam: str, arm: str, col: str) -> float:
        return float(family[(family["family"] == fam) & (family["arm"] == arm)][col].iloc[0])

    readme = "\n".join(
        [
            "# B1_S14 Augmentation Ablation Visualizations",
            "",
            f"S14 source execution: `{s14_exec}`",
            f"Both source execution: `{both_exec}`",
            "",
            "Arm definitions:",
            "",
            "- `None`: no interior interpolation and no C7R8 extrapolation.",
            "- `InterpOnly`: interior interpolation only; C7R8 dropped.",
            "- `ExtrapOnly`: C7R8 extrapolation only; interior gaps dropped.",
            "- `Both`: official protocol, reused from B1_S12.",
            "",
            "Main readout:",
            "",
            f"- RS mean RMSE improves from {get('RS', 'None', 'rmse_mean'):.6f} to {get('RS', 'Both', 'rmse_mean'):.6f} "
            f"({get('RS', 'Both', 'delta_pct_vs_none'):+.1f}% vs None).",
            f"- RI mean RMSE changes from {get('RI', 'None', 'rmse_mean'):.6f} to {get('RI', 'Both', 'rmse_mean'):.6f} "
            f"({get('RI', 'Both', 'delta_pct_vs_none'):+.1f}% vs None).",
            "- Interpretation: label interpolation is not a generic data-size benefit; it selectively benefits run-level sequential models.",
            "",
            "Artifacts:",
            "",
            "- `figures/b1_s14_delta_heatmap.{png,svg}`",
            "- `figures/b1_s14_family_summary.{png,svg}`",
            "- `figures/b1_s14_arm_model_rmse.{png,svg}`",
            "- `figures/b1_s14_effect_dumbbell.{png,svg}`",
            "- `data/b1_s14_summary.csv`",
            "- `data/b1_s14_family_summary.csv`",
            "",
        ]
    )
    (out_root / "README.md").write_text(readme, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s14-exec", type=Path, default=DEFAULT_S14_EXEC)
    parser.add_argument("--both-exec", type=Path, default=DEFAULT_BOTH_EXEC)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_root = args.out_dir
    if out_root is None:
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_root = ROOT / "experiments/analysis" / f"{ts}_b1_s14_augmentation_ablation"
    out_root = out_root.resolve()
    data_dir = out_root / "data"
    fig_dir = out_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_summary(args.s14_exec.resolve(), args.both_exec.resolve())
    family = plot_family_summary(df, fig_dir)
    plot_delta_heatmap(df, fig_dir)
    plot_arm_model_rmse(df, fig_dir)
    plot_dumbbell(df, fig_dir)

    df.to_csv(data_dir / "b1_s14_summary.csv", index=False)
    make_wide(df, "rmse_mean").to_csv(data_dir / "b1_s14_rmse_wide.csv")
    make_wide(df, "delta_pct_vs_none").to_csv(data_dir / "b1_s14_delta_pct_wide.csv")
    family.to_csv(data_dir / "b1_s14_family_summary.csv", index=False)
    write_readme(out_root, args.s14_exec.resolve(), args.both_exec.resolve(), family)

    print(f"output={out_root}")
    print(f"summary={data_dir / 'b1_s14_summary.csv'}")
    print(f"figures={fig_dir}")
    print(family[family['arm'].isin(['None', 'InterpOnly', 'ExtrapOnly', 'Both'])].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
