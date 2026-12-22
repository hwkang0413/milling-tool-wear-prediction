#!/usr/bin/env python3
"""I5_S2 multi-arm visualization: RMSE heatmap + best-arm summary bar.

Reads I5_S2 locv_metrics.csv and creates explanation-ready figures for the
accepted visualization set:
  1) model x augmentation-arm RMSE heatmap
  2) best-arm improvement bar

Usage:
  venv312/bin/python scripts/plot_i5_s2_multi_arm_grid.py
  venv312/bin/python scripts/plot_i5_s2_multi_arm_grid.py <I5_S2 execution dir>
  venv312/bin/python scripts/plot_i5_s2_multi_arm_grid.py --out-dir <analysis dir>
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

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXEC = (
    ROOT
    / "experiments/executions/class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat"
)

ARM_ORDER = ["Baseline", "a10", "a15", "a20", "a25", "a30"]
MODEL_ORDER = [
    "FeatLSTM",
    "FeatGRU",
    "FeatTCN",
    "XGBoost",
    "RandomForest",
    "SVR",
    "FeatureMLP",
    "BNN",
    "GPR",
    "ElasticNet",
    "Lasso",
    "PLSR",
    "Ridge",
]
FAMILY = {
    "FeatLSTM": "DL-seq",
    "FeatGRU": "DL-seq",
    "FeatTCN": "DL-seq",
    "XGBoost": "Tree/Kernel",
    "RandomForest": "Tree/Kernel",
    "SVR": "Tree/Kernel",
    "GPR": "Tree/Kernel",
    "FeatureMLP": "DL-tab",
    "BNN": "DL-tab",
    "ElasticNet": "Linear",
    "Lasso": "Linear",
    "PLSR": "Linear",
    "Ridge": "Linear",
}
FAMILY_COLORS = {
    "DL-seq": "#2f6fbb",
    "Tree/Kernel": "#d77b35",
    "DL-tab": "#7a5eb7",
    "Linear": "#4f8f5b",
}


def arm_label(raw: str) -> str:
    if raw == "Baseline":
        return "Baseline"
    if raw.startswith("NoiseAug_"):
        return raw.replace("NoiseAug_", "")
    return raw


def load_metrics(exec_dir: Path) -> pd.DataFrame:
    metrics_path = exec_dir / "metrics/locv_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    df = pd.read_csv(metrics_path)
    parts = df["model"].str.split("::", n=1, expand=True)
    df["base_model"] = parts[0]
    df["arm"] = parts[1].map(arm_label)
    df["family"] = df["base_model"].map(FAMILY)
    df["model_order"] = df["base_model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    df["arm_order"] = df["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
    return df.sort_values(["model_order", "arm_order"]).reset_index(drop=True)


def make_wide(df: pd.DataFrame) -> pd.DataFrame:
    wide = df.pivot(index="base_model", columns="arm", values="rmse_mean")
    wide = wide.reindex(index=MODEL_ORDER, columns=ARM_ORDER)
    return wide


def make_best_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        g = df[df["base_model"] == model].set_index("arm")
        if g.empty or "Baseline" not in g.index:
            continue
        baseline = float(g.loc["Baseline", "rmse_mean"])
        best_arm = min(ARM_ORDER, key=lambda a: float(g.loc[a, "rmse_mean"]) if a in g.index else np.inf)
        best_rmse = float(g.loc[best_arm, "rmse_mean"])
        rows.append(
            {
                "model": model,
                "family": FAMILY[model],
                "baseline_rmse": baseline,
                "best_arm": best_arm,
                "best_rmse": best_rmse,
                "delta_rmse": best_rmse - baseline,
                "improvement_pct": (baseline - best_rmse) / baseline * 100.0,
            }
        )
    return pd.DataFrame(rows)


def plot_rmse_heatmap(wide: pd.DataFrame, best: pd.DataFrame, out_dir: Path) -> None:
    data = wide.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    im = ax.imshow(data, cmap="viridis_r", aspect="auto")

    ax.set_xticks(np.arange(len(ARM_ORDER)))
    ax.set_xticklabels(ARM_ORDER, fontsize=9)
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER, fontsize=9)
    ax.set_xlabel("feature noise augmentation arm")
    ax.set_ylabel("model")
    ax.set_title("I5_S2 multi-arm grid: LOCV RMSE by model and alpha")

    best_map = dict(zip(best["model"], best["best_arm"]))
    for i, model in enumerate(MODEL_ORDER):
        row = data[i]
        for j, value in enumerate(row):
            if not np.isfinite(value):
                continue
            is_best = ARM_ORDER[j] == best_map.get(model)
            color = "white" if value > np.nanmedian(data) else "black"
            label = f"{value:.3f}" + ("*" if is_best else "")
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color, fontweight="bold" if is_best else "normal")
            if is_best:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#f4d03f", linewidth=2.2))

    # Subtle separators by family.
    for y in [2.5, 5.5, 8.5]:
        ax.axhline(y, color="white", lw=1.6, alpha=0.9)
    ax.axvline(0.5, color="white", lw=2.4, alpha=0.95)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("RMSE [mm] (lower is better)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"i5_s2_rmse_heatmap.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_best_arm_bar(best: pd.DataFrame, out_dir: Path) -> None:
    plot_df = best.copy()
    plot_df["family_order"] = plot_df["family"].map({"DL-seq": 0, "Tree/Kernel": 1, "DL-tab": 2, "Linear": 3})
    plot_df["model_order"] = plot_df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    plot_df = plot_df.sort_values(["family_order", "model_order"]).reset_index(drop=True)

    y = np.arange(len(plot_df))
    values = plot_df["improvement_pct"].to_numpy(float)
    colors = [FAMILY_COLORS[f] for f in plot_df["family"]]

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    ax.barh(y, values, color=colors, alpha=0.9)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["model"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("best-arm improvement vs baseline [%]")
    ax.set_title("I5_S2 best augmentation arm per model")
    ax.grid(axis="x", alpha=0.25)

    for yi, (_, row) in enumerate(plot_df.iterrows()):
        value = float(row["improvement_pct"])
        label = f"{row['best_arm']}  {value:+.1f}%"
        x = value + (0.18 if value >= 0 else -0.18)
        ha = "left" if value >= 0 else "right"
        ax.text(x, yi, label, va="center", ha=ha, fontsize=8)

    handles = [
        plt.Line2D([0], [0], color=color, lw=6, label=family)
        for family, color in FAMILY_COLORS.items()
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    xmin = min(-0.7, values.min() - 0.8)
    xmax = max(9.8, values.max() + 1.3)
    ax.set_xlim(xmin, xmax)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"i5_s2_best_arm_improvement_bar.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("exec_dir", nargs="?", type=Path, default=DEFAULT_EXEC)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    exec_dir = args.exec_dir.resolve()
    if args.out_dir is None:
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_root = ROOT / "experiments/analysis" / f"{ts}_i5_s2_multi_arm_grid"
    else:
        out_root = args.out_dir.resolve()
    data_dir = out_root / "data"
    fig_dir = out_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_metrics(exec_dir)
    wide = make_wide(df)
    best = make_best_summary(df)

    df.to_csv(data_dir / "i5_s2_arm_metrics_long.csv", index=False)
    wide.to_csv(data_dir / "i5_s2_arm_metrics_wide.csv")
    best.to_csv(data_dir / "i5_s2_best_arm_summary.csv", index=False)

    plot_rmse_heatmap(wide, best, fig_dir)
    plot_best_arm_bar(best, fig_dir)

    readme = "\n".join(
        [
            "# I5_S2 Multi-Arm Grid",
            "",
            f"Source execution: `{exec_dir}`",
            "",
            "Accepted visualizations:",
            "",
            "- `figures/i5_s2_rmse_heatmap.{png,svg}`",
            "- `figures/i5_s2_best_arm_improvement_bar.{png,svg}`",
            "",
            "Rejected visualizations from the planning step were not generated.",
            "",
        ]
    )
    (out_root / "README.md").write_text(readme, encoding="utf-8")

    print(f"source={exec_dir}")
    print(f"output={out_root}")
    print(best[["model", "family", "baseline_rmse", "best_arm", "best_rmse", "improvement_pct"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
