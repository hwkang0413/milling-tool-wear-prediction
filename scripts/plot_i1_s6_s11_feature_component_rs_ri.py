#!/usr/bin/env python3
"""I1_S6 + I1_S11 meta-conditioned feature-component visualizations.

Combines the 4-model I1_S6 and 9-model I1_S11 runs into one 13-model table and
compares Raw, Delta, and Raw+Delta variants under the shared Meta setting.

Usage:
  venv312/bin/python scripts/plot_i1_s6_s11_feature_component_rs_ri.py
  venv312/bin/python scripts/plot_i1_s6_s11_feature_component_rs_ri.py --out-dir <analysis dir>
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
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]

S6_EXEC = ROOT / "experiments/executions/class_I/I1/S6/2026-07-06_140551_feature_component_3stat"
S11_EXEC = ROOT / "experiments/executions/class_I/I1/S11/2026-07-08_181751_feature_component_9models_3stat"

CONDITION_ORDER = ["Raw+Meta", "Delta+Meta", "Raw+Delta+Meta"]
CONDITION_LABELS = {
    "Raw+Meta": "Raw",
    "Delta+Meta": "Delta",
    "Raw+Delta+Meta": "Raw+Delta",
}
RAW_CONDITION = "Raw+Meta"
DELTA_CONDITIONS = ["Delta+Meta", "Raw+Delta+Meta"]
RS_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN"]
RI_MODELS = [
    "XGBoost",
    "RandomForest",
    "SVR",
    "GPR",
    "FeatureMLP",
    "BNN",
    "ElasticNet",
    "Lasso",
    "PLSR",
    "Ridge",
]
MODEL_ORDER = RS_MODELS + RI_MODELS
FAMILY = {m: "RS" for m in RS_MODELS} | {m: "RI" for m in RI_MODELS}
SOURCE = {
    "FeatLSTM": "I1_S6",
    "FeatGRU": "I1_S6",
    "XGBoost": "I1_S6",
    "RandomForest": "I1_S6",
    **{m: "I1_S11" for m in ["Ridge", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR", "FeatureMLP", "BNN", "FeatTCN"]},
}
CONDITION_COLORS = {
    "Raw+Meta": "#8b8f99",
    "Delta+Meta": "#2f6fbb",
    "Raw+Delta+Meta": "#2f8f5b",
}
FAMILY_COLORS = {"RS": "#2f6fbb", "RI": "#d77b35"}


def load_metrics(s6_exec: Path, s11_exec: Path) -> pd.DataFrame:
    frames = []
    for source, exec_dir in [("I1_S6", s6_exec), ("I1_S11", s11_exec)]:
        path = exec_dir / "metrics/metrics_rmse_r2_mae.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        df = df[df["model_type"].isin([m for m, s in SOURCE.items() if s == source])].copy()
        df["source"] = source
        df = df.rename(columns={"model": "model_arm"})
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out = out[out["model_type"].isin(MODEL_ORDER) & out["condition"].isin(CONDITION_ORDER)].copy()
    out = out.rename(columns={"model_type": "model"})
    out["family"] = out["model"].map(FAMILY)
    out["model_order"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    out["condition_order"] = out["condition"].map({c: i for i, c in enumerate(CONDITION_ORDER)})
    out["is_delta_included"] = out["condition"].str.contains("Delta")

    raw = (
        out[out["condition"] == RAW_CONDITION][["model", "rmse_mean"]]
        .rename(columns={"rmse_mean": "raw_rmse"})
        .set_index("model")
    )
    out = out.join(raw, on="model")
    out["delta_rmse_vs_raw"] = out["rmse_mean"] - out["raw_rmse"]
    out["delta_pct_vs_raw"] = out["delta_rmse_vs_raw"] / out["raw_rmse"] * 100.0

    best_idx = out.groupby("model")["rmse_mean"].idxmin()
    best = (
        out.loc[best_idx, ["model", "condition", "rmse_mean"]]
        .rename(columns={"condition": "best_condition", "rmse_mean": "best_rmse"})
        .set_index("model")
    )
    out = out.join(best, on="model")
    out["is_best_for_model"] = out["condition"] == out["best_condition"]
    return out.sort_values(["model_order", "condition_order"]).reset_index(drop=True)


def wide(df: pd.DataFrame, value: str = "rmse_mean") -> pd.DataFrame:
    return df.pivot(index="model", columns="condition", values=value).reindex(index=MODEL_ORDER, columns=CONDITION_ORDER)


def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"{stem}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_rmse_heatmap(df: pd.DataFrame, fig_dir: Path) -> None:
    rmse = wide(df, "rmse_mean")
    data = rmse.to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    cmap = plt.colormaps["viridis_r"].copy()
    cmap.set_over("#3b124b")
    im = ax.imshow(data, cmap=cmap, norm=Normalize(vmin=0.09, vmax=0.18), aspect="auto")

    ax.set_xticks(np.arange(len(CONDITION_ORDER)))
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER], rotation=25, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER, fontsize=9)
    ax.set_title("I1_S6 + I1_S11: Raw vs Delta features under shared Meta")
    ax.set_xlabel("feature condition")
    ax.set_ylabel("model")

    best_map = df[df["is_best_for_model"]].set_index("model")["condition"].to_dict()
    med = np.nanmedian(data)
    for i, model in enumerate(MODEL_ORDER):
        for j, cond in enumerate(CONDITION_ORDER):
            value = rmse.loc[model, cond]
            is_best = best_map.get(model) == cond
            color = "white" if value > med + 0.02 else "black"
            ax.text(j, i, f"{value:.3f}" + ("*" if is_best else ""), ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if is_best else "normal")
            if is_best:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#f4d03f", linewidth=2.2))

    ax.axhline(len(RS_MODELS) - 0.5, color="white", lw=2.0)
    for x in [0.5, 1.5]:
        ax.axvline(x, color="white", lw=0.8, alpha=0.45)
    for j, cond in enumerate(CONDITION_ORDER):
        if "Delta" in cond:
            ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, len(MODEL_ORDER), fill=False, edgecolor="#d8e8ff", linewidth=1.2))

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025, extend="max")
    cbar.set_label("RMSE [mm] (lower is better)")
    save_fig(fig, fig_dir, "i1_s6_s11_rmse_heatmap")


def best_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        g = df[df["model"] == model]
        b = g[g["is_best_for_model"]].iloc[0]
        rows.append(
            {
                "model": model,
                "family": FAMILY[model],
                "source": SOURCE[model],
                "best_condition": b["condition"],
                "best_condition_label": CONDITION_LABELS[b["condition"]],
                "best_rmse": b["rmse_mean"],
                "raw_rmse": b["raw_rmse"],
                "delta_rmse_vs_raw": b["rmse_mean"] - b["raw_rmse"],
                "delta_pct_vs_raw": (b["rmse_mean"] / b["raw_rmse"] - 1.0) * 100.0,
                "best_includes_delta": "Delta" in b["condition"],
                "n_seed": int(b["n_seed"]),
            }
        )
    return pd.DataFrame(rows)


def plot_best_condition_distribution(best: pd.DataFrame, fig_dir: Path) -> None:
    counts = (
        best.groupby(["family", "best_condition"]).size()
        .unstack(fill_value=0)
        .reindex(index=["RS", "RI"], columns=CONDITION_ORDER, fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    x = np.arange(len(counts.index))
    bottom = np.zeros(len(counts.index))
    for cond in CONDITION_ORDER:
        vals = counts[cond].to_numpy()
        ax.bar(x, vals, bottom=bottom, color=CONDITION_COLORS[cond], label=CONDITION_LABELS[cond], width=0.58)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(["RS (n=3)", "RI (n=10)"])
    ax.set_ylabel("number of models")
    ax.set_title("Best condition distribution by model family")
    ax.set_ylim(0, max(bottom) + 1.4)
    for i, fam in enumerate(counts.index):
        sub = best[best["family"] == fam]
        n_delta = int(sub["best_includes_delta"].sum())
        ax.text(i, bottom[i] + 0.25, f"Delta included: {n_delta}/{len(sub)}", ha="center", va="bottom", fontsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, fig_dir, "i1_s6_s11_best_condition_distribution")


def plot_delta_inclusion_summary(best: pd.DataFrame, fig_dir: Path) -> None:
    summary = []
    for fam in ["RS", "RI"]:
        sub = best[best["family"] == fam]
        summary.append((fam, int(sub["best_includes_delta"].sum()), int((~sub["best_includes_delta"]).sum())))
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    x = np.arange(2)
    delta_vals = [r[1] for r in summary]
    non_vals = [r[2] for r in summary]
    ax.bar(x, delta_vals, color="#2f6fbb", label="best includes Delta", width=0.55)
    ax.bar(x, non_vals, bottom=delta_vals, color="#d77b35", label="best excludes Delta", width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(["RS (n=3)", "RI (n=10)"])
    ax.set_ylabel("number of models")
    ax.set_title("Delta inclusion in each model's best condition")
    ax.set_ylim(0, 11.2)
    for i, (fam, n_delta, n_non) in enumerate(summary):
        total = n_delta + n_non
        ax.text(i, total + 0.25, f"{n_delta}/{total}", ha="center", va="bottom", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, fig_dir, "i1_s6_s11_delta_inclusion_summary")


def delta_gain_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        g = df[df["model"] == model]
        raw = g[g["condition"] == RAW_CONDITION].iloc[0]
        delta_best = g[g["condition"].isin(DELTA_CONDITIONS)].sort_values("rmse_mean").iloc[0]
        rows.append(
            {
                "model": model,
                "family": FAMILY[model],
                "source": SOURCE[model],
                "raw_rmse": raw["rmse_mean"],
                "best_delta_condition": delta_best["condition"],
                "best_delta_label": CONDITION_LABELS[delta_best["condition"]],
                "best_delta_rmse": delta_best["rmse_mean"],
                "delta_rmse_vs_raw": delta_best["rmse_mean"] - raw["rmse_mean"],
                "delta_pct_vs_raw": (delta_best["rmse_mean"] / raw["rmse_mean"] - 1.0) * 100.0,
                "delta_beats_raw": delta_best["rmse_mean"] < raw["rmse_mean"],
                "n_seed": int(delta_best["n_seed"]),
            }
        )
    return pd.DataFrame(rows)


def plot_delta_gain_vs_raw(delta_gain: pd.DataFrame, fig_dir: Path) -> None:
    plot_df = delta_gain.copy()
    plot_df["order"] = plot_df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    plot_df = plot_df.sort_values("order")
    y = np.arange(len(plot_df))
    vals = plot_df["delta_pct_vs_raw"].to_numpy(float)
    colors = [FAMILY_COLORS[f] for f in plot_df["family"]]
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    ax.barh(y, vals, color=colors, alpha=0.9)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.axhline(len(RS_MODELS) - 0.5, color="#cfd4dc", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["model"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("best Delta-containing RMSE change vs Raw [%]")
    ax.set_title("Delta-containing features relative to Raw")
    ax.grid(axis="x", alpha=0.25)
    for yi, row in enumerate(plot_df.itertuples(index=False)):
        value = float(row.delta_pct_vs_raw)
        label = f"{row.best_delta_label}  {value:+.1f}%"
        x = value - 0.25 if value < 0 else value + 0.25
        ha = "right" if value < 0 else "left"
        ax.text(x, yi, label, va="center", ha=ha, fontsize=8)
    handles = [
        plt.Line2D([0], [0], color=FAMILY_COLORS["RS"], lw=6, label="RS"),
        plt.Line2D([0], [0], color=FAMILY_COLORS["RI"], lw=6, label="RI"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    ax.set_xlim(min(vals.min() - 9.0, -18.0), max(vals.max() + 3.0, 3.0))
    fig.tight_layout()
    save_fig(fig, fig_dir, "i1_s6_s11_delta_gain_vs_raw")


def plot_best_improvement(best: pd.DataFrame, fig_dir: Path) -> None:
    plot_df = best.copy()
    plot_df["order"] = plot_df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    plot_df = plot_df.sort_values("order")
    y = np.arange(len(plot_df))
    vals = plot_df["delta_pct_vs_raw"].to_numpy(float)
    colors = [FAMILY_COLORS[f] for f in plot_df["family"]]
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    ax.barh(y, vals, color=colors, alpha=0.9)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.axhline(len(RS_MODELS) - 0.5, color="#cfd4dc", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["model"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("best-condition RMSE change vs Raw [%]")
    ax.set_title("Model-specific best condition relative to Raw")
    ax.grid(axis="x", alpha=0.25)
    for yi, row in enumerate(plot_df.itertuples(index=False)):
        value = float(row.delta_pct_vs_raw)
        label = f"{row.best_condition_label}  {value:+.1f}%"
        x = value - 0.25 if value < 0 else value + 0.25
        ha = "right" if value < 0 else "left"
        ax.text(x, yi, label, va="center", ha=ha, fontsize=8)
    handles = [
        plt.Line2D([0], [0], color=FAMILY_COLORS["RS"], lw=6, label="RS"),
        plt.Line2D([0], [0], color=FAMILY_COLORS["RI"], lw=6, label="RI"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    ax.set_xlim(min(vals.min() - 9.0, -15.0), 2.5)
    fig.tight_layout()
    save_fig(fig, fig_dir, "i1_s6_s11_best_improvement_vs_raw")


def plot_family_mean_rmse(df: pd.DataFrame, fig_dir: Path) -> pd.DataFrame:
    fam = (
        df.groupby(["family", "condition"], as_index=False)
        .agg(mean_rmse=("rmse_mean", "mean"), std_model=("rmse_mean", "std"), n_model=("model", "nunique"))
    )
    fam["sem_model"] = fam["std_model"] / np.sqrt(fam["n_model"])
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    x = np.arange(len(CONDITION_ORDER))
    for family in ["RS", "RI"]:
        g = fam[fam["family"] == family].set_index("condition").reindex(CONDITION_ORDER)
        y = g["mean_rmse"].to_numpy(float)
        sem = g["sem_model"].fillna(0.0).to_numpy(float)
        ax.plot(x, y, marker="o", color=FAMILY_COLORS[family], lw=2.0, label=f"{family} mean")
        ax.fill_between(x, y - sem, y + sem, color=FAMILY_COLORS[family], alpha=0.14, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER], rotation=25, ha="right")
    ax.set_ylabel("mean RMSE across models [mm]")
    ax.set_title("Family mean RMSE by condition")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, fig_dir, "i1_s6_s11_family_mean_rmse_by_condition")
    return fam


def write_readme(out_root: Path, best: pd.DataFrame, delta_gain: pd.DataFrame) -> None:
    rs = best[best["family"] == "RS"]
    ri = best[best["family"] == "RI"]
    rs_delta_gain = delta_gain[delta_gain["family"] == "RS"]
    ri_delta_gain = delta_gain[delta_gain["family"] == "RI"]
    lines = [
        "# I1_S6 + I1_S11 Meta-Conditioned Feature RS/RI Analysis",
        "",
        f"I1_S6 source: `{S6_EXEC}`",
        f"I1_S11 source: `{S11_EXEC}`",
        "",
        "Compared conditions:",
        "",
        "- `Raw`: original condition `Raw+Meta`.",
        "- `Delta`: original condition `Delta+Meta`.",
        "- `Raw+Delta`: original condition `Raw+Delta+Meta`.",
        "",
        "Main readout:",
        "",
        f"- RS models with Delta-containing best condition: {int(rs['best_includes_delta'].sum())}/{len(rs)}.",
        f"- RI models with Delta-containing best condition: {int(ri['best_includes_delta'].sum())}/{len(ri)}.",
        f"- RS models where the best Delta-containing condition beats Raw: {int(rs_delta_gain['delta_beats_raw'].sum())}/{len(rs_delta_gain)}.",
        f"- RI models where the best Delta-containing condition beats Raw: {int(ri_delta_gain['delta_beats_raw'].sum())}/{len(ri_delta_gain)}.",
        "",
        "Best condition counts:",
        "",
    ]
    counts = best["best_condition"].value_counts().reindex(CONDITION_ORDER, fill_value=0)
    for cond, count in counts.items():
        lines.append(f"- `{CONDITION_LABELS[cond]}`: {int(count)}")
    lines += [
        "",
        "Artifacts:",
        "",
        "- `data/i1_s6_s11_feature_component_summary.csv`",
        "- `data/i1_s6_s11_best_summary.csv`",
        "- `data/i1_s6_s11_delta_gain_vs_raw.csv`",
        "- `data/i1_s6_s11_family_mean_rmse.csv`",
        "- `figures/i1_s6_s11_rmse_heatmap.{png,svg}`",
        "- `figures/i1_s6_s11_best_condition_distribution.{png,svg}`",
        "- `figures/i1_s6_s11_delta_inclusion_summary.{png,svg}`",
        "- `figures/i1_s6_s11_delta_gain_vs_raw.{png,svg}`",
        "- `figures/i1_s6_s11_best_improvement_vs_raw.{png,svg}`",
        "- `figures/i1_s6_s11_family_mean_rmse_by_condition.{png,svg}`",
        "",
    ]
    (out_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.out_dir is None:
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_root = ROOT / "experiments/analysis" / f"{ts}_i1_s6_s11_meta_delta_vs_raw_rs_ri"
    else:
        out_root = args.out_dir.resolve()
    data_dir = out_root / "data"
    fig_dir = out_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_metrics(S6_EXEC, S11_EXEC)
    best = best_summary(df)
    delta_gain = delta_gain_summary(df)
    fam = plot_family_mean_rmse(df, fig_dir)
    plot_rmse_heatmap(df, fig_dir)
    plot_best_condition_distribution(best, fig_dir)
    plot_delta_inclusion_summary(best, fig_dir)
    plot_delta_gain_vs_raw(delta_gain, fig_dir)
    plot_best_improvement(best, fig_dir)

    df.to_csv(data_dir / "i1_s6_s11_feature_component_summary.csv", index=False)
    best.to_csv(data_dir / "i1_s6_s11_best_summary.csv", index=False)
    delta_gain.to_csv(data_dir / "i1_s6_s11_delta_gain_vs_raw.csv", index=False)
    fam.to_csv(data_dir / "i1_s6_s11_family_mean_rmse.csv", index=False)
    wide(df, "rmse_mean").to_csv(data_dir / "i1_s6_s11_rmse_wide.csv")
    write_readme(out_root, best, delta_gain)

    print(f"output={out_root}")
    print(best[["model", "family", "best_condition_label", "best_rmse", "raw_rmse", "delta_pct_vs_raw", "best_includes_delta"]].to_string(index=False))
    print()
    print(delta_gain[["model", "family", "best_delta_label", "best_delta_rmse", "raw_rmse", "delta_pct_vs_raw", "delta_beats_raw"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
