"""I16_S7 base-model prediction std trajectory by case.

Uses the exact 13-model leakage-free pool selected by I16_S7 and computes
run-wise dispersion across base model predictions after seed-averaging each
model. Outputs both data tables and case-grid visualizations.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402

RS_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN"]
RI_MODELS = [m for m in pool.ALL_MODELS if m not in RS_MODELS]

BLUE = "#2f6db3"
GREEN = "#2f8f5b"
ORANGE = "#c77728"
GRAY = "#6f7782"


def seed_mean_predictions(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["model", "case", "run"], as_index=False)
        .agg(
            vb_true=("vb_true", "first"),
            observed=("observed", "first"),
            vb_pred=("vb_pred", "mean"),
        )
        .sort_values(["case", "run", "model"])
        .reset_index(drop=True)
    )


def _stats(preds: np.ndarray, prefix: str) -> dict[str, float | int]:
    if len(preds) == 0:
        return {
            f"n_{prefix}": 0,
            f"mean_{prefix}": np.nan,
            f"std_{prefix}": np.nan,
            f"min_{prefix}": np.nan,
            f"p25_{prefix}": np.nan,
            f"median_{prefix}": np.nan,
            f"p75_{prefix}": np.nan,
            f"max_{prefix}": np.nan,
        }
    return {
        f"n_{prefix}": int(len(preds)),
        f"mean_{prefix}": float(np.mean(preds)),
        f"std_{prefix}": float(np.std(preds)),
        f"min_{prefix}": float(np.min(preds)),
        f"p25_{prefix}": float(np.percentile(preds, 25)),
        f"median_{prefix}": float(np.median(preds)),
        f"p75_{prefix}": float(np.percentile(preds, 75)),
        f"max_{prefix}": float(np.max(preds)),
    }


def compute_run_spread(seed_mean: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (case_id, run_id), g in seed_mean.groupby(["case", "run"]):
        all_preds = g["vb_pred"].to_numpy(float)
        rs_preds = g[g["model"].isin(RS_MODELS)]["vb_pred"].to_numpy(float)
        ri_preds = g[g["model"].isin(RI_MODELS)]["vb_pred"].to_numpy(float)

        rec = {
            "case": int(case_id),
            "run": int(run_id),
            "vb_true": float(g["vb_true"].iloc[0]),
            "observed": bool(g["observed"].iloc[0]),
        }
        rec.update(_stats(all_preds, "all"))
        rec.update(_stats(rs_preds, "rs"))
        rec.update(_stats(ri_preds, "ri"))
        rec["abs_rs_ri_mean_gap"] = float(abs(rec["mean_rs"] - rec["mean_ri"]))
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["case", "run"]).reset_index(drop=True)


def case_summary(run_spread: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case_id, g in run_spread.groupby("case"):
        obs = g[g["observed"]]
        max_idx = g["std_all"].idxmax()
        max_row = run_spread.loc[max_idx]
        rows.append({
            "case": int(case_id),
            "n_runs": int(len(g)),
            "n_observed_runs": int(len(obs)),
            "mean_std_all": float(g["std_all"].mean()),
            "mean_std_all_observed": float(obs["std_all"].mean()) if len(obs) else np.nan,
            "max_std_all": float(max_row["std_all"]),
            "run_at_max_std_all": int(max_row["run"]),
            "mean_std_rs": float(g["std_rs"].mean()),
            "mean_std_ri": float(g["std_ri"].mean()),
            "mean_abs_rs_ri_gap": float(g["abs_rs_ri_mean_gap"].mean()),
        })
    return pd.DataFrame(rows).sort_values("mean_std_all", ascending=False).reset_index(drop=True)


def plot_std_grid(run_spread: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(run_spread["case"].unique())
    ncol = 5
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), squeeze=False)
    fig.suptitle(
        "I16_S7 Base-Model Prediction Std by Case (13-model pool, seed-mean)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    for i, case_id in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        g = run_spread[run_spread["case"] == case_id].sort_values("run")
        runs = g["run"].to_numpy()
        obs = g["observed"].to_numpy(bool)
        ax.plot(runs, g["std_all"], color=BLUE, lw=1.8, marker="o", ms=3.5, label="All models")
        ax.plot(runs, g["std_rs"], color=GREEN, lw=1.1, ls="--", label="RS only")
        ax.plot(runs, g["std_ri"], color=ORANGE, lw=1.1, ls=":", label="RI only")
        ax.scatter(runs[~obs], g["std_all"].to_numpy()[~obs], facecolors="none",
                   edgecolors=GRAY, s=30, zorder=5, label="Interpolated VB run")
        ax.set_title(f"Case {case_id}  mean={g['std_all'].mean():.3f}", fontsize=9, fontweight="bold")
        ax.set_xlabel("Run", fontsize=8)
        ax.set_ylabel("Prediction std (mm)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, ls=":", alpha=0.35)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_png = out_dir / "i16_s7_prediction_std_trajectory_grid.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def plot_spread_band_grid(run_spread: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(run_spread["case"].unique())
    ncol = 5
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
    fig.suptitle(
        "I16_S7 Base-Model Prediction Spread by Case\n"
        "shaded: min-max / IQR across 13 seed-mean base predictions",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    for i, case_id in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        g = run_spread[run_spread["case"] == case_id].sort_values("run")
        runs = g["run"].to_numpy()
        obs = g["observed"].to_numpy(bool)
        y_true = g["vb_true"].to_numpy(float)
        ax.fill_between(runs, g["min_all"], g["max_all"], color=BLUE, alpha=0.15, linewidth=0)
        ax.fill_between(runs, g["p25_all"], g["p75_all"], color=BLUE, alpha=0.36, linewidth=0)
        ax.plot(runs, g["mean_all"], color=BLUE, lw=1.2, ls="--", label="Mean pred")
        ax.plot(runs, y_true, color="black", lw=1.4, zorder=5)
        ax.scatter(runs[obs], y_true[obs], color="black", s=18, zorder=6, label="Observed VB")
        ax.scatter(runs[~obs], y_true[~obs], facecolors="none", edgecolors=GRAY, s=24, zorder=6,
                   label="Interpolated VB")
        ax.set_title(f"Case {case_id}", fontsize=9, fontweight="bold")
        ax.set_xlabel("Run", fontsize=8)
        ax.set_ylabel("VB (mm)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, ls=":", alpha=0.35)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_png = out_dir / "i16_s7_prediction_spread_band_grid.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def plot_case_summary(summary: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    d = summary.sort_values("mean_std_all", ascending=False)
    bars = ax.bar(d["case"].astype(str), d["mean_std_all"], color=BLUE, alpha=0.85)
    for bar, value in zip(bars, d["mean_std_all"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.001, f"{value:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Case")
    ax.set_ylabel("Mean run-wise std across 13 models (mm)")
    ax.set_title("I16_S7 Case-Level Prediction Disagreement", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    out_png = out_dir / "i16_s7_case_mean_prediction_std.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_i16_s7_prediction_std_trajectory"
    data_dir = out_dir / "data"
    fig_dir = out_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw = pool.load_pool_df()
    seed_mean = seed_mean_predictions(raw)
    run_spread = compute_run_spread(seed_mean)
    summary = case_summary(run_spread)

    seed_mean.to_csv(data_dir / "i16_s7_base_model_seedmean_predictions_long.csv", index=False)
    run_spread.to_csv(data_dir / "i16_s7_prediction_std_by_run.csv", index=False)
    summary.to_csv(data_dir / "i16_s7_case_prediction_std_summary.csv", index=False)
    pd.DataFrame({
        "model": pool.ALL_MODELS,
        "group": ["RS" if m in RS_MODELS else "RI" for m in pool.ALL_MODELS],
        "family_rmse_used_in_s7": [pool.FAMILY_RMSE[m] for m in pool.ALL_MODELS],
    }).to_csv(data_dir / "i16_s7_pool_models.csv", index=False)

    plot_std_grid(run_spread, fig_dir)
    plot_spread_band_grid(run_spread, fig_dir)
    plot_case_summary(summary, fig_dir)

    print("\nTop cases by mean std_all:")
    print(summary[["case", "mean_std_all", "max_std_all", "run_at_max_std_all"]].head(8).to_string(index=False))
    print(f"\nEXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
