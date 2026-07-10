#!/usr/bin/env python3
"""Overlay B1_S12 FeatLSTM/XGBoost and B1_S13 SignalMLP trajectories.

The plot emphasizes FeatLSTM while keeping XGBoost and SignalMLP as comparison
baselines. Source predictions are not re-computed; this is a post-hoc
visualization over existing LOCV predictions.

Outputs:
  experiments/analysis/{timestamp}_b1_s12_s13_featlstm_xgb_signalmlp_overlay/
    data/overlay_predictions_seed_mean.csv
    data/overlay_metrics.csv
    figures/featlstm_xgboost_signalmlp_overlay.{png,svg}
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
sys.path.insert(0, str(ROOT / "scripts"))
from _artifacts import locv_metrics_from_predictions  # noqa: E402

S12 = ROOT / "experiments/executions/class_B/B1/S12/2026-07-06_161520_all16_3stat_official_baseline"
S13 = ROOT / "experiments/executions/class_B/B1/S13/2026-07-08_124311_signalmlp_and_rerun"

MODEL_SOURCES = {
    "FeatLSTM": (S12, "FeatLSTM"),
    "XGBoost": (S12, "XGBoost"),
    "SignalMLP": (S13, "SignalMLP"),
}
PLOT_ORDER = ["FeatLSTM", "XGBoost", "SignalMLP"]
STYLE = {
    "FeatLSTM": dict(color="#0b5cad", lw=2.8, alpha=0.98, ls="-", zorder=7),
    "XGBoost": dict(color="#d77b35", lw=1.45, alpha=0.82, ls="--", zorder=5),
    "SignalMLP": dict(color="#777777", lw=1.35, alpha=0.78, ls="-.", zorder=4),
}


def load_sources() -> pd.DataFrame:
    frames = []
    for out_name, (exec_dir, src_model) in MODEL_SOURCES.items():
        path = exec_dir / "metrics/predictions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        sub = df[df["model"] == src_model].copy()
        if sub.empty:
            raise ValueError(f"Model {src_model!r} not found in {path}")
        sub["model"] = out_name
        sub["source_execution"] = str(exec_dir)
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def seed_mean(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["model", "case", "run"], as_index=False)
        .agg(
            vb_true=("vb_true", "first"),
            vb_pred=("vb_pred", "mean"),
            observed=("observed", "first"),
            n_seed=("seed", "nunique"),
        )
        .sort_values(["case", "run", "model"])
    )


def plot_overlay(mean_df: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(mean_df["case"].unique())
    ncol = 5
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 2.85 * nrow), squeeze=False)
    metrics_map = metrics.set_index("model")["rmse_mean"].to_dict()

    for idx, case_id in enumerate(cases):
        ax = axes[idx // ncol][idx % ncol]
        case_df = mean_df[mean_df["case"] == case_id]
        base = case_df.drop_duplicates("run").sort_values("run")
        runs = base["run"].to_numpy(int)
        y = base["vb_true"].to_numpy(float)
        obs = base["observed"].to_numpy(bool)

        ax.plot(runs, y, color="#111111", lw=1.35, label="VB true", zorder=6)
        ax.scatter(runs[obs], y[obs], c="#111111", s=17, zorder=8)
        if (~obs).any():
            ax.scatter(
                runs[~obs],
                y[~obs],
                facecolors="white",
                edgecolors="#777777",
                s=28,
                linewidth=1.0,
                zorder=8,
                label="Interpolated / C7R8 VB",
            )

        for model in PLOT_ORDER:
            mdf = case_df[case_df["model"] == model].sort_values("run")
            if mdf.empty:
                continue
            ax.plot(mdf["run"], mdf["vb_pred"], label=model, **STYLE[model])

        ax.set_title(f"Case {case_id}", fontsize=9)
        ax.set_xlabel("run", fontsize=8)
        ax.set_ylabel("VB [mm]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)

    for idx in range(len(cases), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    seen = set()
    uniq_h, uniq_l = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            uniq_h.append(h)
            uniq_l.append(l)
            seen.add(l)

    # Put metric values directly in legend labels for the three prediction lines.
    label_rewrite = {
        "FeatLSTM": f"FeatLSTM (RMSE {metrics_map['FeatLSTM']:.3f})",
        "XGBoost": f"XGBoost (RMSE {metrics_map['XGBoost']:.3f})",
        "SignalMLP": f"SignalMLP (RMSE {metrics_map['SignalMLP']:.3f})",
    }
    uniq_l = [label_rewrite.get(label, label) for label in uniq_l]

    fig.legend(
        uniq_h,
        uniq_l,
        loc="lower center",
        ncol=min(len(uniq_l), 5),
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        "B1 trajectory overlay: FeatLSTM emphasized vs XGBoost and SignalMLP",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.965])
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"featlstm_xgboost_signalmlp_overlay.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_root = ROOT / "experiments/analysis" / f"{ts}_b1_s12_s13_featlstm_xgb_signalmlp_overlay"
    data_dir = out_root / "data"
    fig_dir = out_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pred = load_sources()
    mean_df = seed_mean(pred)
    metrics = locv_metrics_from_predictions(pred)
    metrics["source"] = metrics["model"].map(
        {m: str(src[0]) for m, src in MODEL_SOURCES.items()}
    )

    pred.to_csv(data_dir / "overlay_predictions_raw.csv", index=False)
    mean_df.to_csv(data_dir / "overlay_predictions_seed_mean.csv", index=False)
    metrics.to_csv(data_dir / "overlay_metrics.csv", index=False)
    plot_overlay(mean_df, metrics, fig_dir)

    (out_root / "README.md").write_text(
        "\n".join(
            [
                "# B1 S12/S13 Trajectory Overlay",
                "",
                f"FeatLSTM and XGBoost source: `{S12}`",
                f"SignalMLP source: `{S13}`",
                "",
                "Generated files:",
                "",
                "- `figures/featlstm_xgboost_signalmlp_overlay.{png,svg}`",
                "- `data/overlay_predictions_seed_mean.csv`",
                "- `data/overlay_metrics.csv`",
                "",
                "FeatLSTM is emphasized with a thicker blue line.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"output={out_root}")
    print(metrics[["model", "rmse_mean", "rmse_std", "r2_mean", "mae_mean", "n_seed"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
