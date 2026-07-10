#!/usr/bin/env python3
"""Case-wise NASA VB grid with official interpolation + C7R8 applied.

Uses the visual format of eda/result/case_vb/case_vb_grid.png, but applies the
current A2 label policy:
  - fill missing first-run VB with 0.0 before interpolation
  - insert EXTRAPOLATED_RUNS, currently C7R8 = 0.477404
  - linearly interpolate remaining interior missing VB values
  - drop EXCLUDED_RUNS

Augmented points are shown with different markers:
  - observed VB: filled circle
  - linearly interpolated VB: hollow diamond
  - start-filled VB=0: hollow square
  - C7R8 extrapolated VB: star
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _configs import load_nasa_control_variables  # noqa: E402

OUT_DIR = ROOT / "eda/result/case_vb"
OUT_STEM = "case_vb_grid_interpolated_c7r8"


def build_augmented_vb(process_df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_nasa_control_variables()
    case_scope = list(cfg["a1_evaluation_protocol"]["case_scope"])
    excluded_runs = {tuple(x) for x in cfg["a2_data_and_label"]["excluded_runs"]}
    extrapolated_runs = {
        tuple(int(p) for p in key.split(",")): float(value)
        for key, value in cfg["a2_data_and_label"]["extrapolated_runs"].items()
    }

    df = process_df[process_df["case"].isin(case_scope)].copy()
    df = df.sort_values(["case", "run"]).reset_index(drop=True)
    df["VB_original"] = df["VB"]
    df["point_type"] = np.where(df["VB"].notna(), "observed", "missing")

    min_run = df.groupby("case")["run"].transform("min")
    start_fill_mask = (df["run"] == min_run) & df["VB"].isna()
    df.loc[start_fill_mask, "VB"] = 0.0
    df.loc[start_fill_mask, "point_type"] = "start_fill"

    for (case_id, run_id), vb in extrapolated_runs.items():
        sel = (df["case"] == case_id) & (df["run"] == run_id)
        df.loc[sel & df["VB"].isna(), "VB"] = vb
        df.loc[sel, "point_type"] = "extrapolated_c7r8"

    before_interp = df["VB"].copy()
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside")
    )
    interp_mask = before_interp.isna() & df["VB"].notna() & (df["point_type"] == "missing")
    df.loc[interp_mask, "point_type"] = "linear_interpolated"

    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    drop_mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in excluded_runs, axis=1)
    df = df[~drop_mask].copy().reset_index(drop=True)
    return df


def plot_grid(df: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(df["case"].unique())
    ncols = 4
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.25 * ncols, 3.65 * nrows), squeeze=False)

    line_color = "#1f77b4"
    for idx, case_id in enumerate(cases):
        ax = axes[idx // ncols][idx % ncols]
        cdf = df[df["case"] == case_id].sort_values("run")
        runs = cdf["run"].to_numpy(int)
        vb = cdf["VB"].to_numpy(float)
        ax.plot(runs, vb, "-", color=line_color, linewidth=1.5, alpha=0.95, zorder=2)

        observed = cdf["point_type"] == "observed"
        interp = cdf["point_type"] == "linear_interpolated"
        start_fill = cdf["point_type"] == "start_fill"
        extrap = cdf["point_type"] == "extrapolated_c7r8"

        if observed.any():
            ax.scatter(
                cdf.loc[observed, "run"],
                cdf.loc[observed, "VB"],
                marker="o",
                s=24,
                color=line_color,
                edgecolor=line_color,
                linewidth=0.6,
                zorder=4,
                label="Observed VB",
            )
        if interp.any():
            ax.scatter(
                cdf.loc[interp, "run"],
                cdf.loc[interp, "VB"],
                marker="D",
                s=42,
                facecolors="white",
                edgecolors="#d95f02",
                linewidth=1.2,
                zorder=5,
                label="Linear interpolated VB",
            )
        if start_fill.any():
            ax.scatter(
                cdf.loc[start_fill, "run"],
                cdf.loc[start_fill, "VB"],
                marker="s",
                s=42,
                facecolors="white",
                edgecolors="#1b9e77",
                linewidth=1.2,
                zorder=5,
                label="Start-filled VB=0",
            )
        if extrap.any():
            ax.scatter(
                cdf.loc[extrap, "run"],
                cdf.loc[extrap, "VB"],
                marker="*",
                s=110,
                color="#7b3294",
                edgecolor="#7b3294",
                linewidth=0.8,
                zorder=6,
                label="C7R8 extrapolated VB",
            )

        meta = cdf.iloc[0]
        ax.set_title(
            f"Case {case_id} | DOC={meta.DOC:g}, feed={meta.feed:g}, material={meta.material_name}",
            fontsize=10,
        )
        ax.set_xlabel("run", fontsize=9)
        ax.set_ylabel("VB", fontsize=9)
        ax.tick_params(labelsize=9)
        ax.grid(True, alpha=0.25)

    for idx in range(len(cases), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    from matplotlib.lines import Line2D

    uniq_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=line_color,
               markeredgecolor=line_color, markersize=6, label="Observed VB"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="#d95f02", markeredgewidth=1.2, markersize=6,
               label="Linear interpolated VB"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white",
               markeredgecolor="#1b9e77", markeredgewidth=1.2, markersize=6,
               label="Start-filled VB=0"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#7b3294",
               markeredgecolor="#7b3294", markersize=9, label="C7R8 extrapolated VB"),
    ]
    fig.legend(
        uniq_handles,
        [h.get_label() for h in uniq_handles],
        loc="lower center",
        ncol=4,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle("Case-wise VB over runs (linear interpolation + C7R8 applied)", fontsize=15, y=0.995)
    fig.tight_layout(rect=[0, 0.045, 1, 0.97])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{OUT_STEM}.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / f"{OUT_STEM}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    process_path = ROOT / "datasets/nasa/process_info.csv"
    process_df = pd.read_csv(process_path)
    augmented = build_augmented_vb(process_df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    augmented.to_csv(OUT_DIR / f"{OUT_STEM}.csv", index=False)
    plot_grid(augmented, OUT_DIR)

    counts = augmented["point_type"].value_counts().to_dict()
    print(f"saved={OUT_DIR / f'{OUT_STEM}.png'}")
    print(f"saved={OUT_DIR / f'{OUT_STEM}.svg'}")
    print(f"saved={OUT_DIR / f'{OUT_STEM}.csv'}")
    print(f"point_type_counts={counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
