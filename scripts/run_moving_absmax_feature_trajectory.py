#!/usr/bin/env python3
"""Ad-hoc EDA: mean-of-moving-window-absmax feature, case-wise trajectory across runs.

Follow-up to the single-point absmax feature used in I1_S7/S8 (np.abs(arr).max() over
the whole 9000-timestep run signal — a single scalar with no distributional info,
i.e. "the biggest single spike in this run"). This script instead builds a smoothed
variant: slide a window (size=3000, stride=1000, i.e. 7 overlapping windows over the
9000-sample signal) across the run signal, take abs-max within each window, then
average the 7 window-maxes into one scalar per (case, run, sensor). This trades the
single noisy spike-point for a windowed local-max averaged over the run, and the
question is whether its case-wise trajectory (across run index, i.e. across the tool's
life) looks like a sensible wear descriptor (e.g. monotonic-ish alongside VB) or is
noisy/flat.

Not a model-training experiment (no LOCV, no RMSE) — pure descriptive EDA, same
treatment as the earlier feature_vb_correlation_ranking script.

Output: experiments/eda/moving_absmax_trajectory/{timestamp}/
  metrics/moving_absmax_features.csv   (case, run, sensor, mean_moving_absmax, VB, observed)
  figures/moving_absmax_trajectory.{png,svg}   (15-case grid, 4 sensor lines + VB, per-case min-max normalized for shape comparison)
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

from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS_4, NON_OBSERVED_RUNS, THRESH, preprocess, parse_signal,
)

SENSOR_ABBR = {"smcAC": "AC", "vib_table": "vT", "vib_spindle": "vS", "AE_spindle": "aS"}
WINDOW = 3000
STRIDE = 1000


def mean_moving_absmax(arr: np.ndarray, window: int = WINDOW, stride: int = STRIDE) -> float:
    """Slide [window] over arr with [stride], take abs-max per window, return the mean of those."""
    arr = np.asarray(arr, dtype=np.float64)
    n = arr.size
    if n < window:
        return float(np.abs(arr).max()) if n else 0.0
    starts = range(0, n - window + 1, stride)
    win_maxes = [float(np.abs(arr[s:s + window]).max()) for s in starts]
    return float(np.mean(win_maxes))


def build_feature_df(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        rec = {"case": c, "run": r, "VB": float(row.VB),
               "observed": bool((c, r) not in NON_OBSERVED_RUNS)}
        skip = False
        for s in SENSORS_4:
            arr = parse_signal(sr[s])
            if np.abs(arr).max() > THRESH:
                skip = True
                break
            rec[f"{SENSOR_ABBR[s]}_moving_absmax_mean"] = mean_moving_absmax(arr)
        if not skip:
            rows.append(rec)
    return pd.DataFrame(rows)


def plot_trajectories(fdf: pd.DataFrame, out_dir: Path, ncol: int = 5) -> None:
    sensor_cols = [f"{SENSOR_ABBR[s]}_moving_absmax_mean" for s in SENSORS_4]
    colors = {"AC": "tab:blue", "vT": "tab:orange", "vS": "tab:green", "aS": "tab:red"}
    cases = sorted(fdf["case"].unique())
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = fdf[fdf["case"] == c].sort_values("run")
        runs = ct["run"].to_numpy()
        obs = ct["observed"].to_numpy(bool)

        def minmax(v):
            v = v.to_numpy(dtype=float)
            lo, hi = np.nanmin(v), np.nanmax(v)
            return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

        for col in sensor_cols:
            abbr = col.split("_")[0]
            ax.plot(runs, minmax(ct[col]), lw=1.2, alpha=0.85, color=colors[abbr], label=abbr)
        vb_n = minmax(ct["VB"])
        ax.plot(runs, vb_n, "k--", lw=1.3, zorder=3, label="VB (norm.)")
        ax.scatter(runs[~obs], vb_n[~obs], facecolors="none", edgecolors="gray", s=20,
                  zorder=4, label="Interpolated VB")
        ax.set_title(f"Case {c}", fontsize=9)
        ax.set_xlabel("run"); ax.set_ylabel("min-max normalized")
        ax.tick_params(labelsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
              ncol=min(len(labels), 6), fontsize=8, frameon=False)
    fig.suptitle(f"Mean-of-moving-window-absmax (window={WINDOW}, stride={STRIDE}) — "
                f"case-wise trajectory vs run index (per-case min-max normalized)", y=0.995, fontsize=12)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "moving_absmax_trajectory.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "moving_absmax_trajectory.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "eda" / "moving_absmax_trajectory" / ts
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print(f"window={WINDOW}, stride={STRIDE} -> n_windows per 9000-sample run = "
          f"{len(range(0, 9000 - WINDOW + 1, STRIDE))}")
    print("Loading data...")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    print(f"Clean runs: {len(proc_clean)}")

    fdf = build_feature_df(signal_df, proc_clean)
    fdf.to_csv(out / "metrics" / "moving_absmax_features.csv", index=False)
    print(f"Feature matrix: {fdf.shape[0]} runs x 4 sensors -> {out / 'metrics' / 'moving_absmax_features.csv'}")

    plot_trajectories(fdf, out / "figures")
    print(f"Saved: {out / 'figures' / 'moving_absmax_trajectory.png'} (+ .svg)")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
