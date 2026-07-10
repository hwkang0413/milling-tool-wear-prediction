#!/usr/bin/env python3
"""Ad-hoc EDA: absmax and crest-factor trajectories across runs.

Crest factor is computed per run and sensor as:
  crest_factor = max(abs(x)) / sqrt(mean(x**2))

This is descriptive EDA only: no LOCV training and no model metrics.

Output: experiments/eda/absmax_crest_factor_trajectory/{timestamp}/
  metrics/absmax_crest_features_long.csv
  metrics/absmax_crest_features_wide.csv
  metrics/absmax_crest_vb_spearman.csv
  figures/absmax_crest_overlay_trajectory.{png,svg}
  figures/crest_factor_trajectory.{png,svg}
  figures/absmax_crest_overlay_{AC,vT,vS,aS}.{png,svg}
"""
from __future__ import annotations

import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE,
    NON_OBSERVED_RUNS,
    SENSORS_4,
    THRESH,
    parse_signal,
    preprocess,
)

SENSOR_ABBR = {"smcAC": "AC", "vib_table": "vT", "vib_spindle": "vS", "AE_spindle": "aS"}
SENSOR_ORDER = ["AC", "vT", "vS", "aS"]
COLORS = {"AC": "tab:blue", "vT": "tab:orange", "vS": "tab:green", "aS": "tab:red"}
EPS = 1e-12


def signal_stats(arr: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(arr, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0, 0.0
    absmax = float(np.max(np.abs(values)))
    rms = float(np.sqrt(np.mean(values**2)))
    crest = absmax / (rms + EPS)
    return absmax, rms, crest


def build_feature_df(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        observed = bool((c, r) not in NON_OBSERVED_RUNS)

        for sensor in SENSORS_4:
            arr = parse_signal(sr[sensor])
            if np.abs(arr).max() > THRESH:
                break
            absmax, rms, crest = signal_stats(arr)
            rows.append(
                {
                    "case": c,
                    "run": r,
                    "sensor": sensor,
                    "sensor_abbr": SENSOR_ABBR[sensor],
                    "absmax": absmax,
                    "rms": rms,
                    "crest_factor": crest,
                    "VB": float(row.VB),
                    "observed": observed,
                }
            )
        else:
            continue

        rows = [x for x in rows if not (x["case"] == c and x["run"] == r)]

    long_df = pd.DataFrame(rows)
    wide_df = long_df.pivot_table(
        index=["case", "run", "VB", "observed"],
        columns="sensor_abbr",
        values=["absmax", "rms", "crest_factor"],
        aggfunc="first",
    )
    wide_df.columns = [f"{sensor}_{metric}" for metric, sensor in wide_df.columns]
    wide_df = wide_df.reset_index()
    wide_df = wide_df[["case", "run", "VB", "observed"] + [
        f"{sensor}_{metric}"
        for sensor in SENSOR_ORDER
        for metric in ["absmax", "rms", "crest_factor"]
        if f"{sensor}_{metric}" in wide_df.columns
    ]]
    return long_df, wide_df


def minmax(values: pd.Series | np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    if not np.any(finite):
        return np.zeros_like(v)
    lo, hi = float(np.nanmin(v[finite])), float(np.nanmax(v[finite]))
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)


def _setup_axes(cases: list[int], ncol: int = 5):
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    return fig, axes, nrow, ncol


def _finish_grid(fig, axes, cases: list[int], nrow: int, ncol: int, title: str, out_path: Path) -> None:
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    fig.legend(
        dedup.values(),
        dedup.keys(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(len(dedup), 8),
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(title, y=0.995, fontsize=12)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_overlay_all(wide_df: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(wide_df["case"].unique())
    fig, axes, nrow, ncol = _setup_axes(cases)
    for i, case_id in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = wide_df[wide_df["case"] == case_id].sort_values("run")
        runs = ct["run"].to_numpy()
        obs = ct["observed"].to_numpy(bool)
        for sensor in SENSOR_ORDER:
            abs_col = f"{sensor}_absmax"
            crest_col = f"{sensor}_crest_factor"
            if abs_col in ct:
                ax.plot(runs, minmax(ct[abs_col]), color=COLORS[sensor], lw=1.1, alpha=0.85, label=f"{sensor} absmax")
            if crest_col in ct:
                ax.plot(runs, minmax(ct[crest_col]), color=COLORS[sensor], lw=1.1, alpha=0.85,
                        ls="--", label=f"{sensor} crest")
        vb_n = minmax(ct["VB"])
        ax.plot(runs, vb_n, "k-", lw=1.25, zorder=3, label="VB")
        ax.scatter(runs[~obs], vb_n[~obs], facecolors="none", edgecolors="gray", s=20, zorder=4, label="non-observed VB")
        ax.set_title(f"Case {case_id}", fontsize=9)
        ax.set_xlabel("run")
        ax.set_ylabel("min-max normalized")
        ax.tick_params(labelsize=8)
    _finish_grid(
        fig,
        axes,
        cases,
        nrow,
        ncol,
        "Absmax vs Crest Factor overlay by sensor (per-case min-max normalized)",
        out_dir / "absmax_crest_overlay_trajectory",
    )


def plot_overlay_by_sensor(wide_df: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(wide_df["case"].unique())
    for sensor in SENSOR_ORDER:
        fig, axes, nrow, ncol = _setup_axes(cases)
        for i, case_id in enumerate(cases):
            ax = axes[i // ncol][i % ncol]
            ct = wide_df[wide_df["case"] == case_id].sort_values("run")
            runs = ct["run"].to_numpy()
            obs = ct["observed"].to_numpy(bool)
            ax.plot(runs, minmax(ct[f"{sensor}_absmax"]), color=COLORS[sensor], lw=1.5, label=f"{sensor} absmax")
            ax.plot(runs, minmax(ct[f"{sensor}_crest_factor"]), color=COLORS[sensor], lw=1.5, ls="--",
                    label=f"{sensor} crest")
            vb_n = minmax(ct["VB"])
            ax.plot(runs, vb_n, "k-", lw=1.25, zorder=3, label="VB")
            ax.scatter(runs[~obs], vb_n[~obs], facecolors="none", edgecolors="gray", s=20,
                       zorder=4, label="non-observed VB")
            ax.set_title(f"Case {case_id}", fontsize=9)
            ax.set_xlabel("run")
            ax.set_ylabel("min-max normalized")
            ax.tick_params(labelsize=8)
        _finish_grid(
            fig,
            axes,
            cases,
            nrow,
            ncol,
            f"{sensor}: Absmax vs Crest Factor overlay (per-case min-max normalized)",
            out_dir / f"absmax_crest_overlay_{sensor}",
        )


def plot_crest_only(wide_df: pd.DataFrame, out_dir: Path) -> None:
    cases = sorted(wide_df["case"].unique())
    fig, axes, nrow, ncol = _setup_axes(cases)
    for i, case_id in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        ct = wide_df[wide_df["case"] == case_id].sort_values("run")
        runs = ct["run"].to_numpy()
        obs = ct["observed"].to_numpy(bool)
        for sensor in SENSOR_ORDER:
            col = f"{sensor}_crest_factor"
            if col in ct:
                ax.plot(runs, minmax(ct[col]), color=COLORS[sensor], lw=1.2, alpha=0.85, label=sensor)
        vb_n = minmax(ct["VB"])
        ax.plot(runs, vb_n, "k--", lw=1.3, zorder=3, label="VB")
        ax.scatter(runs[~obs], vb_n[~obs], facecolors="none", edgecolors="gray", s=20, zorder=4, label="non-observed VB")
        ax.set_title(f"Case {case_id}", fontsize=9)
        ax.set_xlabel("run")
        ax.set_ylabel("min-max normalized")
        ax.tick_params(labelsize=8)
    _finish_grid(
        fig,
        axes,
        cases,
        nrow,
        ncol,
        "Crest Factor trajectory by sensor (absmax / RMS; per-case min-max normalized)",
        out_dir / "crest_factor_trajectory",
    )


def compute_spearman(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sensor, sensor_abbr), sub in long_df.groupby(["sensor", "sensor_abbr"]):
        rec = {"sensor": sensor, "sensor_abbr": sensor_abbr, "n_all": int(len(sub))}
        obs = sub[sub["observed"]].copy()
        rec["n_observed"] = int(len(obs))
        for value_col in ["absmax", "rms", "crest_factor"]:
            for suffix, sdf in [("all", sub), ("observed", obs)]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho, p = spearmanr(sdf[value_col], sdf["VB"])
                rec[f"spearman_{value_col}_{suffix}"] = float(rho) if np.isfinite(rho) else 0.0
                rec[f"p_{value_col}_{suffix}"] = float(p) if np.isfinite(p) else 1.0
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("spearman_crest_factor_observed", ascending=False)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "eda" / "absmax_crest_factor_trajectory" / ts
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    print(f"Clean runs: {len(proc_clean)}")

    long_df, wide_df = build_feature_df(signal_df, proc_clean)
    corr_df = compute_spearman(long_df)
    long_path = out / "metrics" / "absmax_crest_features_long.csv"
    wide_path = out / "metrics" / "absmax_crest_features_wide.csv"
    corr_path = out / "metrics" / "absmax_crest_vb_spearman.csv"
    long_df.to_csv(long_path, index=False)
    wide_df.to_csv(wide_path, index=False)
    corr_df.to_csv(corr_path, index=False)
    print(f"Saved: {long_path} ({len(long_df)} rows)")
    print(f"Saved: {wide_path} ({wide_df.shape[0]} runs x {wide_df.shape[1]} columns)")
    print(f"Saved: {corr_path}")

    plot_overlay_all(wide_df, out / "figures")
    plot_overlay_by_sensor(wide_df, out / "figures")
    plot_crest_only(wide_df, out / "figures")
    print(f"Saved figures under: {out / 'figures'}")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
