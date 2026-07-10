#!/usr/bin/env python3
"""Ad-hoc EDA: FFT band-energy feature, case-wise trajectory across runs.

This script computes frequency-band energy trajectories for the official NASA
4-sensor set. It is descriptive EDA only: no LOCV training and no model metrics.

Band definition uses normalized one-sided FFT frequency because this repo's NASA
raw_signal.csv does not carry an explicit sampling rate:
  - low:  [0.00, 0.10)
  - mid:  [0.10, 0.25)
  - high: [0.25, 0.50]

Before FFT, each run signal is mean-centered so the low band is not dominated by
the DC/offset component. Energy is reported as mean squared FFT magnitude within
the band; energy_fraction normalizes the three bands per (case, run, sensor).

Output: experiments/eda/band_energy_trajectory/{timestamp}/
  metrics/band_energy_features_long.csv
  metrics/band_energy_features_wide.csv
  metrics/band_energy_vb_spearman.csv
  figures/band_energy_trajectory_{low,mid,high}.{png,svg}
  figures/band_energy_fraction_trajectory_{low,mid,high}.{png,svg}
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
BANDS = {
    "low": (0.00, 0.10),
    "mid": (0.10, 0.25),
    "high": (0.25, 0.50),
}


def fft_band_energy(arr: np.ndarray) -> dict[str, float]:
    """Return mean squared FFT magnitude in normalized frequency bands."""
    values = np.asarray(arr, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {band: 0.0 for band in BANDS}

    centered = values - float(np.mean(values))
    mag = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(centered.size, d=1.0)

    out: dict[str, float] = {}
    for band, (lo, hi) in BANDS.items():
        if band == "high":
            mask = (freqs >= lo) & (freqs <= hi)
        else:
            mask = (freqs >= lo) & (freqs < hi)
        out[band] = float(np.mean(mag[mask] ** 2)) if np.any(mask) else 0.0
    return out


def build_feature_df(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        observed = bool((c, r) not in NON_OBSERVED_RUNS)
        skip = False
        sensor_band_energy: dict[str, dict[str, float]] = {}
        for sensor in SENSORS_4:
            arr = parse_signal(sr[sensor])
            if np.abs(arr).max() > THRESH:
                skip = True
                break
            sensor_band_energy[sensor] = fft_band_energy(arr)
        if skip:
            continue

        for sensor in SENSORS_4:
            energies = sensor_band_energy[sensor]
            denom = float(sum(energies.values()))
            for band, energy in energies.items():
                rows.append(
                    {
                        "case": c,
                        "run": r,
                        "sensor": sensor,
                        "sensor_abbr": SENSOR_ABBR[sensor],
                        "band": band,
                        "band_lo_norm": BANDS[band][0],
                        "band_hi_norm": BANDS[band][1],
                        "band_energy": energy,
                        "energy_fraction": energy / denom if denom > 0 else 0.0,
                        "VB": float(row.VB),
                        "observed": observed,
                    }
                )

    long_df = pd.DataFrame(rows)
    wide_df = long_df.pivot_table(
        index=["case", "run", "VB", "observed"],
        columns=["sensor_abbr", "band"],
        values=["band_energy", "energy_fraction"],
        aggfunc="first",
    )
    wide_df.columns = [f"{metric}_{sensor}_{band}" for metric, sensor, band in wide_df.columns]
    wide_df = wide_df.reset_index()
    return long_df, wide_df


def minmax(series: pd.Series) -> np.ndarray:
    v = series.to_numpy(dtype=float)
    finite = np.isfinite(v)
    if not np.any(finite):
        return np.zeros_like(v)
    lo, hi = float(np.nanmin(v[finite])), float(np.nanmax(v[finite]))
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)


def plot_trajectories(long_df: pd.DataFrame, out_dir: Path, value_col: str, stem_prefix: str) -> None:
    colors = {"AC": "tab:blue", "vT": "tab:orange", "vS": "tab:green", "aS": "tab:red"}
    cases = sorted(long_df["case"].unique())
    out_dir.mkdir(parents=True, exist_ok=True)

    for band in BANDS:
        fig, axes = plt.subplots(3, 5, figsize=(20, 9), squeeze=False)
        for i, case_id in enumerate(cases):
            ax = axes[i // 5][i % 5]
            case_band = long_df[(long_df["case"] == case_id) & (long_df["band"] == band)].sort_values("run")
            runs = sorted(case_band["run"].unique())
            vb_df = case_band.drop_duplicates(["case", "run"]).sort_values("run")
            obs = vb_df["observed"].to_numpy(bool)
            vb_n = minmax(vb_df["VB"])

            for sensor_abbr in ["AC", "vT", "vS", "aS"]:
                sub = case_band[case_band["sensor_abbr"] == sensor_abbr].sort_values("run")
                if sub.empty:
                    continue
                ax.plot(
                    sub["run"].to_numpy(),
                    minmax(sub[value_col]),
                    lw=1.2,
                    alpha=0.85,
                    color=colors[sensor_abbr],
                    label=sensor_abbr,
                )
            ax.plot(vb_df["run"].to_numpy(), vb_n, "k--", lw=1.3, zorder=3, label="VB (norm.)")
            ax.scatter(
                vb_df["run"].to_numpy()[~obs],
                vb_n[~obs],
                facecolors="none",
                edgecolors="gray",
                s=20,
                zorder=4,
                label="Interpolated VB",
            )
            ax.set_title(f"Case {case_id}", fontsize=9)
            ax.set_xlabel("run")
            ax.set_ylabel("min-max normalized")
            ax.tick_params(labelsize=8)
            if len(runs) <= 8:
                ax.set_xticks(runs)

        for j in range(len(cases), 15):
            axes[j // 5][j % 5].axis("off")

        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(len(labels), 6),
            fontsize=8,
            frameon=False,
        )
        if value_col == "band_energy":
            value_desc = "mean squared FFT magnitude"
        else:
            value_desc = "fraction within low/mid/high bands per sensor"
        fig.suptitle(
            f"FFT {band} band energy trajectory ({value_desc}; mean-centered signal, normalized freq {BANDS[band]})",
            y=0.995,
            fontsize=12,
        )
        fig.tight_layout(rect=[0, 0.05, 1, 0.96])
        fig.savefig(out_dir / f"{stem_prefix}_{band}.png", dpi=140, bbox_inches="tight")
        fig.savefig(out_dir / f"{stem_prefix}_{band}.svg", bbox_inches="tight")
        plt.close(fig)


def compute_spearman(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sensor, sensor_abbr, band), sub in long_df.groupby(["sensor", "sensor_abbr", "band"]):
        sub = sub.sort_values(["case", "run"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_raw, p_raw = spearmanr(sub["band_energy"], sub["VB"])
            r_frac, p_frac = spearmanr(sub["energy_fraction"], sub["VB"])
        rows.append(
            {
                "sensor": sensor,
                "sensor_abbr": sensor_abbr,
                "band": band,
                "spearman_band_energy": float(r_raw) if np.isfinite(r_raw) else 0.0,
                "p_band_energy": float(p_raw) if np.isfinite(p_raw) else 1.0,
                "spearman_energy_fraction": float(r_frac) if np.isfinite(r_frac) else 0.0,
                "p_energy_fraction": float(p_frac) if np.isfinite(p_frac) else 1.0,
                "n": int(len(sub)),
            }
        )
    return pd.DataFrame(rows).sort_values("spearman_band_energy", ascending=False)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "eda" / "band_energy_trajectory" / ts
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    print(f"Clean runs: {len(proc_clean)}")
    print(f"Bands: {BANDS}")

    long_df, wide_df = build_feature_df(signal_df, proc_clean)
    corr_df = compute_spearman(long_df)
    long_path = out / "metrics" / "band_energy_features_long.csv"
    wide_path = out / "metrics" / "band_energy_features_wide.csv"
    corr_path = out / "metrics" / "band_energy_vb_spearman.csv"
    long_df.to_csv(long_path, index=False)
    wide_df.to_csv(wide_path, index=False)
    corr_df.to_csv(corr_path, index=False)
    print(f"Saved: {long_path} ({len(long_df)} rows)")
    print(f"Saved: {wide_path} ({wide_df.shape[0]} runs x {wide_df.shape[1]} columns)")
    print(f"Saved: {corr_path}")

    plot_trajectories(long_df, out / "figures", "band_energy", "band_energy_trajectory")
    plot_trajectories(long_df, out / "figures", "energy_fraction", "band_energy_fraction_trajectory")
    print(f"Saved figures under: {out / 'figures'}")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
