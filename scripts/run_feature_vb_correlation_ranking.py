#!/usr/bin/env python3
"""Ad-hoc EDA: rank all (stat x sensor) features by Spearman correlation with VB.

Revisits the extended feature pool from I17_S1 (12 stats x 4 fixed sensors = 48
features: mean/rms/std/absmax/skew/kurtosis/ptp/crest/spec_centroid/spec_energy/
spec_dom_power/spec_entropy over AC+vT+vS+aS) — I17_S1 only looked at *inter-feature*
correlation (redundancy). This script instead correlates each feature against the
target VB itself, to rank which raw statistics carry the most (monotonic) signal.

Per user instruction, VB here includes runs without a directly observed measurement
(NON_OBSERVED_RUNS, filled by within-case interpolation) and the EXTRAPOLATED_RUNS
policy value (Case7 Run8) — i.e. all 164 "clean" runs from the current official
`preprocess()` (run_B1_S7), not just the observed-VB-only subset used for RMSE
evaluation. Interpolated/extrapolated points are marked (not observed) in the CSV and
shown as open markers in the scatter plots so they are not confused with directly
measured VB.

This is pure descriptive EDA (no model fit, no LOCV) — not registered as a B/I/E
ledger experiment, just a standalone analysis artifact.

Output: experiments/eda/feature_vb_correlation/{timestamp}/
  metrics/feature_vb_correlation.csv   (48 rows, sorted by |Spearman rho| desc)
  figures/top8_feature_vb_scatter.{png,svg}   (2x4 grid, top-8 by |rho|)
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I17_S1_feature_pool_correlation import (  # noqa: E402
    FIXED_SENSORS, SENSOR_ABBR, STAT_NAMES, extract_features_extended,
)
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS, preprocess, parse_signal, obs_mask,
)

TOP_N = 8


def build_feature_vb_matrix(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        rec = {"case": c, "run": r, "VB": float(row.VB),
               "observed": bool((c, r) not in NON_OBSERVED_RUNS)}
        for s in FIXED_SENSORS:
            feats = extract_features_extended(parse_signal(sr[s]))
            for name, val in zip(STAT_NAMES, feats):
                rec[f"{SENSOR_ABBR[s]}_{name}"] = val
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "eda" / "feature_vb_correlation" / ts
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + FIXED_SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)   # official protocol: +EXTRAPOLATED_RUNS, interior-interpolated VB
    n_non_observed = sum(1 for row in proc_clean.itertuples(index=False)
                         if (int(row.case), int(row.run)) in NON_OBSERVED_RUNS)
    print(f"Clean runs: {len(proc_clean)} (observed={len(proc_clean) - n_non_observed}, "
          f"non-observed/interpolated={n_non_observed}, incl. EXTRAPOLATED_RUNS)")

    fdf = build_feature_vb_matrix(signal_df, proc_clean)
    feat_cols = [c for c in fdf.columns if c not in ("case", "run", "VB", "observed")]
    print(f"Feature matrix: {fdf.shape[0]} runs x {len(feat_cols)} features")

    results = []
    for col in feat_cols:
        sensor_abbr, stat = col.split("_", 1)
        rho, p = spearmanr(fdf[col].values, fdf["VB"].values)
        results.append({"sensor": sensor_abbr, "stat": stat, "feature": col,
                        "spearman_rho": float(rho), "abs_spearman": float(abs(rho)),
                        "p_value": float(p), "n": len(fdf)})
    res_df = pd.DataFrame(results).sort_values("abs_spearman", ascending=False).reset_index(drop=True)
    res_df.to_csv(out / "metrics" / "feature_vb_correlation.csv", index=False)
    print(f"\nTop-{TOP_N} by |Spearman rho| vs VB:")
    print(res_df.head(TOP_N).to_string(index=False))

    top8 = res_df.head(TOP_N)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for ax, (_, r) in zip(axes.flat, top8.iterrows()):
        col = r["feature"]
        obs = fdf["observed"].values
        ax.scatter(fdf.loc[obs, col], fdf.loc[obs, "VB"], s=14, c="tab:blue", alpha=0.7,
                  label="observed")
        ax.scatter(fdf.loc[~obs, col], fdf.loc[~obs, "VB"], s=24, facecolors="none",
                  edgecolors="tab:gray", linewidths=1.0, label="interpolated/extrapolated")
        ax.set_title(f"{r['sensor']}_{r['stat']}\nSpearman ρ={r['spearman_rho']:+.3f} (p={r['p_value']:.1e})",
                    fontsize=10)
        ax.set_xlabel(col); ax.set_ylabel("VB [mm]")
    axes.flat[0].legend(fontsize=7, loc="best")
    fig.suptitle(f"Top-{TOP_N} feature x sensor by |Spearman ρ| vs VB "
                f"(n={len(fdf)} runs, incl. interpolated/extrapolated)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out / "figures" / "top8_feature_vb_scatter.png", dpi=140, bbox_inches="tight")
    fig.savefig(out / "figures" / "top8_feature_vb_scatter.svg", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved:\n  {out / 'metrics' / 'feature_vb_correlation.csv'}\n"
          f"  {out / 'figures' / 'top8_feature_vb_scatter.png'} (+ .svg)")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
