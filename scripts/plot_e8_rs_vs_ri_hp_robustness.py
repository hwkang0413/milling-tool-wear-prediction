#!/usr/bin/env python3
"""E8_S1 visualization: does RS beat RI regardless of hyperparameter choice?

Two views of the same grid_results.csv (one row per (model, hyperparameter
combo) LOCV-15 seed=0 RMSE):
  1. Per-model box+strip plot, ordered by median RMSE, colored by family
     (RS vs RI) — shows the full spread per model, not just its best point.
  2. ECDF overlay, RS-pooled vs RI-pooled — shows whether RS's distribution
     stochastically dominates RI's across the whole hyperparameter space.

Reads the most recently modified E8_S1 grid_results.csv (the sweep is
resumable/checkpointed and may still be in progress when this is run).

Output: experiments/analysis/{timestamp}_e8_rs_vs_ri_hp_robustness/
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

# Same RS/RI classification as _e8_hpo_sweep / run_E8_S1_hpo_sensitivity_sweep.py
RS_MODELS = {"FeatGRU", "FeatLSTM", "FeatTCN", "ReprGRU", "ReprLSTM", "ReprTCN", "WDCNN",
             "Otic2025_FactoredLSTM", "benchmark2026_ExtraTreesLSTM", "Mo2023_SDNN_stacked",
             "Sun2025_KATCN"}

COLOR_RS = "#2a78d6"   # palette slot 1 (blue)
COLOR_RI = "#e34948"   # palette slot 6 (red)


def find_latest_grid_csv() -> Path:
    candidates = sorted(
        (ROOT / "experiments/executions/class_E/E8/S1").glob("*/metrics/grid_results.csv"),
        key=lambda p: p.stat().st_mtime,
    )
    non_smoke = [p for p in candidates if "smoke" not in str(p)]
    return (non_smoke or candidates)[-1]


def main() -> None:
    src = find_latest_grid_csv()
    df = pd.read_csv(src)
    df["family"] = df["model"].map(lambda m: "RS" if m in RS_MODELS else "RI")

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/analysis" / f"{ts}_e8_rs_vs_ri_hp_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "grid_results_snapshot.csv", index=False)

    # ─── Chart 1: per-model box + strip, ordered by median RMSE ──────────────
    order = df.groupby("model")["rmse"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(max(10, 0.55 * len(order)), 5.5))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        vals = df.loc[df["model"] == m, "rmse"].to_numpy()
        color = COLOR_RS if m in RS_MODELS else COLOR_RI
        bp = ax.boxplot([vals], positions=[i], widths=0.55, patch_artist=True,
                         showfliers=False, zorder=2)
        bp["boxes"][0].set_facecolor("none")
        bp["boxes"][0].set_edgecolor(color)
        bp["boxes"][0].set_linewidth(1.4)
        for key in ("whiskers", "caps"):
            for line in bp[key]:
                line.set_color(color)
                line.set_linewidth(1.2)
        bp["medians"][0].set_color(color)
        bp["medians"][0].set_linewidth(1.8)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(i + jitter, vals, s=14, color=color, alpha=0.55, zorder=1,
                   edgecolors="none")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (LOCV-15, seed=0, per HP grid point)")
    ax.set_title("E8_S1: HPO-sensitivity grid — RMSE spread per model\n"
                  "(RS = run-level sequential, RI = run-independent; every point is one hyperparameter combo)",
                  fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color=COLOR_RS, lw=2, label="RS (run-level sequential)"),
        Line2D([0], [0], color=COLOR_RI, lw=2, label="RI (run-independent)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "e8_box_strip_by_model.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "e8_box_strip_by_model.svg", bbox_inches="tight")
    plt.close(fig)

    # ─── Chart 2: ECDF, RS-pooled vs RI-pooled ────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for family, color in (("RS", COLOR_RS), ("RI", COLOR_RI)):
        vals = np.sort(df.loc[df["family"] == family, "rmse"].to_numpy())
        y = np.arange(1, len(vals) + 1) / len(vals)
        ax.step(vals, y, where="post", color=color, linewidth=2.0,
                label=f"{family} (n={len(vals)})")
    ax.set_xlabel("RMSE (LOCV-15, seed=0, per HP grid point)")
    ax.set_ylabel("Fraction of grid points ≤ RMSE")
    ax.set_title("E8_S1: ECDF of RMSE across the hyperparameter grid\n"
                  "RS curve entirely left of RI → RS dominates at every quantile", fontsize=10)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "e8_ecdf_rs_vs_ri.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "e8_ecdf_rs_vs_ri.svg", bbox_inches="tight")
    plt.close(fig)

    print(f"source={src}")
    print(f"models included: {sorted(df['model'].unique())}")
    print(f"RS median={df.loc[df.family=='RS','rmse'].median():.5f}  "
          f"RI median={df.loc[df.family=='RI','rmse'].median():.5f}")
    print(f"Wrote {out_dir}")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
