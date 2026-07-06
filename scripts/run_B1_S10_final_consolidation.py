#!/usr/bin/env python3
"""B1_S10 (Notion label: B1_F) — final consolidated table across ALL implemented models.

Merges already-computed, protocol-identical results (all under the official B1_S7
baseline protocol: mask=45 4-sensor, EXTRAPOLATED_RUNS, MSE, LOCV-15 observed-VB-only,
5-seed for stochastic models):
  1. B1_S7  — 16 official models + CarryForward (17 rows)
  2. B4_S2  — ReprTCN "ordered" arm (new model, added one day after B1_S7 ran)
  3. B1_S11 — SignalCNN/SignalGRU/SignalLSTM (run-independent raw-signal encoders,
              SignalLSTM new; SignalCNN/SignalGRU re-run replacing their stale B1_S4 numbers)

cai2020_hybridLSTM (B1_S9) is EXCLUDED per user instruction (2026-07-06) — put on hold
due to intractable runtime (raw-signal LSTM with hidden=256/3-layer, tens of hours
projected for the full run); only a structural smoke-test exists, not an official number.
mo2023_SDNN is explicitly excluded per user instruction (2026-07-06) — dormant, never
wired into the current LOCV-15 pipeline, out of scope for this consolidation.
han2025_symbolicRegression (B1_S8) is a separate deliberate A3-exception experiment
(single AC-current channel only) and is reported alongside as a distinct row —
NEGATIVE, included for completeness of "every implemented model" but not on the
same A3 footing as the rest.

No new training happens here — this script only locates, merges, and re-renders
the already-computed predictions/aggregates into one final table + figure set.

Output: experiments/executions/class_B/B1/S10/{timestamp}_final_all_models/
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

from _artifacts import locv_metrics_from_predictions, plot_case_trajectories, save_predictions  # noqa: E402

# ─── Source execution directories (fill in latest timestamped dirs before running) ──
B1_S7_DIR = ROOT / "experiments/executions/class_B/B1/S7/2026-07-03_085413_all16_official_baseline"
B1_S8_DIR = ROOT / "experiments/executions/class_B/B1/S8/2026-07-03_105913_physics_symbolic_regression"
B4_S2_DIR = ROOT / "experiments/executions/class_B/B4/S2/2026-07-03_101420_shuffled_ablation_repr"
B1_S11_DIR = None   # filled at runtime from the latest non-smoke B1/S11 execution


def find_latest(subdir: str) -> Path:
    root = ROOT / "experiments/executions/class_B/B1" / subdir
    candidates = sorted(p for p in root.iterdir() if p.is_dir() and "smoke" not in p.name)
    if not candidates:
        raise FileNotFoundError(f"No non-smoke B1/{subdir} execution found.")
    return candidates[-1]


def main() -> None:
    global B1_S11_DIR
    B1_S11_DIR = find_latest("S11")

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/executions/class_B/B1/S10" / f"{ts}_final_all_models"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines = []

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B1_S10 (B1_F): consolidating all implemented models into one final table ===")
    log(f"B1_S7 source:  {B1_S7_DIR}")
    log(f"B1_S8 source:  {B1_S8_DIR}")
    log(f"B4_S2 source:  {B4_S2_DIR}")
    log(f"B1_S11 source: {B1_S11_DIR}")

    s7 = pd.read_csv(B1_S7_DIR / "metrics" / "predictions.csv")

    s8 = pd.read_csv(B1_S8_DIR / "metrics" / "predictions.csv")
    s8 = s8[s8["model"] != "CarryForward"].copy()   # already in s7, avoid duplicate rows
    s8["model"] = s8["model"].str.replace("SymRegRecursive_", "han2025_symbolicRegression_", regex=False)

    b4 = pd.read_csv(B4_S2_DIR / "metrics" / "predictions.csv")
    reprtcn = b4[b4["model"] == "ReprTCN_ordered"].copy()
    reprtcn["model"] = "ReprTCN"

    s11 = pd.read_csv(B1_S11_DIR / "metrics" / "predictions.csv")

    combined = pd.concat([s7, s8, reprtcn, s11], ignore_index=True)
    n_models = combined["model"].nunique()
    log(f"Combined predictions: {len(combined)} rows, {n_models} models: {sorted(combined['model'].unique())}")

    pred_df = save_predictions(combined.to_dict("records"), out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df = metric_df.sort_values("rmse_mean").reset_index(drop=True)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    metric_df.rename(columns={"rmse_mean": "mean", "rmse_std": "std"})[
        ["model", "mean", "std", "n_seed"]
    ].to_csv(out_dir / "metrics" / "aggregate.csv", index=False)

    plot_case_trajectories(pred_df, out_dir / "figures",
                            title="B1_F: All implemented models, Case-wise VB Trajectory")

    stochastic_hint = {"RandomForest", "FeatureMLP", "FeatGRU", "FeatLSTM", "FeatTCN", "BNN",
                        "ReprGRU", "ReprLSTM", "WDCNN", "ReprTCN",
                        "SignalCNN", "SignalGRU", "SignalLSTM",
                        "han2025_symbolicRegression_initA", "han2025_symbolicRegression_initB",
                        "han2025_symbolicRegression_initC"}
    order = metric_df["model"].tolist()
    means = metric_df["rmse_mean"].tolist()
    stds = metric_df["rmse_std"].tolist()
    colors = ["#cccccc" if m == "CarryForward" else
              ("#9467bd" if m in stochastic_hint else "#1f77b4") for m in order]
    fig, ax = plt.subplots(figsize=(16, 6))
    x = np.arange(len(order))
    bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.9)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003, f"{mean:.4f}",
                ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("B1_F: All implemented models — final consolidated baseline")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(str(out_dir / "figures" / "b1_final_all_models.png"), dpi=150, bbox_inches="tight")
    fig.savefig(str(out_dir / "figures" / "b1_final_all_models.svg"), bbox_inches="tight")
    plt.close(fig)

    log("\n=== FINAL SUMMARY (sorted by RMSE) ===")
    for _, row in metric_df.iterrows():
        log(f"  {row['model']:<20} RMSE={row['rmse_mean']:.6f} ± {row['rmse_std']:.6f}  n_seed={int(row['n_seed'])}")

    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
