#!/usr/bin/env python3
"""E7 prediction trajectory overlay — all reimplemented-paper models + our own
official models, on the same per-case VB trajectory grid (LOCV-15 runs).

Models included:
  - Ours: FeatLSTM, FeatGRU, FeatTCN (I8-HPO, from I8_S5)
  - Otic2025: Factored_1layer (from E7_S2, renamed from factored_1layer)
  - benchmark2026: ExtraTrees-LSTM (from E7_S3)
  - Mo2023: Mo2023_CNN, Mo2023_GRU, Mo2023_RNN, Mo2023_S_DNN, Mo2023_LSTM (from E7_S4)
  - Sun2025: KA-TCN (from E7_S5, renamed from KA_TCN_knowledge)

Output: experiments/analysis/{timestamp}_e7_prediction_trajectory_overlay/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402

SOURCES = [
    ("experiments/executions/class_I/I8/S5/2026-07-08_195459_best_confirm_3stat/metrics/predictions.csv",
     {"FeatLSTM": "FeatLSTM", "FeatGRU": "FeatGRU", "FeatTCN": "FeatTCN"}),
    ("experiments/executions/class_E/E7/S2/2026-07-10_174910_otic2025_factored_lstm/metrics/predictions.csv",
     {"factored_1layer": "Factored_1layer"}),
    ("experiments/executions/class_E/E7/S3/2026-07-10_184806_benchmark2026_extratrees_lstm/metrics/predictions.csv",
     {"ExtraTrees_LSTM": "ExtraTrees-LSTM"}),
    ("experiments/executions/class_E/E7/S4/2026-07-10_184947_mo2023_sdnn_stacking/metrics/predictions.csv",
     {"CNN_alone": "Mo2023_CNN", "GRU_alone": "Mo2023_GRU", "RNN_alone": "Mo2023_RNN",
      "S_DNN_stacked": "Mo2023_S_DNN", "LSTM_alone": "Mo2023_LSTM"}),
    ("experiments/executions/class_E/E7/S5/2026-07-10_175120_sun2025_katcn_knowledge/metrics/predictions.csv",
     {"KA_TCN_knowledge": "KA-TCN"}),
]

MODEL_ORDER = [
    "FeatLSTM", "FeatGRU", "FeatTCN", "Factored_1layer",
    "Mo2023_CNN", "Mo2023_GRU", "Mo2023_RNN", "Mo2023_S_DNN", "Mo2023_LSTM",
    "KA-TCN", "ExtraTrees-LSTM",
]


def main() -> None:
    frames = []
    for rel_path, rename in SOURCES:
        path = ROOT / rel_path
        df = pd.read_csv(path)
        df = df[df["model"].isin(rename)].copy()
        df["model"] = df["model"].map(rename)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)

    missing = set(MODEL_ORDER) - set(combined["model"].unique())
    if missing:
        raise SystemExit(f"Missing models in combined predictions: {missing}")

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments/analysis" / f"{ts}_e7_prediction_trajectory_overlay"
    out_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_dir / "combined_predictions.csv", index=False)

    plot_case_trajectories(
        combined, out_dir, models=MODEL_ORDER, ncol=5,
        title="E7: FeatLSTM/FeatGRU/FeatTCN(ours) vs Otic2025/benchmark2026/Mo2023/Sun2025 reimpl — LOCV-15",
        filename="e7_prediction_trajectory_overlay",
    )
    print(f"Wrote {out_dir}/e7_prediction_trajectory_overlay.{{png,svg}}")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
