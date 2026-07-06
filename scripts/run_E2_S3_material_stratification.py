#!/usr/bin/env python3
"""E2_S3: Material Stratification — 원인 3 검증.

cast_iron 케이스를 제거하고 steel 케이스만으로 학습했을 때 Case 8 RMSE 변화 측정.

해석:
  delta < 0  → Steel-only 학습 시 개선 → cast_iron 편향이 원인 (원인 3 확인)
  delta > 0  → 학습 데이터 감소(14→6)가 더 큰 악영향 → 원인 3 기각
  delta ≈ 0  → 재료 편향 효과 미미
"""
from __future__ import annotations

import json
import sys
import time as time_mod
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, SENSORS, build_raw_cases, preprocess, obs_mask,
)
from _e2_runner import eval_case8, TEST_CASE, I8_BASELINE_RMSE  # noqa: E402

TRAIN_ALL    = [c for c in CASE_SCOPE if c != TEST_CASE]       # 14 cases
STEEL_ONLY   = [5, 7, 13, 14, 15, 16]                          # steel, excl. Case 8
CAST_REMOVED = [1, 2, 3, 4, 9, 10, 11, 12]                     # 제거되는 cast_iron 케이스


def main() -> None:
    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "E2" / "S3" / f"{ts}_material_stratification"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E2_S3: Material Stratification ===")
    log("Hypothesis: Steel-only 학습 시 RMSE 개선 → cast_iron 편향이 원인")
    log(f"  A (Full):       n={len(TRAIN_ALL)}  {TRAIN_ALL}")
    log(f"  B (Steel-only): n={len(STEEL_ONLY)}  {STEEL_ONLY}")
    log(f"  Removed cast_iron: {CAST_REMOVED}")
    log(f"  I8 baseline RMSE: {I8_BASELINE_RMSE:.6f}")

    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases  = build_raw_cases(signal_df, proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    results: dict = {}
    pred_mean: dict = {}

    for label, case_ids in [("A_full", TRAIN_ALL), ("B_steel_only", STEEL_ONLY)]:
        log(f"\n[{label}] n_train={len(case_ids)}")
        t0 = time_mod.time()
        train_cases = {c: all_cases[c] for c in case_ids}
        mean_r, std_r, seed_rmses, seed_preds = eval_case8(train_cases, all_cases, device, log)
        elapsed = time_mod.time() - t0
        log(f"  → mean={mean_r:.6f}  std={std_r:.6f}  [{elapsed:.0f}s]")
        results[label] = {"mean": mean_r, "std": std_r, "seed_rmses": seed_rmses,
                          "n_train": len(case_ids)}
        pred_mean[label] = np.mean(np.stack(seed_preds, axis=0), axis=0)

    delta = results["B_steel_only"]["mean"] - results["A_full"]["mean"]
    pct   = 100.0 * delta / results["A_full"]["mean"]
    if delta < -0.005:
        finding = "CONFIRMED (원인 3 확인: Steel-only 학습 시 개선)"
    elif delta > 0.005:
        finding = "REJECTED (데이터 감소 악영향이 편향 제거보다 큼)"
    else:
        finding = "NEUTRAL (재료 편향 효과 미미)"

    log("\n=== RESULT ===")
    log(f"  A (Full):       RMSE={results['A_full']['mean']:.6f}")
    log(f"  B (Steel-only): RMSE={results['B_steel_only']['mean']:.6f}")
    log(f"  Delta: {delta:+.6f}  ({pct:+.2f}%)")
    log(f"  Finding: {finding}")

    # ── trajectory plot ────────────────────────────────────────────────────────
    c8      = all_cases[TEST_CASE]
    runs    = c8["runs"]
    vb_true = c8["vb"]
    omask   = obs_mask(TEST_CASE, runs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(runs, vb_true, "k-o", label="VB actual", lw=2, zorder=5)
    ax.scatter(runs[~omask], vb_true[~omask], color="gray", marker="o",
               facecolors="none", s=60, label="Interpolated", zorder=4)
    colors = {"A_full": "steelblue", "B_steel_only": "tomato"}
    labels_map = {
        "A_full":       f"A: Full (14)       RMSE={results['A_full']['mean']:.4f}",
        "B_steel_only": f"B: Steel-only (6)  RMSE={results['B_steel_only']['mean']:.4f}",
    }
    for key, pred in pred_mean.items():
        ax.plot(runs, pred, "--", color=colors[key], label=labels_map[key], lw=1.8)
    ax.set_title(f"E2_S3: Case 8 — Material Stratification\n{finding}")
    ax.set_xlabel("Run")
    ax.set_ylabel("VB [mm]")
    ax.legend(fontsize=9)
    ax.set_xticks(runs)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"case8_trajectory.{ext}", dpi=150)
    plt.close(fig)

    summary = {
        "experiment": "E2_S3_material_stratification",
        "hypothesis": "Steel-only 학습 시 RMSE 개선 → cast_iron 편향이 원인",
        "finding": finding,
        "delta_rmse": delta,
        "delta_pct": pct,
        "results": results,
        "execution_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)
    print(f"DELTA_RMSE={delta:+.6f}", flush=True)
    print(f"FINDING={finding}", flush=True)


if __name__ == "__main__":
    main()
