#!/usr/bin/env python3
"""E2_S4: Sequence Length Truncation — 원인 4 검증.

모든 학습 케이스를 Case 8과 동일한 최대 6 runs로 truncate하여 학습했을 때
Case 8 RMSE 변화를 측정한다.

해석:
  delta < 0  → 긴 시퀀스 패턴이 오히려 방해 → 원인 4 확인
  delta > 0  → 데이터 손실(후반 run 제거)이 더 큰 악영향 → 원인 4 기각
  delta ≈ 0  → 시퀀스 길이 효과 미미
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
from _e2_runner import eval_case8, truncate_case, TEST_CASE, I8_BASELINE_RMSE  # noqa: E402

MAX_RUNS  = 6   # Case 8의 실제 run 수와 동일
TRAIN_ALL = [c for c in CASE_SCOPE if c != TEST_CASE]   # 14 cases


def main() -> None:
    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "E2" / "S4" / f"{ts}_seq_truncation"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E2_S4: Sequence Length Truncation ===")
    log(f"Hypothesis: Max-{MAX_RUNS} runs 학습 시 RMSE 개선 → 긴 시퀀스가 방해")
    log(f"  A (Full-length):  전체 run 사용")
    log(f"  B (Max-{MAX_RUNS}):       모든 학습 케이스 최대 {MAX_RUNS} runs truncate")
    log(f"  I8 baseline RMSE: {I8_BASELINE_RMSE:.6f}")

    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases  = build_raw_cases(signal_df, proc_clean)

    # truncate된 케이스 준비 (학습용만; test Case 8은 그대로)
    all_cases_trunc = {cid: truncate_case(all_cases[cid], MAX_RUNS) for cid in CASE_SCOPE}
    all_cases_trunc[TEST_CASE] = all_cases[TEST_CASE]  # test case 원본 유지

    orig_lens  = {c: all_cases[c]["n_runs"] for c in TRAIN_ALL}
    trunc_lens = {c: all_cases_trunc[c]["n_runs"] for c in TRAIN_ALL}
    changed = {c: (orig_lens[c], trunc_lens[c]) for c in TRAIN_ALL if orig_lens[c] != trunc_lens[c]}
    log(f"\nTruncated cases (orig → {MAX_RUNS}):")
    for cid, (orig, trunc) in sorted(changed.items()):
        log(f"  Case {cid}: {orig} → {trunc}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"\nDevice: {device}")

    results: dict = {}
    pred_mean: dict = {}

    # Condition A: full-length
    log(f"\n[A_full] Full-length training")
    t0 = time_mod.time()
    train_full = {c: all_cases[c] for c in TRAIN_ALL}
    mean_r, std_r, seed_rmses, seed_preds = eval_case8(train_full, all_cases, device, log)
    elapsed = time_mod.time() - t0
    log(f"  → mean={mean_r:.6f}  std={std_r:.6f}  [{elapsed:.0f}s]")
    results["A_full"] = {"mean": mean_r, "std": std_r, "seed_rmses": seed_rmses,
                         "n_train": len(TRAIN_ALL)}
    pred_mean["A_full"] = np.mean(np.stack(seed_preds, axis=0), axis=0)

    # Condition B: truncated
    log(f"\n[B_trunc] Max-{MAX_RUNS}-runs training")
    t0 = time_mod.time()
    train_trunc = {c: all_cases_trunc[c] for c in TRAIN_ALL}
    mean_r, std_r, seed_rmses, seed_preds = eval_case8(train_trunc, all_cases, device, log)
    elapsed = time_mod.time() - t0
    log(f"  → mean={mean_r:.6f}  std={std_r:.6f}  [{elapsed:.0f}s]")
    results["B_trunc"] = {"mean": mean_r, "std": std_r, "seed_rmses": seed_rmses,
                          "n_train": len(TRAIN_ALL), "max_runs": MAX_RUNS}
    pred_mean["B_trunc"] = np.mean(np.stack(seed_preds, axis=0), axis=0)

    delta = results["B_trunc"]["mean"] - results["A_full"]["mean"]
    pct   = 100.0 * delta / results["A_full"]["mean"]
    if delta < -0.005:
        finding = f"CONFIRMED (원인 4 확인: Max-{MAX_RUNS} 학습 시 개선)"
    elif delta > 0.005:
        finding = f"REJECTED (데이터 손실 악영향이 큼)"
    else:
        finding = "NEUTRAL (시퀀스 길이 효과 미미)"

    log("\n=== RESULT ===")
    log(f"  A (Full):         RMSE={results['A_full']['mean']:.6f}")
    log(f"  B (Max-{MAX_RUNS} runs): RMSE={results['B_trunc']['mean']:.6f}")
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
    colors = {"A_full": "steelblue", "B_trunc": "tomato"}
    labels_map = {
        "A_full":  f"A: Full-length        RMSE={results['A_full']['mean']:.4f}",
        "B_trunc": f"B: Max-{MAX_RUNS} runs (trunc) RMSE={results['B_trunc']['mean']:.4f}",
    }
    for key, pred in pred_mean.items():
        ax.plot(runs, pred, "--", color=colors[key], label=labels_map[key], lw=1.8)
    ax.set_title(f"E2_S4: Case 8 — Sequence Truncation\n{finding}")
    ax.set_xlabel("Run")
    ax.set_ylabel("VB [mm]")
    ax.legend(fontsize=9)
    ax.set_xticks(runs)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"case8_trajectory.{ext}", dpi=150)
    plt.close(fig)

    summary = {
        "experiment": "E2_S4_seq_truncation",
        "max_runs": MAX_RUNS,
        "hypothesis": f"Max-{MAX_RUNS} 학습 시 RMSE 개선 → 긴 시퀀스가 방해",
        "finding": finding,
        "delta_rmse": delta,
        "delta_pct": pct,
        "truncated_cases": changed,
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
