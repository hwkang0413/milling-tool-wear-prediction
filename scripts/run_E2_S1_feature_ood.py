#!/usr/bin/env python3
"""E2_S1: Feature-Space OOD Analysis — 원인 1 검증.

각 run 위치에서 Case 8의 Delta+Meta 피처 벡터가 학습 분포와 얼마나 떨어져 있는지,
그리고 실제 VB가 학습 평균 VB 대비 얼마나 높은지를 비교한다.

핵심 가설: 피처 공간 거리는 작지만 VB 차이는 크다 → 신호-마모 decoupling이 원인.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, SENSORS, build_raw_cases, preprocess, raw_to_delta_meta,
)

TEST_CASE   = 8
TRAIN_CASES = [c for c in CASE_SCOPE if c != TEST_CASE]


def main() -> None:
    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "E2" / "S1" / f"{ts}_feature_ood"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E2_S1: Feature-Space OOD Analysis ===")
    log(f"Test case: {TEST_CASE}  |  Train cases (n={len(TRAIN_CASES)}): {TRAIN_CASES}")
    log("Hypothesis: run 2에서 피처 L2_norm은 낮지만 VB_gap은 크다 (signal-wear decoupling)")

    # ── 데이터 로드 ────────────────────────────────────────────────────────────
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases  = build_raw_cases(signal_df, proc_clean)

    # ── Delta+Meta 피처 추출 ───────────────────────────────────────────────────
    c8       = all_cases[TEST_CASE]
    c8_feat  = raw_to_delta_meta(c8["raw"], c8["meta"])  # (n_runs, 19)
    c8_vb    = c8["vb"]
    c8_runs  = c8["runs"]

    train_feats: dict[int, np.ndarray] = {}
    train_vbs:   dict[int, np.ndarray] = {}
    for cid in TRAIN_CASES:
        c = all_cases[cid]
        train_feats[cid] = raw_to_delta_meta(c["raw"], c["meta"])
        train_vbs[cid]   = c["vb"]

    # ── run 위치별 OOD 분석 ────────────────────────────────────────────────────
    log("\n[run 위치별 분석]")
    records = []
    for pos, run_no in enumerate(c8_runs):
        feats_at = np.array([
            train_feats[cid][pos]
            for cid in TRAIN_CASES if train_feats[cid].shape[0] > pos
        ])
        vbs_at = np.array([
            train_vbs[cid][pos]
            for cid in TRAIN_CASES if train_feats[cid].shape[0] > pos
        ])
        n_train = len(feats_at)
        if n_train < 2:
            continue

        mu       = feats_at.mean(axis=0)
        sigma_f  = feats_at.std(axis=0) + 1e-8
        z_scores = (c8_feat[pos] - mu) / sigma_f
        l2_norm  = float(np.linalg.norm(z_scores))          # normalized L2
        l2_raw   = float(np.linalg.norm(c8_feat[pos] - mu)) # raw L2
        max_abs_z = float(np.abs(z_scores).max())
        top_idx   = int(np.abs(z_scores).argmax())

        vb_c8      = float(c8_vb[pos])
        mean_vb    = float(vbs_at.mean())
        std_vb     = float(vbs_at.std())
        vb_gap     = vb_c8 - mean_vb
        vb_z       = vb_gap / (std_vb + 1e-8)               # VB outlier score

        log(f"  pos={pos} run={run_no}: n={n_train}, L2_norm={l2_norm:.3f}, "
            f"MaxAbsZ={max_abs_z:.2f}(feat#{top_idx}), "
            f"VB_c8={vb_c8:.3f}, VB_mean={mean_vb:.3f}, VB_gap={vb_gap:+.3f}(z={vb_z:+.2f})")

        records.append({
            "pos": pos, "run": int(run_no), "n_train": n_train,
            "l2_raw": l2_raw, "l2_norm": l2_norm,
            "max_abs_z": max_abs_z, "top_feat_idx": top_idx,
            "vb_c8": vb_c8, "mean_vb_train": mean_vb, "std_vb_train": std_vb,
            "vb_gap": vb_gap, "vb_z": vb_z,
        })

    df = pd.DataFrame(records)
    df["decoupling"] = df["vb_gap"] / (df["l2_norm"] + 1e-8)

    log("\n[signal-wear decoupling 지표]")
    log(f"  {'run':>4} {'L2_norm':>8} {'VB_gap':>8} {'VB_z':>6} {'decoupling':>12}")
    for _, r in df.iterrows():
        log(f"  {int(r['run']):>4} {r['l2_norm']:>8.3f} {r['vb_gap']:>+8.3f} "
            f"{r['vb_z']:>+6.2f} {r['decoupling']:>+12.3f}")

    # ── 원인 1 검증 판정 ───────────────────────────────────────────────────────
    r2 = df[df["run"] == 2].iloc[0]
    mean_l2 = df["l2_norm"].mean()
    # run 2에서 VB gap이 크고, 피처 거리는 평균 이하 → signal-wear decoupling
    cause1_confirmed = (r2["vb_gap"] > 0.05) and (r2["l2_norm"] < mean_l2)
    finding = "CONFIRMED (원인 1 확인)" if cause1_confirmed else "NOT_CONFIRMED"
    log(f"\n[원인 1 판정] {finding}")
    log(f"  run2 VB_gap={r2['vb_gap']:.3f} (>0.05?), "
        f"L2_norm={r2['l2_norm']:.3f} vs mean={mean_l2:.3f} (<mean?)")

    df.to_csv(out_dir / "ood_table.csv", index=False)

    # ── 시각화 ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 패널 1: L2_norm vs VB_gap by run
    ax1 = axes[0]
    ax1.set_title("피처 L2_norm vs VB gap — Case 8 vs Train mean")
    runs_arr = df["run"].values
    bars = ax1.bar(runs_arr - 0.2, df["l2_norm"], width=0.4,
                   label="L2_norm (feat dist)", alpha=0.75, color="steelblue")
    ax1.set_xlabel("Run")
    ax1.set_ylabel("Normalized L2 distance", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")
    ax2 = ax1.twinx()
    ax2.plot(runs_arr, df["vb_gap"], "r-o", label="VB gap (C8 − train mean)", lw=2, markersize=7)
    ax2.axhline(0, color="r", lw=0.8, ls="--", alpha=0.4)
    ax2.set_ylabel("VB gap [mm]", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
    ax1.set_xticks(runs_arr)

    # 패널 2: VB trajectory — Case 8 vs train scatter + mean
    ax3 = axes[1]
    ax3.set_title("VB Trajectory — Case 8 vs Train distribution")
    for pos in df["pos"].values:
        run_no = int(df.loc[df["pos"] == pos, "run"].iloc[0])
        vbs_at = np.array([
            train_vbs[cid][pos]
            for cid in TRAIN_CASES if train_feats[cid].shape[0] > pos
        ])
        ax3.scatter([run_no] * len(vbs_at), vbs_at,
                    color="lightblue", s=25, alpha=0.5, zorder=2)
    ax3.plot(df["run"], df["mean_vb_train"], "b--o",
             label="Train mean VB", lw=1.5, alpha=0.8)
    ax3.plot(df["run"], df["vb_c8"], "r-^",
             label="Case 8 VB (actual)", lw=2, markersize=9, zorder=5)
    ax3.set_xlabel("Run")
    ax3.set_ylabel("VB [mm]")
    ax3.legend()
    ax3.set_xticks(df["run"].values)

    fig.suptitle(f"E2_S1: Feature OOD Analysis — {finding}", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"ood_analysis.{ext}", dpi=150)
    plt.close(fig)

    # ── 요약 ──────────────────────────────────────────────────────────────────
    summary = {
        "experiment": "E2_S1_feature_ood",
        "test_case": TEST_CASE,
        "hypothesis": "run 2 피처 L2_norm 낮고 VB_gap 큼 → signal-wear decoupling",
        "finding": finding,
        "cause1_confirmed": cause1_confirmed,
        "run2_l2_norm": float(r2["l2_norm"]),
        "run2_vb_gap": float(r2["vb_gap"]),
        "mean_l2_norm_all_runs": float(mean_l2),
        "ood_table": df.to_dict(orient="records"),
        "execution_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)
    print(f"FINDING={finding}", flush=True)


if __name__ == "__main__":
    main()
