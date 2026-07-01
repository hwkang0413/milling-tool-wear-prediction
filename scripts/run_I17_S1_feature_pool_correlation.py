#!/usr/bin/env python3
"""I17_S1: FeatLSTM feature pool 확장 + 상관계수 중복(|r|>=0.95) 식별.

센서는 고정 정책(AC+vT+vS+aS 4종) 그대로 유지, 센서당 통계량을 4종(mean/rms/std/absmax)
→ 12종(+skewness/kurtosis/peak-to-peak/crest factor, +spectral centroid/energy/
dominant-freq power/entropy)으로 확장. 4센서 x 12종 = 48-dim raw feature pool.

모델 학습 없음(순수 데이터 분석) — 163 run 전체에 대해 48-dim feature 행렬을 계산하고
Pearson 상관계수 행렬(48x48)에서 |r|>=0.95인 쌍을 전수 나열 + 연결성분(그룹) 클러스터링.

주의: NASA 센서 중 전류(smcAC) 외 신호(진동/음향)는 raw가 아니라 이미 HP/LP/RMS 가공된
상태로 기록됨(docs/ICTC2026_research_context.md) — 주파수 feature는 "원신호의 주파수
내용"이 아니라 "기록된(가공된) 신호의 주파수 내용"으로 해석해야 함.

Output: experiments/executions/class_I/I17/S1/{ts}_feature_pool_correlation/
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import CASE_SCOPE, parse_signal, preprocess  # noqa: E402

FIXED_SENSORS = ["smcAC", "vib_table", "vib_spindle", "AE_spindle"]  # AC+vT+vS+aS (고정 정책)
SENSOR_ABBR = {"smcAC": "AC", "vib_table": "vT", "vib_spindle": "vS", "AE_spindle": "aS"}

STAT_NAMES = [
    "mean", "rms", "std", "absmax",                                    # 기존 4종
    "skew", "kurtosis", "ptp", "crest",                                # 신규 시간영역 4종
    "spec_centroid", "spec_energy", "spec_dom_power", "spec_entropy",  # 신규 주파수영역 4종
]
CORR_THRESHOLD = 0.95


def extract_features_extended(arr: np.ndarray) -> np.ndarray:
    """센서 1개 raw 신호 → 12종 통계 벡터."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size < 2:
        arr = np.zeros(4)
    rms = float(np.sqrt((arr ** 2).mean()))
    absmax = float(np.abs(arr).max())
    time_feats = [
        float(arr.mean()), rms, float(arr.std()), absmax,
        float(skew(arr)), float(kurtosis(arr)),  # excess kurtosis (fisher=True default)
        float(arr.max() - arr.min()),
        absmax / max(rms, 1e-12),
    ]
    mag = np.abs(np.fft.rfft(arr - arr.mean()))  # DC 성분 제거 후 FFT
    if mag.size <= 1 or mag.sum() < 1e-12:
        freq_feats = [0.0, 0.0, 0.0, 0.0]
    else:
        bins = np.arange(mag.size, dtype=np.float64)
        p = mag / mag.sum()
        centroid = float((bins * p).sum())
        energy = float((mag ** 2).sum())
        dom_power = float(mag.max())
        entropy = float(-(p * np.log(p + 1e-12)).sum())
        freq_feats = [centroid, energy, dom_power, entropy]
    return np.array(time_feats + freq_feats, dtype=np.float64)


def build_feature_matrix(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        rec = {"case": c, "run": r}
        for s in FIXED_SENSORS:
            feats = extract_features_extended(parse_signal(sr[s]))
            for name, val in zip(STAT_NAMES, feats):
                rec[f"{SENSOR_ABBR[s]}_{name}"] = val
        rows.append(rec)
    return pd.DataFrame(rows)


def find_high_corr_pairs(corr: pd.DataFrame, threshold: float) -> list[dict]:
    cols = corr.columns.tolist()
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if abs(r) >= threshold:
                pairs.append({"feature_a": cols[i], "feature_b": cols[j], "corr": float(r)})
    return sorted(pairs, key=lambda x: -abs(x["corr"]))


def cluster_by_correlation(cols: list[str], pairs: list[dict]) -> list[list[str]]:
    """|r|>=threshold 쌍을 엣지로 하는 그래프의 연결성분(그룹) 찾기 (union-find)."""
    parent = {c: c for c in cols}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for p in pairs:
        union(p["feature_a"], p["feature_b"])

    groups: dict[str, list[str]] = {}
    for c in cols:
        groups.setdefault(find(c), []).append(c)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I17" / "S1" / f"{ts}_feature_pool_correlation"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I17_S1: Feature pool 확장(4->12 stat/sensor) + 상관계수 중복 식별 ===")
    log(f"Fixed sensors: {FIXED_SENSORS}")
    log(f"Stats per sensor ({len(STAT_NAMES)}): {STAT_NAMES}")
    log(f"Pool size: {len(FIXED_SENSORS) * len(STAT_NAMES)}-dim, threshold |r|>={CORR_THRESHOLD}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + FIXED_SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)

    fdf = build_feature_matrix(signal_df, proc_clean)
    log(f"Feature matrix: {fdf.shape[0]} runs x {fdf.shape[1]-2} features")

    feat_cols = [c for c in fdf.columns if c not in ("case", "run")]
    corr = fdf[feat_cols].corr(method="pearson")
    corr.to_csv(out / "metrics" / "correlation_matrix.csv")
    fdf.to_csv(out / "metrics" / "feature_matrix.csv", index=False)

    pairs = find_high_corr_pairs(corr, CORR_THRESHOLD)
    pd.DataFrame(pairs).to_csv(out / "metrics" / "high_corr_pairs.csv", index=False)
    log(f"\n|r|>={CORR_THRESHOLD} 쌍: {len(pairs)}개")
    for p in pairs:
        log(f"  {p['feature_a']:20s} <-> {p['feature_b']:20s}  r={p['corr']:+.4f}")

    groups = cluster_by_correlation(feat_cols, pairs)
    log(f"\n중복 그룹(연결성분, 크기>1): {len(groups)}개")
    for i, g in enumerate(groups, 1):
        log(f"  group{i}: {g}")

    # ── 히트맵 ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feat_cols))); ax.set_xticklabels(feat_cols, rotation=90, fontsize=6)
    ax.set_yticks(range(len(feat_cols))); ax.set_yticklabels(feat_cols, fontsize=6)
    ax.set_title(f"I17_S1: Feature pool correlation matrix ({len(feat_cols)}-dim)\n"
                f"|r|>={CORR_THRESHOLD} pairs: {len(pairs)}")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    fig.tight_layout()
    fig.savefig(out / "figures" / "correlation_heatmap.png", dpi=140, bbox_inches="tight")
    fig.savefig(out / "figures" / "correlation_heatmap.svg", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "experiment": "I17_S1_feature_pool_correlation",
        "fixed_sensors": FIXED_SENSORS, "stat_names": STAT_NAMES,
        "pool_size": len(feat_cols), "n_runs": len(fdf),
        "corr_threshold": CORR_THRESHOLD,
        "n_high_corr_pairs": len(pairs), "high_corr_pairs": pairs,
        "n_redundant_groups": len(groups), "redundant_groups": groups,
        "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
