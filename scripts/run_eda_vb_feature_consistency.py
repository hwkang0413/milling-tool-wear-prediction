#!/usr/bin/env python3
"""EDA: VB ↔ feature-vector consistency across cases (run-independence 진단).

두 질문을 cross-case 쌍으로 정량화:
  (1) VB가 비슷하면 feature vector도 유사한가?  → |ΔVB| 작을 때 feature 거리 작은가
  (2) feature가 비슷하면 VB도 유사한가?          → feature 거리 작을 때 |ΔVB| 작은가
둘은 (feature_dist, |ΔVB|) 결합분포의 두 조건부 뷰. cross-case(=다른 case) 쌍에서만 봄
(within-case는 run 단조성 때문에 자명히 상관). 표현 3종(raw-16/Delta-16/Delta+Meta-19)으로
비교 — Delta(케이스 베이스라인 차감)가 cross-case 일관성을 얼마나 올리는지 확인.

지표:
  - Spearman ρ(feature_dist, |ΔVB|)  [+면 양방향 일관성]
  - feature-kNN |ΔVB|: cross-case 최근접 이웃의 VB 차이 vs random/within-case 베이스라인
  - per-case cross-case kNN |ΔVB| (Case1/12 등 일관성 깨는 case 식별)
관측 VB(observed)만 사용. Output: experiments/analysis/{ts}_vb_feature_consistency/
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
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_B1_S1_comparison_feature_based import (  # noqa: E402
    CASE_SCOPE, MASK, META_FEATURES, NON_OBSERVED_RUNS, SENSORS,
    build_delta_meta, build_raw_cache, preprocess,
)

N_DELTA = bin(MASK).count("1") * 4   # 16
K = 5                                # kNN neighbors


def build_table():
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc = preprocess(process_df)
    raw_cache, first_run = build_raw_cache(signal_df, proc)
    cases = build_delta_meta(raw_cache, first_run, proc)

    rows = []
    for cid, info in cases.items():
        for i in range(info["n_runs"]):
            run = int(info["runs"][i])
            if (cid, run) in NON_OBSERVED_RUNS:      # observed VB만
                continue
            raw16 = raw_cache.get((cid, run))
            if raw16 is None:
                continue
            feat19 = info["seq"][i]                  # delta(16)+meta(3)
            rows.append({"case": cid, "run": run, "vb": float(info["vb"][i]),
                         "raw16": np.asarray(raw16, float),
                         "delta16": feat19[:N_DELTA].astype(float),
                         "deltameta19": feat19.astype(float)})
    return rows


def zscore(M):
    mu = M.mean(0, keepdims=True); sd = M.std(0, keepdims=True); sd[sd < 1e-9] = 1.0
    return (M - mu) / sd


def analyze(rows, key):
    F = zscore(np.stack([r[key] for r in rows]))     # [N, d]
    vb = np.array([r["vb"] for r in rows])
    case = np.array([r["case"] for r in rows])
    N = len(rows)
    Dfeat = cdist(F, F)                               # feature distance
    Dvb = np.abs(vb[:, None] - vb[None, :])           # |ΔVB|
    cross = case[:, None] != case[None, :]
    iu = np.triu_indices(N, k=1)
    cmask = cross[iu]
    fd, vd = Dfeat[iu][cmask], Dvb[iu][cmask]         # cross-case pair vectors
    rho = float(spearmanr(fd, vd).statistic)

    # kNN |ΔVB|: cross-case nearest neighbors in feature space
    knn_cross, knn_within = [], []
    percase = {}
    for i in range(N):
        oc = np.where(cross[i])[0]
        sc = np.where((~cross[i]) & (np.arange(N) != i))[0]
        nn = oc[np.argsort(Dfeat[i, oc])[:K]]
        d_cross = float(Dvb[i, nn].mean())
        knn_cross.append(d_cross)
        percase.setdefault(int(case[i]), []).append(d_cross)
        if len(sc):
            nnw = sc[np.argsort(Dfeat[i, sc])[:K]]
            knn_within.append(float(Dvb[i, nnw].mean()))
    rand_baseline = float(vd.mean())                  # random cross-case pair |ΔVB|
    return {
        "key": key, "n": N, "spearman_fd_vd": rho,
        "knn_cross_dvb": float(np.mean(knn_cross)),
        "knn_within_dvb": float(np.mean(knn_within)),
        "random_dvb": rand_baseline,
        "knn_cross_vs_random": float(np.mean(knn_cross) / rand_baseline),
        "percase_knn_cross": {c: float(np.mean(v)) for c, v in sorted(percase.items())},
        "_pairs": (fd, vd),
    }


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "analysis" / f"{ts}_vb_feature_consistency"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    rows = build_table()
    keys = ["raw16", "delta16", "deltameta19"]
    res = {k: analyze(rows, k) for k in keys}

    print(f"N(observed runs)={len(rows)}  cases={len(set(r['case'] for r in rows))}  K={K}")
    print(f"{'repr':<12} {'Spearman ρ':>11} {'kNN_cross':>10} {'kNN_within':>11} {'random':>8} {'cross/rand':>10}")
    for k in keys:
        r = res[k]
        print(f"{k:<12} {r['spearman_fd_vd']:>+11.3f} {r['knn_cross_dvb']:>10.4f} "
              f"{r['knn_within_dvb']:>11.4f} {r['random_dvb']:>8.4f} {r['knn_cross_vs_random']:>10.3f}")

    # Fig 1: feature_dist vs |ΔVB| (cross-case) hexbin per repr + Spearman
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, k in zip(axes, keys):
        fd, vd = res[k]["_pairs"]
        ax.hexbin(fd, vd, gridsize=40, cmap="viridis", bins="log")
        ax.set_title(f"{k}  (Spearman ρ={res[k]['spearman_fd_vd']:+.3f})", fontsize=10)
        ax.set_xlabel("feature distance (z, Euclid)"); ax.set_ylabel("|ΔVB|")
    fig.suptitle("Cross-case pairs: feature distance vs |ΔVB|", y=1.02)
    fig.tight_layout(); fig.savefig(out / "figures" / "01_featdist_vs_dvb.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: conditional curves — (a) bin |ΔVB|→mean featdist  (b) bin featdist→mean |ΔVB|
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k in keys:
        fd, vd = res[k]["_pairs"]
        vb_bins = np.quantile(vd, np.linspace(0, 1, 11)); vb_bins[-1] += 1e-9
        bi = np.clip(np.digitize(vd, vb_bins) - 1, 0, 9)
        xc = [vd[bi == b].mean() for b in range(10)]; yc = [fd[bi == b].mean() for b in range(10)]
        axes[0].plot(xc, yc, marker="o", label=k)
        fd_bins = np.quantile(fd, np.linspace(0, 1, 11)); fd_bins[-1] += 1e-9
        fbi = np.clip(np.digitize(fd, fd_bins) - 1, 0, 9)
        xf = [fd[fbi == b].mean() for b in range(10)]; yf = [vd[fbi == b].mean() for b in range(10)]
        axes[1].plot(xf, yf, marker="s", label=k)
    axes[0].set_title("(1) VB→feature: |ΔVB| bin → mean feature dist"); axes[0].set_xlabel("|ΔVB|"); axes[0].set_ylabel("mean feature dist"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].set_title("(2) feature→VB: feature dist bin → mean |ΔVB|"); axes[1].set_xlabel("feature dist"); axes[1].set_ylabel("mean |ΔVB|"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "02_conditional_curves.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: per-case cross-case kNN |ΔVB| (delta16) — 일관성 깨는 case 식별
    pc = res["delta16"]["percase_knn_cross"]
    fig, ax = plt.subplots(figsize=(9, 4))
    cs = list(pc.keys()); vals = [pc[c] for c in cs]
    ax.bar([str(c) for c in cs], vals, color=["#d62728" if v > res["delta16"]["random_dvb"] else "#1f77b4" for v in vals])
    ax.axhline(res["delta16"]["random_dvb"], ls="--", color="gray", label="random baseline")
    ax.axhline(res["delta16"]["knn_cross_dvb"], ls=":", color="green", label="overall cross kNN")
    ax.set_title("Per-case cross-case feature-kNN |dVB| (delta16) — higher = weaker feature->VB consistency")
    ax.set_xlabel("case"); ax.set_ylabel("kNN |ΔVB|"); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "03_percase_knn_dvb.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    for k in keys:
        res[k].pop("_pairs")
    (out / "summary.json").write_text(json.dumps({"n": len(rows), "K": K, "results": res}, indent=2), encoding="utf-8")
    pd.DataFrame([{"repr": k, **{m: res[k][m] for m in
                  ("spearman_fd_vd", "knn_cross_dvb", "knn_within_dvb", "random_dvb", "knn_cross_vs_random")}}
                  for k in keys]).to_csv(out / "consistency_metrics.csv", index=False)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
