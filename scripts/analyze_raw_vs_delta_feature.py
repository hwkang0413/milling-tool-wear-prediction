#!/usr/bin/env python3
"""Raw feature vs Delta feature 비교 시각화.

B2/B1과 동일한 추출 파이프라인(4센서 AC+vT+vS+aS × 4-stat[mean,rms,std,absmax],
segment=Full)으로 case×run feature를 만들고:
  - raw  : 각 run의 절대 feature 값
  - delta: raw − (case 첫 run의 raw)   ← 모델 입력으로 실제 쓰는 표현
를 case별 trajectory로 나란히 시각화하고, "왜 delta를 쓰는가"를 정량화한다:
  (1) between-case baseline 분산: 첫 run feature가 case마다 흩어짐 → delta는 0으로 정렬
  (2) feature↔VB Spearman |corr|의 case 평균: baseline 제거 후 마모 추세가 더 일관

산출: experiments/analysis/<ts>_raw_vs_delta_feature/{figures,data,summary.json}
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1, 2), (1, 3), (1, 5), (1, 16), (2, 6), (8, 4), (11, 7), (11, 14), (11, 17),
    (12, 4), (12, 10), (13, 1), (13, 2), (14, 1), (14, 5), (15, 1), (16, 1), (16, 2), (16, 4),
}
SENSORS = ["smcAC", "vib_table", "vib_spindle", "AE_spindle"]   # MASK=45 = AC+vT+vS+aS
SENSOR_ABBR = {"smcAC": "AC", "vib_table": "vT", "vib_spindle": "vS", "AE_spindle": "aS"}
STATS = ["mean", "rms", "std", "absmax"]
THRESH = 1e6
FEAT_LABELS = [f"{SENSOR_ABBR[s]}·{st}" for s in SENSORS for st in STATS]  # 16


def parse_signal(value: object) -> np.ndarray:
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([np.mean(arr), np.sqrt(np.mean(arr ** 2)),
                     np.std(arr), np.abs(arr).max()], dtype=np.float64)


def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def build_long() -> pd.DataFrame:
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv")
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc = preprocess(process_df)

    # raw cache (segment=Full)
    raw = {}
    for row in proc.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        raw[(c, r)] = np.concatenate([extract_features(arrays[s]) for s in SENSORS])  # 16

    first_run = {}
    for c in proc["case"].unique():
        runs = sorted(rr for (cc, rr) in raw if cc == c)
        if runs:
            first_run[int(c)] = runs[0]

    rows = []
    for row in proc.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        if (c, r) not in raw:
            continue
        rawv = raw[(c, r)]
        ref = raw.get((c, first_run.get(c, r)), np.zeros(16))
        delta = rawv - ref
        rec = {"case": c, "run": r, "VB": float(row.VB),
               "observed": (c, r) not in NON_OBSERVED_RUNS}
        for k, lab in enumerate(FEAT_LABELS):
            rec[f"raw__{lab}"] = float(rawv[k])
            rec[f"delta__{lab}"] = float(delta[k])
        rows.append(rec)
    df = pd.DataFrame(rows).sort_values(["case", "run"]).reset_index(drop=True)
    df["progress"] = df.groupby("case")["run"].transform(
        lambda s: (s.rank(method="first") - 1) / max(len(s) - 1, 1))
    return df


def plot_grid(df: pd.DataFrame, kind: str, out_dir: Path):
    """4 sensor(row) × 4 stat(col) 그리드, case별 trajectory (x=run progress)."""
    cases = sorted(df["case"].unique())
    cmap = plt.get_cmap("viridis")
    colors = {c: cmap(i / max(len(cases) - 1, 1)) for i, c in enumerate(cases)}
    fig, axes = plt.subplots(4, 4, figsize=(17, 13), sharex=True)
    for si, s in enumerate(SENSORS):
        for ti, st in enumerate(STATS):
            ax = axes[si][ti]
            col = f"{kind}__{SENSOR_ABBR[s]}·{st}"
            for c in cases:
                g = df[df["case"] == c]
                obs = g["observed"].to_numpy(bool)
                ax.plot(g["progress"], g[col], "-", color=colors[c], lw=0.9, alpha=0.7)
                ax.scatter(g["progress"][obs], g[col][obs], s=10,
                           color=colors[c], zorder=3)
            if kind == "delta":
                ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
            if si == 0:
                ax.set_title(st, fontsize=12, fontweight="bold")
            if ti == 0:
                ax.set_ylabel(f"{SENSOR_ABBR[s]}\n({s})", fontsize=11)
            if si == 3:
                ax.set_xlabel("run progress (0→1)", fontsize=9)
            ax.tick_params(labelsize=8)
    title = ("Raw feature  -  per-case baselines scattered (absolute level)"
             if kind == "raw" else
             "Delta feature  -  aligned to each case's first run (starts at 0), wear trend exposed")
    fig.suptitle(f"[{kind.upper()}]  {title}   (4 sensors x 4 stats, segment=Full, color=case)",
                 fontsize=13, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{kind}_features_by_case.{ext}",
                    dpi=150, bbox_inches="tight")
    plt.close(fig)


def quant_summary(df: pd.DataFrame):
    """feature별 raw vs delta 정량 비교.

    - baseline_dispersion : case별 첫 run 값의 분산(feat scale 정규화). raw는 흩어짐, delta=0.
    - pooled_abs_spearman : **전 case를 한데 모은** observed 점에서 feature↔VB |Spearman|.
      (per-case 상관은 delta=raw-상수라 순위 불변→동일하므로 의미 없음. 모델은 case
       identity 없이 학습하므로 'pooled' 관계가 곧 학습 가능 신호.)
    - within_case_abs_spearman : 참고용 case평균(raw=delta, 동일).
    """
    obs_all = df[df["observed"]]
    rows = []
    for lab in FEAT_LABELS:
        for kind in ("raw", "delta"):
            col = f"{kind}__{lab}"
            firsts = [g.sort_values("run")[col].iloc[0] for _, g in df.groupby("case")]
            scale = df[col].std() or 1.0
            # pooled cross-case
            rho_p, _ = spearmanr(obs_all[col], obs_all["VB"])
            # within-case mean (raw==delta by construction)
            wc = []
            for _, g in df.groupby("case"):
                o = g[g["observed"]]
                if o[col].nunique() > 1 and o["VB"].nunique() > 1 and len(o) >= 3:
                    r, _ = spearmanr(o[col], o["VB"])
                    if r == r:
                        wc.append(abs(r))
            rows.append({
                "feature": lab, "kind": kind,
                "baseline_dispersion": float(np.std(firsts) / scale),
                "pooled_abs_spearman_VB": float(abs(rho_p)) if rho_p == rho_p else float("nan"),
                "within_case_abs_spearman_VB": float(np.mean(wc)) if wc else float("nan"),
            })
    return pd.DataFrame(rows)


def plot_quant(qs: pd.DataFrame, out_dir: Path):
    piv_corr = qs.pivot(index="feature", columns="kind", values="pooled_abs_spearman_VB").loc[FEAT_LABELS]
    piv_base = qs.pivot(index="feature", columns="kind", values="baseline_dispersion").loc[FEAT_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    y = np.arange(len(FEAT_LABELS))
    # (1) pooled VB correlation
    ax = axes[0]
    ax.barh(y - 0.2, piv_corr["raw"], 0.4, label="raw", color="#bbbbbb")
    ax.barh(y + 0.2, piv_corr["delta"], 0.4, label="delta", color="#d62728")
    ax.set_yticks(y); ax.set_yticklabels(FEAT_LABELS, fontsize=9)
    ax.invert_yaxis(); ax.set_xlabel("pooled |Spearman(feature, VB)|  (all cases together)")
    ax.set_title("(1) Cross-case VB signal  -  higher is better"); ax.legend()
    ax.grid(axis="x", alpha=0.3)
    # (2) baseline dispersion
    ax = axes[1]
    ax.barh(y - 0.2, piv_base["raw"], 0.4, label="raw", color="#bbbbbb")
    ax.barh(y + 0.2, piv_base["delta"], 0.4, label="delta", color="#1f77b4")
    ax.set_yticks(y); ax.set_yticklabels([]); ax.invert_yaxis()
    ax.set_xlabel("between-case baseline dispersion (std of first-run / feat std)")
    ax.set_title("(2) Between-case baseline spread  -  lower is better (delta=0)"); ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Raw vs Delta  -  cross-case alignment with VB wear & baseline removal",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"raw_vs_delta_quant.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/analysis" / f"{ts}_raw_vs_delta_feature"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)

    df = build_long()
    df.to_csv(out / "data" / "raw_delta_features_long.csv", index=False)
    plot_grid(df, "raw", out / "figures")
    plot_grid(df, "delta", out / "figures")
    qs = quant_summary(df)
    qs.to_csv(out / "data" / "raw_vs_delta_quant.csv", index=False)
    plot_quant(qs, out / "figures")

    agg = qs.groupby("kind").agg(
        pooled_abs_spearman_VB=("pooled_abs_spearman_VB", "mean"),
        within_case_abs_spearman_VB=("within_case_abs_spearman_VB", "mean"),
        baseline_dispersion=("baseline_dispersion", "mean")).reset_index()
    summary = {
        "experiment": "raw_vs_delta_feature",
        "segment": "Full", "sensors": SENSORS, "stats": STATS,
        "n_features": len(FEAT_LABELS), "n_cases": int(df["case"].nunique()),
        "n_runs": int(len(df)),
        "aggregate": agg.set_index("kind").to_dict("index"),
        "execution_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2, ensure_ascii=False))
    print("\nOUT:", out)


if __name__ == "__main__":
    main()
