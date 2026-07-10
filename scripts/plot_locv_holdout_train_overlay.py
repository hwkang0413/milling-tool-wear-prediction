"""LOCV fold별 "학습에 쓰이는 case들의 VB trajectory" 시각화.

기존 case-trajectory grid(scripts/_artifacts.py:plot_case_trajectories)와 뼈대는
동일(case별 axes 그리드, 5-col) — 다만 각 axes는 "그 case 자신의 실측/예측"이 아니라
**그 case를 held-out으로 뒀을 때 학습에 쓰이는 나머지 case들의 VB trajectory 전체를
overlay**한 것이다. 즉 매 LOCV fold에서 gate/모델이 실제로 보는 학습 데이터의
구성(어떤 case들이, 어떤 VB 궤적 모양으로 섞여 있는지)을 한눈에 보기 위한 진단용 그림.

산출물 2개:
  1) holdout_train_overlay_15case.png/svg — 전체 15-case(CASE_SCOPE) LOCV-15 기준.
  2) holdout_train_overlay_14case_paired.png/svg — Case15(sibling=Case6이 CASE_SCOPE
     밖이라 pair 없음) 제외한 14-case(CASE_SCOPE_PAIRED) LOCV-14 기준 — held-out
     후보와 overlay 대상 양쪽에서 Case15 완전 제외(scripts/_i16_sibling_conditioned.py
     참조, 2026-07-09 사용자 지시로 확정된 scope).

case별 색상은 두 그림에서 동일하게 고정(비교 가능성 유지). 관측/보간 run은 기존 정책
(feedback_prediction_trajectory_plot)대로 채워진/빈 마커로 구분.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_B1_S12_all16_3stat_official_baseline import CASE_SCOPE, NON_OBSERVED_RUNS, preprocess  # noqa: E402
from _i16_sibling_conditioned import CASE_SCOPE_PAIRED, SIBLING_MAP  # noqa: E402

ALL_CASES = sorted(set(CASE_SCOPE) | set(CASE_SCOPE_PAIRED))

# sibling pair(같은 DOC/feed/material)끼리 같은 색조(hue), 짙기만 다르게 배정.
# Case15는 sibling(Case6)이 CASE_SCOPE 밖이라 짝이 없어 단독 색조를 받는다.
_GROUP_BASE_HUES = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                    "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def _lighten(hex_color: str, amount: float) -> tuple:
    r, g, b = matplotlib.colors.to_rgb(hex_color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def _build_case_colors() -> dict:
    seen: set[int] = set()
    groups: list[list[int]] = []
    for c in ALL_CASES:
        if c in seen:
            continue
        sib = SIBLING_MAP.get(c)
        if sib is not None and sib in ALL_CASES:
            groups.append(sorted([c, sib])); seen.update([c, sib])
        else:
            groups.append([c]); seen.add(c)
    colors: dict[int, tuple] = {}
    for gi, group in enumerate(groups):
        base = _GROUP_BASE_HUES[gi % len(_GROUP_BASE_HUES)]
        for mi, c in enumerate(group):
            colors[c] = _lighten(base, 0.0 if mi == 0 else 0.45)
    return colors


CASE_COLOR = _build_case_colors()


def load_vb_frame(case_scope: list[int]) -> pd.DataFrame:
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    proc_clean = preprocess(process_df)
    df = proc_clean[["case", "run", "VB"]].copy()
    df["observed"] = ~df.apply(lambda r: (int(r["case"]), int(r["run"])) in NON_OBSERVED_RUNS, axis=1)
    return df


def plot_holdout_overlay(case_scope: list[int], out_dir: Path, filename: str, title: str) -> None:
    vb_df = load_vb_frame(case_scope)
    cases = sorted(case_scope)
    ncol = 5
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)

    for i, tc in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        train_cases = [c for c in cases if c != tc]
        for c in train_cases:
            ct = vb_df[vb_df["case"] == c].sort_values("run")
            runs = ct["run"].to_numpy()
            vb = ct["VB"].to_numpy()
            obs = ct["observed"].to_numpy(bool)
            color = CASE_COLOR[c]
            ax.plot(runs, vb, "-", lw=1.1, alpha=0.8, color=color, zorder=2)
            ax.scatter(runs[obs], vb[obs], color=color, s=14, zorder=3)
            ax.scatter(runs[~obs], vb[~obs], facecolors="none", edgecolors=color, s=20, zorder=3)
        ax.set_title(f"Held-out: Case {tc}\n(train = {len(train_cases)} cases)", fontsize=8.5)
        ax.set_xlabel("run", fontsize=8); ax.set_ylabel("VB", fontsize=8)
        ax.tick_params(labelsize=7)

    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    case_handles = [Line2D([0], [0], color=CASE_COLOR[c], lw=2, label=f"Case {c}") for c in cases]
    marker_handles = [
        Line2D([0], [0], marker="o", color="gray", lw=0, markersize=5, label="Observed VB"),
        Line2D([0], [0], marker="o", color="gray", lw=0, markerfacecolor="none", markersize=6, label="Interpolated VB"),
    ]
    fig.legend(handles=case_handles + marker_handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=min(len(case_handles) + 2, 9), fontsize=7.5, frameon=False)
    fig.suptitle(title, y=0.995, fontsize=12)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(out_dir / f"{filename}.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / f"{filename}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_dir / filename}.png (+.svg)")


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_locv_holdout_train_overlay"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_holdout_overlay(
        CASE_SCOPE, out_dir, "holdout_train_overlay_15case",
        "LOCV-15: Held-out Case vs Overlaid Training-Case VB Trajectories (15 cases)")
    plot_holdout_overlay(
        CASE_SCOPE_PAIRED, out_dir, "holdout_train_overlay_14case_paired",
        "LOCV-14 (sibling-paired, Case15 excluded): Held-out vs Training-Case VB Trajectories")

    print(f"\nEXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
