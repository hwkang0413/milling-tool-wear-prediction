#!/usr/bin/env python3
"""cutting_segment_index.csv 경계 시각 검증.

각 case마다 이미지 1장, 내부에 run들을 1열(세로 스택) axes로 배치.
각 axis = 해당 run의 smcDC 신호(경계 검출에 쓰인 센서) + segment 경계/영역 음영:
  noload [0, idx_noload_end)  | entry [idx_noload_end, idx_start)
  steady [idx_start, idx_exit_start) | exit [idx_exit_start, end)

→ idx_start(steady 시작)가 실제 전이에 맞는지 눈으로 확인 (idx_start 신뢰성 검증).

Output: experiments/analysis/segment_idx_validation/case_{c:02d}.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "analysis" / "segment_idx_validation"
SENSOR = "smcDC"   # 경계 검출에 쓰인 센서


def parse_signal(v):
    arr = np.fromstring(str(v).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seg = pd.read_csv(ROOT / "datasets/nasa/cutting_segment_index.csv")
    sig = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run", SENSOR])

    cases = sorted(seg["case"].unique())
    for c in cases:
        sc = seg[seg["case"] == c].sort_values("run")
        runs = sc["run"].tolist()
        if not runs:
            continue
        n = len(runs)
        fig, axes = plt.subplots(n, 1, figsize=(12, 1.9 * n), squeeze=False)
        for i, (_, row) in enumerate(sc.iterrows()):
            ax = axes[i][0]
            r = int(row["run"])
            srow = sig[(sig["case"] == c) & (sig["run"] == r)]
            if srow.empty:
                ax.text(0.5, 0.5, f"run {r}: no signal", ha="center", va="center")
                ax.set_axis_off(); continue
            x = parse_signal(srow.iloc[0][SENSOR])
            L = len(x)
            ne = int(row["idx_noload_end"]); st = int(row["idx_start"]); ex = int(row["idx_exit_start"])
            ax.plot(np.arange(L), x, color="#333", lw=0.5)
            ax.axvspan(0, ne, color="gray", alpha=0.12)
            ax.axvspan(ne, st, color="#4878d0", alpha=0.12)
            ax.axvspan(st, ex, color="#6acc65", alpha=0.15)
            ax.axvspan(ex, L, color="#d65f5f", alpha=0.12)
            for xx, col, lbl in [(ne, "#4878d0", "noload_end"), (st, "green", "idx_start"),
                                 (ex, "#d65f5f", "exit_start")]:
                ax.axvline(xx, color=col, ls="--", lw=1.1)
            ax.set_ylabel(f"run {r}", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_title(f"run {r}  |  noload_end={ne}  idx_start={st}  exit_start={ex}",
                         fontsize=8, loc="left")
            if i == 0:
                ax.legend(["smcDC"], fontsize=7, loc="upper right")
        fig.suptitle(f"Case {c} — segment boundaries on {SENSOR} "
                     f"(gray=noload, blue=entry, green=steady, red=exit)", fontsize=11, y=1.0)
        fig.tight_layout(rect=[0, 0, 1, 0.99])
        fig.savefig(OUT / f"case_{int(c):02d}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"case {c}: {n} runs -> case_{int(c):02d}.png", flush=True)
    print(f"\nDone. Images in: {OUT}")


if __name__ == "__main__":
    main()
