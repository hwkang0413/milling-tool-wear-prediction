#!/usr/bin/env python3
"""FeatLSTM / ReprGRU / WDCNN 세 모델 계열의 all-time best 예측 궤적 overlay.

plot_all_models_best_overlay.py의 find_best_per_family()/overlay() 로직을 재사용,
FOCUS_FAMILIES 3개만 필터링해서 별도 overlay를 만든다.

Output: experiments/analysis/{ts}_featlstm_reprgru_wdcnn_overlay/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from plot_all_models_best_overlay import find_best_per_family, overlay  # noqa: E402

FOCUS_FAMILIES = ["FeatLSTM", "ReprGRU", "WDCNN"]


def main() -> None:
    best = find_best_per_family()
    focus = best[best["family"].isin(FOCUS_FAMILIES)].copy()
    focus["family"] = focus["family"].astype("category").cat.set_categories(FOCUS_FAMILIES, ordered=True)
    focus = focus.sort_values("family").reset_index(drop=True)
    print(focus[["family", "model", "rmse", "file"]].to_string(index=False))

    out = ROOT / "experiments" / "analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_featlstm_reprgru_wdcnn_overlay"
    out.mkdir(parents=True, exist_ok=True)
    focus.to_csv(out / "best_per_family.csv", index=False)

    overlay(focus, "FeatLSTM vs ReprGRU vs WDCNN — all-time best prediction trajectories",
           out / "featlstm_reprgru_wdcnn_overlay")
    print("->", out)


if __name__ == "__main__":
    main()
