#!/usr/bin/env python3
"""B/I/E **full** leaderboard generator — notion_id별 best 포함 전 모델 등재.

gen_leaderboard.py(개념별 best 1줄)의 짝. 동일 권위(experiments/ledger.yaml의 active
+ leaderboard 블록)·동일 지표(LOCV-15 observed-VB, per-case→case평균, seed mean±std)로
계산하되, 각 항목 predictions.csv의 **모든 모델**을 RMSE 오름차순으로 모두 기록한다.
실험 그룹 순서는 그 그룹의 best RMSE로 정렬, 그룹 내부도 RMSE 오름차순. best는 표시.

출력: leaderboards/bie/leaderboard_full.csv, leaderboards/bie/leaderboard_full.md
실행: python scripts/gen_leaderboard_full.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._artifacts import locv_metrics_from_predictions  # noqa: E402
from scripts.gen_leaderboard import _load_long  # noqa: E402  (동일 schema 정규화 재사용)
from scripts._model_taxonomy import split_model  # noqa: E402

LEDGER = ROOT / "experiments" / "ledger.yaml"
OUT_DIR = ROOT / "leaderboards" / "bie"
METRIC = "LOCV-15 observed-VB · per-case→mean · 5-seed (RMSE/R²/MAE)"


def _entry_rows(e: dict) -> list[dict]:
    lb = e.get("leaderboard")
    if not lb:
        return []
    path = ROOT / lb["predictions"]
    if not path.exists():
        print(f"  WARN: missing predictions for {e['notion_id']}: {path}", file=sys.stderr)
        return []
    mdf = locv_metrics_from_predictions(_load_long(path, lb.get("schema", "long")))
    mdf = mdf.sort_values("rmse_mean").reset_index(drop=True)
    best_rmse = float(mdf["rmse_mean"].iloc[0])
    is_ensemble = e.get("kind") == "ensemble"
    family_override = e.get("family_override")
    rows = []
    for rank, row in enumerate(mdf.itertuples(index=False), 1):
        fam, variant = split_model(row.model, is_ensemble=is_ensemble, family_override=family_override)
        rows.append({
            "class": e.get("notion_id", "")[0], "notion_id": e["notion_id"], "title": e["title"],
            "rank_in_exp": rank, "is_best": rank == 1,
            "model": row.model, "model_family": fam, "model_variant": variant, "is_ensemble": is_ensemble,
            "rmse": row.rmse_mean, "rmse_std": row.rmse_std,
            "r2": row.r2_mean, "mae": row.mae_mean, "n_seed": int(row.n_seed),
            "exec": lb["predictions"], "_best_rmse": best_rmse,
        })
    return rows


def main() -> int:
    data = yaml.safe_load(LEDGER.read_text(encoding="utf-8"))
    exps = data["experiments"]

    groups: list[list[dict]] = []
    for e in exps:
        if e.get("status") == "active":
            g = _entry_rows(e)
            if g:
                groups.append(g)
    # 그룹은 best RMSE로, 그룹 내부는 이미 RMSE 오름차순
    groups.sort(key=lambda g: g[0]["_best_rmse"])
    rows = [r for g in groups for r in g]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["class", "notion_id", "title", "rank_in_exp", "is_best",
            "model", "model_family", "model_variant", "is_ensemble",
            "rmse", "rmse_std", "r2", "mae", "n_seed", "exec"]
    pd.DataFrame(rows)[cols].to_csv(OUT_DIR / "leaderboard_full.csv", index=False)

    lines = ["# B/I/E Full Leaderboard (notion_id별 전 모델)", "",
             f"- Metric: {METRIC}",
             "- Source: `experiments/ledger.yaml` (status=active only) · best 1줄 요약은 `leaderboard.md`",
             "- `model_family`/`model_variant`는 `scripts/_model_taxonomy.py`로 분해(계열별 뷰는 `leaderboard_by_family.md`).",
             "- 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard_full.py`).", ""]
    for g in groups:
        h = g[0]
        lines += [f"## {h['notion_id']}: {h['title']}  ·  `{h['exec']}`", "",
                  "| # | Family | Variant | RMSE | R² | MAE | seeds |",
                  "|---|---|---|---|---|---|---|"]
        for r in g:
            star = " 🏆" if r["is_best"] else ""
            lines.append(f"| {r['rank_in_exp']}{star} | {r['model_family']} | `{r['model_variant']}` "
                         f"| {r['rmse']:.6f} ± {r['rmse_std']:.4f} | {r['r2']:+.3f} "
                         f"| {r['mae']:.6f} | {r['n_seed']} |")
        lines.append("")
    (OUT_DIR / "leaderboard_full.md").write_text("\n".join(lines), encoding="utf-8")

    n_models = len(rows)
    print(f"Wrote {n_models} model rows across {len(groups)} experiments "
          f"→ {OUT_DIR}/leaderboard_full.{{csv,md}}")
    for g in groups:
        print(f"  [{g[0]['class']}] {g[0]['notion_id']:<3} {len(g)} models  "
              f"(best {g[0]['model']} {g[0]['rmse']:.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
