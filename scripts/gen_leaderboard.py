#!/usr/bin/env python3
"""B/I/E policy-compliant leaderboard generator.

권위 = experiments/ledger.yaml. 디렉토리를 스캔하지 않고, ledger의 **active** B/I/E
항목 중 `leaderboard:` 블록을 가진 것만 등재한다. 각 항목의 정책준수 predictions.csv를
렌더 시점에 읽어 RMSE/R²/MAE를 *계산*(전사 없음, LOCV-15 observed-VB, per-case→case평균,
seed mean±std)한다. superseded/discarded(=구 정책·비통제)는 Excluded 섹션에 사유와 함께
분리해 silent drop을 막는다.

leaderboard 블록 스키마(항목별):
  leaderboard:
    predictions: experiments/executions/<...>/metrics/predictions.csv
    schema: long            # long(기본, _artifacts 표준) | b5wide(와이드 *_pred)
    model: <best|모델명>     # best(기본)=RMSE 최소 모델 자동 선택

출력: leaderboards/bie/leaderboard.csv, leaderboards/bie/leaderboard.md
실행: python scripts/gen_leaderboard.py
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
from scripts._model_taxonomy import split_model  # noqa: E402

LEDGER = ROOT / "experiments" / "ledger.yaml"
OUT_DIR = ROOT / "leaderboards" / "bie"
METRIC = "LOCV-15 observed-VB · per-case→mean · 5-seed (RMSE/R²/MAE)"


def _load_long(path: Path, schema: str) -> pd.DataFrame:
    """Normalize a predictions.csv to the long schema expected by locv_metrics."""
    df = pd.read_csv(path)
    if schema == "long":
        return df
    if schema == "b5wide":
        # wide: case, run, observed, y_true, <Model>_pred, ...  ->  long
        pred_cols = [c for c in df.columns if c.endswith("_pred")]
        keep = ["case", "run", "observed", "y_true"]
        out = df[keep + pred_cols].melt(
            id_vars=keep, value_vars=pred_cols, var_name="model", value_name="vb_pred")
        out["model"] = out["model"].str[:-5]
        out = out.rename(columns={"y_true": "vb_true"})
        out["seed"] = 0   # ensemble predictions are seed-aggregated point estimates
        return out
    raise ValueError(f"unknown schema '{schema}'")


def _entry_rows(e: dict) -> list[dict]:
    lb = e.get("leaderboard")
    if not lb:
        return []
    path = ROOT / lb["predictions"]
    if not path.exists():
        print(f"  WARN: missing predictions for {e['notion_id']}: {path}", file=sys.stderr)
        return []
    mdf = locv_metrics_from_predictions(_load_long(path, lb.get("schema", "long")))
    want = lb.get("model", "best")
    if want == "best":
        row = mdf.loc[mdf["rmse_mean"].idxmin()]
    else:
        sel = mdf[mdf["model"] == want]
        if sel.empty:
            print(f"  WARN: model '{want}' not in {e['notion_id']} predictions", file=sys.stderr)
            return []
        row = sel.iloc[0]
    fam, variant = split_model(row["model"], is_ensemble=e.get("kind") == "ensemble",
                               family_override=e.get("family_override"))
    return [{
        "class": e.get("notion_id", "")[0], "notion_id": e["notion_id"], "title": e["title"],
        "model": row["model"], "model_family": fam, "model_variant": variant,
        "is_ensemble": e.get("kind") == "ensemble",
        "rmse": row["rmse_mean"], "rmse_std": row["rmse_std"],
        "r2": row["r2_mean"], "mae": row["mae_mean"], "n_seed": int(row["n_seed"]),
        "exec": lb["predictions"],
    }]


def main() -> int:
    data = yaml.safe_load(LEDGER.read_text(encoding="utf-8"))
    exps = data["experiments"]

    rows: list[dict] = []
    for e in exps:
        if e.get("status") == "active":
            rows.extend(_entry_rows(e))
    rows.sort(key=lambda r: r["rmse"])

    excluded = [
        {"notion_id": e.get("notion_id") or e.get("aliases", ["?"])[0], "title": e["title"],
         "status": e["status"],
         "reason": (e.get("reason") or (e.get("legacy_results", [{}])[0].get("reason", "")))[:160]}
        for e in exps if e.get("status") in ("superseded", "discarded")
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lb_df = pd.DataFrame(rows)
    lb_df.to_csv(OUT_DIR / "leaderboard.csv", index=False)

    lines = ["# B/I/E Leaderboard (policy-compliant)", "",
             f"- Metric: {METRIC}", f"- Source: `experiments/ledger.yaml` (status=active only)",
             "- `model_family`/`model_variant`/`is_ensemble`은 `scripts/_model_taxonomy.py`로 분해"
             "(계열별로 묶어 보려면 `leaderboard_by_family.md` 참고).",
             "- 비통제/구정책 결과는 아래 *Excluded*로 분리. 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard.py`).",
             "", "| # | Class | Exp | Family | Variant | RMSE | R² | MAE | seeds |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        best = " 🏆" if i == 1 else ""
        fam = f"**{r['model_family']}**" if r["is_ensemble"] else r["model_family"]
        lines.append(f"| {i}{best} | {r['class']} | {r['notion_id']}: {r['title']} | {fam} | `{r['model_variant']}` "
                     f"| {r['rmse']:.6f} ± {r['rmse_std']:.4f} | {r['r2']:+.3f} | {r['mae']:.6f} | {r['n_seed']} |")
    lines += ["", "## Excluded (non-policy / 구 정책 — 비교 제외)", "",
              "| Exp | Status | Reason |", "|---|---|---|"]
    for x in excluded:
        lines.append(f"| {x['notion_id']}: {x['title']} | {x['status']} | {x['reason']} |")
    lines.append("")
    (OUT_DIR / "leaderboard.md").write_text("\n".join(lines), encoding="utf-8")

    # ── family로 그룹핑한 뷰(요청: "각 모델별로 한 눈에" 보기) ──────────────────────
    fam_lines = ["# B/I/E Leaderboard — grouped by model family", "",
                 f"- Metric: {METRIC}",
                 "- 같은 `model_family` 내에서 RMSE 오름차순. Ensemble 항목은 family=`Ensemble`로 별도 묶음.",
                 "- 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard.py`).", ""]
    by_fam: dict[str, list[dict]] = {}
    for r in rows:
        by_fam.setdefault(r["model_family"], []).append(r)
    fam_order = sorted(by_fam, key=lambda f: min(x["rmse"] for x in by_fam[f]))
    for fam in fam_order:
        group = sorted(by_fam[fam], key=lambda x: x["rmse"])
        fam_lines += [f"## {fam}  (best={group[0]['rmse']:.6f})", "",
                     "| Exp | Variant | RMSE | R² | MAE | seeds |", "|---|---|---|---|---|---|"]
        for r in group:
            fam_lines.append(f"| {r['notion_id']}: {r['title']} | `{r['model_variant']}` "
                             f"| {r['rmse']:.6f} ± {r['rmse_std']:.4f} | {r['r2']:+.3f} "
                             f"| {r['mae']:.6f} | {r['n_seed']} |")
        fam_lines.append("")
    (OUT_DIR / "leaderboard_by_family.md").write_text("\n".join(fam_lines), encoding="utf-8")

    print(f"Wrote {len(rows)} ranked rows + {len(excluded)} excluded → {OUT_DIR}/leaderboard.{{csv,md}}")
    print(f"Wrote {len(fam_order)} families → {OUT_DIR}/leaderboard_by_family.md")
    for i, r in enumerate(rows, 1):
        print(f"  {i:2d}. [{r['class']}] {r['notion_id']:<3} {r['model_family']:<12} {r['model_variant']:<18} "
              f"RMSE={r['rmse']:.6f} R2={r['r2']:+.3f} MAE={r['mae']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
