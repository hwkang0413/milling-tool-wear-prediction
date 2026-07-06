#!/usr/bin/env python3
"""Generate the experiment report from experiments/ledger.yaml.

ledger.yaml(append-only 개념 단위 원장)을 읽어 사람이 보기 좋은 markdown 리포트를
생성한다. 이 리포트는 손으로 고치지 말고 항상 ledger를 고친 뒤 재생성한다 —
ID↔스크립트 매핑이 손과 Notion 사이에서 드리프트하는 문제를 원천 차단하기 위함.

생성물:
  experiments/EXPERIMENTS.md   (active leaderboard + 매핑표 + 충돌/폐기 섹션)

사용:
  python scripts/gen_experiment_report.py            # 생성 후 파일에 쓰기
  python scripts/gen_experiment_report.py --check    # 드리프트만 검사(쓰지 않음)
  python scripts/gen_experiment_report.py --stdout    # stdout으로 출력
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

# 제목 정책: Subject(=ledger title)는 순수 주제만. Class+번호 prefix나 'S#'를
# Subject에 섞으면 안 된다. 정식 제목은 `{id}: {title}`로 합성한다.
_TITLE_CONTAMINATION = re.compile(r"^\s*(\[[BIE]\d|[BIE]\d+\s*[:_]|S\d)", re.IGNORECASE)

REPO = Path(__file__).resolve().parent.parent
LEDGER = REPO / "experiments" / "ledger.yaml"
OUT = REPO / "experiments" / "EXPERIMENTS.md"

STATUS_ORDER = ["active", "to-run", "planned", "superseded", "discarded", "archived"]
STATUS_EMOJI = {
    "active": "🟢",
    "to-run": "🔵",
    "planned": "⚪",
    "superseded": "🟠",
    "discarded": "🔴",
    "archived": "⚫",
    "abandoned": "⚫",  # thread 전용 상태
}


def load_ledger() -> dict:
    with LEDGER.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    _validate(data)
    return data


def _validate(data: dict) -> None:
    """불변 규칙을 깨는 흔한 실수를 빌드 타임에 잡는다."""
    errors: list[str] = []
    seen: set[str] = set()
    ids = {e["id"] for e in data.get("experiments", [])}
    thread_ids = {t["id"] for t in data.get("threads", [])}
    for e in data.get("experiments", []):
        eid = e.get("id")
        if not eid:
            errors.append("id 없는 experiment 항목이 있음")
            continue
        if eid in seen:
            errors.append(f"중복 id: {eid} (id는 영구 고유해야 함)")
        seen.add(eid)
        if e.get("status") not in STATUS_ORDER:
            errors.append(f"{eid}: 알 수 없는 status={e.get('status')!r}")
        if e.get("thread") and e["thread"] not in thread_ids:
            errors.append(f"{eid}: 정의되지 않은 thread={e['thread']!r}")
        for ref_field in ("conflict", "superseded_by"):
            ref = e.get(ref_field)
            if ref and ref not in ids:
                errors.append(f"{eid}: {ref_field} 가 없는 id를 가리킴 → {ref!r}")
        title = e.get("title", "")
        if _TITLE_CONTAMINATION.match(title):
            errors.append(
                f"{eid}: title은 순수 Subject여야 함(Class번호/S# prefix 금지) → {title!r}"
            )
        for rel in (REPO / s for s in e.get("scripts", []) or []):
            if not rel.exists():
                errors.append(f"{eid}: 존재하지 않는 스크립트 → {rel.relative_to(REPO)}")
    if errors:
        raise SystemExit("ledger 검증 실패:\n  - " + "\n  - ".join(errors))


def _row(e: dict) -> str:
    sid = STATUS_EMOJI.get(e["status"], "") + " " + e["status"]
    scripts = "<br>".join(f"`{s.split('/')[-1]}`" for s in e.get("scripts", []) or []) or "—"
    best = e.get("best", "—")
    nid = e.get("notion_id")
    nurl = e.get("notion_url")
    if nid and nurl:
        notion = f"[{nid}]({nurl})"
    elif nid:
        notion = str(nid)
    else:
        notion = "—"  # ledger-only (Notion 미등록)
    aliases = ", ".join(e.get("aliases", []) or []) or "—"
    return (
        f"| `{e['id']}` | {e.get('title','')} | {e.get('dataset','-')} | {sid} "
        f"| {notion} | {aliases} | {best} | {scripts} |"
    )


def render(data: dict) -> str:
    exps = data.get("experiments", [])
    meta = data.get("meta", {})
    L: list[str] = []
    A = L.append

    A("<!-- 자동 생성 파일 — 직접 편집 금지. experiments/ledger.yaml 을 고친 뒤")
    A("     `python scripts/gen_experiment_report.py` 로 재생성하세요. -->")
    A("")
    A("# Experiment Report")
    A("")
    A(f"- 원장: `experiments/ledger.yaml` (schema v{meta.get('schema_version','?')})")
    A(f"- 갱신: {meta.get('updated','?')}  ·  출처: {meta.get('source','?')}")
    for ds, desc in (meta.get("metrics") or {}).items():
        A(f"- **{ds}** 지표: {desc}")
    A("")

    # ── threads ──
    A("## 연구 갈래 (thread)")
    A("")
    A("| thread | status | 요약 |")
    A("|---|---|---|")
    for t in data.get("threads", []):
        st = STATUS_EMOJI.get(t.get("status"), "") + " " + t.get("status", "")
        A(f"| `{t['id']}` | {st} | {t.get('summary','').strip()} |")
    A("")

    # ── 제목 정책 ──
    policy = (meta.get("title_policy") or "").strip()
    if policy:
        A("## 제목 정책")
        A("")
        A("```")
        A(policy)
        A("```")
        A("")
        A("정식 제목 = `notion_id: title` (ledger `id`는 Notion 독립 고정 슬러그). Notion 형식:")
        A("")
        A("| 정식 제목(canonical) | slug(불변) | 현재 notion |")
        A("|---|---|---|")
        for e in sorted(
            (x for x in exps if x.get("notion_id")), key=lambda x: x.get("notion_id")
        ):
            nurl = e.get("notion_url")
            nid = e.get("notion_id")
            cur = f"[{nid}]({nurl})" if nurl else str(nid)
            A(f"| `{nid}: {e['title']}` | `{e['id']}` | {cur} |")
        A("")
        A("> ✅ 라이브 Notion 제목은 정책 형식(`X: Subject`)으로 정렬됨. ledger `id`는 "
          "Notion 번호와 분리된 고정 슬러그라 renumber에 불변. 이후 항목도 이 형식 유지.")
        A("")

    # ── ID 충돌 (가장 먼저 눈에 띄게) ──
    conflicts = [e for e in exps if e.get("conflict")]
    if conflicts:
        A("## ⚠️ ID 충돌 (해소 필요)")
        A("")
        A("같은 Notion 번호가 서로 다른 실험을 가리킴. 원장은 충돌을 숨기지 않고 드러낸다.")
        A("")
        for e in conflicts:
            other = e["conflict"]
            A(f"- `{e['id']}` (notion `{e.get('notion_id','?')}`) ⇄ `{other}` — {e.get('title','')}")
        A("")

    # ── status별 섹션 ──
    by_status: dict[str, list[dict]] = {s: [] for s in STATUS_ORDER}
    for e in exps:
        by_status[e["status"]].append(e)

    header = ("| id | title | dataset | status | notion | aliases(구 id) | best | scripts |\n"
              "|---|---|---|---|---|---|---|---|")
    titles = {
        "active": "## 🟢 Active (정책 준수 · 유효 결과 보유)",
        "to-run": "## 🔵 To-run (Notion 현행 · 정의 확정 · 전 통제변수+MSE 재실행 대상)",
        "planned": "## ⚪ Planned (코드 미존재/대기)",
        "superseded": "## 🟠 Superseded",
        "discarded": "## 🔴 Discarded (인용·재사용 금지)",
        "archived": "## ⚫ Archived",
    }
    for st in STATUS_ORDER:
        rows = by_status[st]
        if not rows:
            continue
        A(titles[st])
        A("")
        A(header)
        for e in sorted(rows, key=lambda x: x["id"]):
            A(_row(e))
        A("")
        notes = [e for e in rows if e.get("note") or e.get("reason")]
        if notes:
            for e in notes:
                txt = (e.get("reason") or e.get("note") or "").strip()
                A(f"  - **{e['id']}**: {txt}")
            A("")

    # ── 기존 결과 버킷 (재실행 전 보존) ──
    legacy_rows = [(e, lr) for e in exps for lr in (e.get("legacy_results") or [])]
    if legacy_rows:
        A("## 기존 결과 버킷 (재실행 전 보존 · execution 폴더 삭제 금지)")
        A("")
        A("| 실험(slug) | notion | bucket | 기존 결과 | 사유 |")
        A("|---|---|---|---|---|")
        bemoji = {"superseded": "🟠", "discarded": "🔴"}
        for e, lr in sorted(legacy_rows, key=lambda x: x[0]["id"]):
            b = lr.get("bucket", "")
            A(f"| `{e['id']}` | {e.get('notion_id') or '—'} | {bemoji.get(b,'')} {b} "
              f"| {lr.get('result','')} | {lr.get('reason','')} |")
        A("")

    # ── 평탄한 ID↔스크립트 매핑 (grep 용) ──
    A("## ID ↔ 스크립트 매핑 (전체)")
    A("")
    A("| id | notion | status | script |")
    A("|---|---|---|---|")
    for e in sorted(exps, key=lambda x: (STATUS_ORDER.index(x["status"]), x["id"])):
        scripts = e.get("scripts", []) or ["—"]
        for s in scripts:
            A(f"| `{e['id']}` | {e.get('notion_id') or '—'} | {e['status']} | `{s}` |")
    A("")

    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="드리프트 검사만(파일 쓰지 않음)")
    ap.add_argument("--stdout", action="store_true", help="stdout으로 출력")
    args = ap.parse_args()

    data = load_ledger()
    out = render(data)

    if args.stdout:
        sys.stdout.write(out)
        return 0
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != out:
            print(f"드리프트 감지: {OUT.relative_to(REPO)} 가 ledger와 불일치. 재생성 필요.")
            return 1
        print("OK: 리포트가 ledger와 일치.")
        return 0

    OUT.write_text(out, encoding="utf-8")
    n = len(data.get("experiments", []))
    print(f"생성됨: {OUT.relative_to(REPO)}  ({n} experiments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
