#!/usr/bin/env python3
"""I19_S2: PGA — Target Support Set을 논문 설계에 맞춰 분리(source/support 구분).

I19_S1은 t*를 "train 14-case 전체 풀링 최대 가공시간"으로 근사해, 결과적으로 Case11
(이 데이터셋 전체 최댓값 보유)만 외삽 대상이 되는 보수적인 버전이었다.

논문(Kim et al. 2026) Table 5를 보면 실제로는 3-way 분할이다:
  - source domain(training set): 완전 라벨 있는 지도학습 데이터, 분석모델(xi,q,r,m) fit에 사용
  - target support set: **동일 조건(operating condition)의 case 1개**, t*(외삽 경계)만 결정
  - target test set: held-out, "반드시 support set보다 긴 가공시간"이 되도록 설계에서 의도적으로 선택

NASA milling 데이터셋은 (DOC, feed, material) 조합마다 정확히 2개의 replicate case가
있다(예: (0.75,0.25,1) -> Case3, Case11 — 논문의 Condition1->2 시나리오와 정확히 일치).
이 replicate 구조를 그대로 이용해 15-LOCV를 유지하면서 논문의 3-way 분할을 재현한다:

  - target support set = held-out test case의 "동일 조건 sibling"(1개 case)
  - source domain = train 14-case에서 sibling을 제외한 나머지 13개
  - t* = sibling(support set)의 관측 최대 가공시간
  - 분석모델(xi,q,r,m)은 source(13-case)만으로 fit — 논문처럼 support set은 분석모델
    fit에 쓰지 않고 오직 t* 결정에만 사용

예외: Case15의 조건 짝(Case6)은 CASE_SCOPE에서 제외돼 있어 sibling이 없음 — 이 fold만
I19_S1과 동일한 폴백(train 14-case 전체 풀링)을 사용.

I8_S4의 기존 FeatLSTM predictions.csv(5-seed) 재사용, 재학습 없음.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402
from run_I19_S1_physics_guided_adjustment import (  # noqa: E402
    fit_analytical_model, analytical_vb, I8_PREDICTIONS, MODEL_TYPE,
)

CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def build_sibling_map(process_df: pd.DataFrame) -> dict[int, int | None]:
    """(DOC, feed, material) 조합이 동일한 case를 서로의 sibling으로 지정."""
    info = process_df.groupby("case")[["DOC", "feed", "material"]].first()
    groups = info.reset_index().groupby(["DOC", "feed", "material"])["case"].apply(list)
    sibling: dict[int, int | None] = {}
    for cases in groups:
        if len(cases) == 2:
            sibling[cases[0]] = cases[1]
            sibling[cases[1]] = cases[0]
        else:
            for c in cases:
                sibling[c] = None
    return sibling


def apply_pga_source_support(sub_df: pd.DataFrame, process_df: pd.DataFrame,
                             coef: np.ndarray, t_star: float) -> pd.DataFrame:
    out = sub_df.merge(process_df[["case", "run", "time", "DOC", "feed", "material"]],
                       on=["case", "run"], how="left")
    vb_t_star = out.apply(lambda r: analytical_vb(coef, r["feed"], r["DOC"], t_star, r["material"]), axis=1)
    vb_t = out.apply(lambda r: analytical_vb(coef, r["feed"], r["DOC"], r["time"], r["material"]), axis=1)
    extrap = out["time"].to_numpy() > t_star
    ratio = vb_t.to_numpy() / vb_t_star.to_numpy()
    out["vb_pred_pga"] = out["vb_pred"].to_numpy()
    out.loc[extrap, "vb_pred_pga"] = out.loc[extrap, "vb_pred"].to_numpy() * ratio[extrap]
    out["extrapolated"] = extrap
    return out


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I19" / "S2" / f"{ts}_pga_sibling_support_set"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I19_S2: PGA with sibling-based target support set (source/support 분리) ===")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    preds = pd.read_csv(I8_PREDICTIONS)
    preds = preds[preds["model"] == MODEL_TYPE].copy()

    sibling = build_sibling_map(process_df)
    log(f"Sibling map(동일 DOC/feed/material 조합): {sibling}")

    fold_info = []
    all_rows = []
    for tc in CASE_SCOPE:
        train_ids = [c for c in CASE_SCOPE if c != tc]
        sib = sibling.get(tc)
        if sib is not None and sib in train_ids:
            support_ids = [sib]
            source_ids = [c for c in train_ids if c != sib]
            t_star = float(process_df[process_df["case"] == sib]["time"].max())
            fallback = False
        else:
            support_ids = []
            source_ids = train_ids
            t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
            fallback = True

        coef, r2, n_fit = fit_analytical_model(source_ids, process_df)
        test_max_time = float(process_df[process_df["case"] == tc]["time"].max())
        n_exceed = int((process_df[process_df["case"] == tc]["time"] > t_star).sum())
        fold_info.append({"case": tc, "support_case": sib, "fallback_pooled": fallback,
                          "t_star": t_star, "test_max_time": test_max_time, "n_exceed": n_exceed,
                          "analytical_r2": r2, "n_fit_points": n_fit, "n_source_cases": len(source_ids)})
        tag = "[FALLBACK pooled]" if fallback else f"support={sib}"
        log(f"  case={tc:2d}  {tag:18s}  t*={t_star:5.0f}  test_max_time={test_max_time:5.0f}  "
            f"exceed_runs={n_exceed}  analytical_R2={r2:.3f}(n={n_fit}, source_cases={len(source_ids)})")

        sub = preds[preds["case"] == tc].copy()
        adjusted = apply_pga_source_support(sub, process_df, coef, t_star)
        all_rows.append(adjusted)

    full = pd.concat(all_rows, ignore_index=True)

    def macro_rmse(df: pd.DataFrame, pred_col: str) -> tuple[float, float]:
        obs = df[df["observed"]]
        per_seed = []
        for seed in sorted(obs["seed"].unique()):
            s = obs[obs["seed"] == seed]
            per_case = s.groupby("case").apply(lambda g: np.sqrt(mean_squared_error(g["vb_true"], g[pred_col])))
            per_seed.append(per_case.mean())
        return float(np.mean(per_seed)), float(np.std(per_seed))

    rmse_raw_mean, rmse_raw_std = macro_rmse(full, "vb_pred")
    rmse_pga_mean, rmse_pga_std = macro_rmse(full, "vb_pred_pga")
    log(f"\n=== 전체 15-case RMSE ===")
    log(f"  Raw FeatLSTM(I8):  {rmse_raw_mean:.6f}±{rmse_raw_std:.6f}")
    log(f"  PGA(sibling support) 적용 후: {rmse_pga_mean:.6f}±{rmse_pga_std:.6f}  "
        f"(Δ={rmse_pga_mean-rmse_raw_mean:+.6f})")

    log(f"\n=== 외삽 대상 case별 RMSE 비교 ===")
    affected_cases = [f["case"] for f in fold_info if f["n_exceed"] > 0]
    log(f"외삽이 실제 발생한 case: {affected_cases}")
    case_compare = []
    for c in affected_cases:
        cc = full[(full["case"] == c) & (full["observed"])]
        raw_r = cc.groupby("seed").apply(lambda g: np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"])))
        pga_r = cc.groupby("seed").apply(lambda g: np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred_pga"])))
        delta = pga_r.mean() - raw_r.mean()
        case_compare.append({"case": c, "rmse_raw": float(raw_r.mean()), "rmse_pga": float(pga_r.mean()),
                             "delta": float(delta)})
        log(f"  case={c:2d}  raw={raw_r.mean():.4f}  pga={pga_r.mean():.4f}  Δ={delta:+.4f}")

    full_out = full.rename(columns={"vb_pred": "vb_pred_raw"})
    full_out["model"] = MODEL_TYPE
    full_out.to_csv(out_dir / "metrics" / "predictions_with_pga.csv", index=False)
    pd.DataFrame(fold_info).to_csv(out_dir / "metrics" / "fold_analytical_fit.csv", index=False)

    plot_frames = []
    for tag, col in [("raw", "vb_pred_raw"), ("pga", "vb_pred_pga")]:
        pf = full_out[["case", "run", "seed", "vb_true", col, "observed"]].rename(columns={col: "vb_pred"})
        pf["model"] = f"FeatLSTM_{tag}"
        plot_frames.append(pf)
    plot_case_trajectories(pd.concat(plot_frames, ignore_index=True), out_dir / "figures",
                           title="I19_S2: FeatLSTM Raw vs PGA(sibling support set) VB Trajectory")

    summary = {
        "experiment": "I19_S2_pga_sibling_support_set",
        "model": MODEL_TYPE, "source_predictions": str(I8_PREDICTIONS),
        "sibling_map": sibling, "fold_info": fold_info,
        "rmse_raw_mean": rmse_raw_mean, "rmse_raw_std": rmse_raw_std,
        "rmse_pga_mean": rmse_pga_mean, "rmse_pga_std": rmse_pga_std,
        "delta_pga_vs_raw": rmse_pga_mean - rmse_raw_mean,
        "affected_cases": affected_cases, "case_compare": case_compare,
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
