#!/usr/bin/env python3
"""I5_S1: Train-only VB-offset shift for run1-excluded cases (2, 12).

문제(진단): EXCLUDED_RUNS={(2,1),(12,1)}로 case 2/12는 첫 사용 run=2에서 VB가 각각
0.14/0.05로 시작한다(다른 13개 case는 run1 VB=0). 그런데 Delta feature는 이미 첫
사용 run 기준(run2에서 delta=0)이라, case 2/12만 "delta≈0 ↔ VB=0.14" 모순 신호를
저-마모 구간에 주입한다.

가설: case 2/12가 **train pool에 있을 때만** 타겟을 첫-사용-run VB만큼 평행이동
(run2→0)하면 feature-target 정렬이 복원되어 저-마모 매핑이 깨끗해진다.

누설 없음(정책 ①): 평가 프로토콜(A1)은 baseline과 완전 동일 — 절대 VB·observed-only·
per-case RMSE→mean. test fold가 case 2/12일 때도 shift 없이 절대 VB로 예측·평가한다.
바뀌는 것은 오직 "train 타겟"뿐 → test 라벨 미사용.

통제 비교(같은 config·같은 seed):
  arm A  best_noshift   : I4 winner config, shift 없음 (→ 0.094487 재현 기대)
  arm B  best_trainshift: 동일 config, case 2/12 train 타겟 평행이동

Model: I4_S1 winner config (hidden=256, layers=3, dropout=0.1, head_hidden=64,
       lr=1e-3, wd=1e-4, epochs=150, bidir=False).

Output: experiments/executions/I5/S1/{timestamp}_trainshift_excluded/
"""
from __future__ import annotations

import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_B1_S1_comparison_feature_based as b1   # noqa: E402
import run_I4_S1_featlstm_hpo as i4               # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories  # noqa: E402
import torch                                       # noqa: E402

CASE_SCOPE        = b1.CASE_SCOPE
NON_OBSERVED_RUNS = b1.NON_OBSERVED_RUNS
META_FEATURES     = b1.META_FEATURES
SEEDS             = b1.SEEDS
MASK              = b1.MASK

SHIFT_CASES = {2, 12}   # EXCLUDED_RUNS의 case (run1 미사용)

BEST_CFG = dict(
    hidden_size=256, num_layers=3, dropout=0.1, head_hidden=64,
    lr=1e-3, weight_decay=1e-4, epochs=150, grad_clip=1.0, bidirectional=False,
)
WINNER_REF = 0.094487   # I4_S1 winner (best_noshift 재현 기대)


def make_offset(all_cases: dict) -> dict[int, float]:
    """case 2/12 → 첫-사용-run(VB[0]) offset, 그 외 0."""
    off = {}
    for c, info in all_cases.items():
        off[c] = float(info["vb"][0]) if c in SHIFT_CASES else 0.0
    return off


def locv_seed(all_cases, offset, input_dim, cfg, device, seed, shift_on, model_name, collector):
    """1 seed LOCV-15. shift_on이면 train pool의 case 2/12 타겟을 평행이동.
    평가는 항상 절대 VB(=baseline A1 동일)."""
    per_fold: dict[int, float] = {}
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {}
        for c in CASE_SCOPE:
            if c == tc or c not in all_cases:
                continue
            info = all_cases[c]
            if shift_on and offset.get(c, 0.0) != 0.0:
                info = {**info, "vb": (info["vb"] - offset[c]).astype(np.float32)}
            train[c] = info
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = i4.fit_predict(train, {tc: all_cases[tc]}, input_dim, cfg, device, seed)
        runs   = all_cases[tc]["runs"]
        y_pred = preds[tc]                      # 절대 VB 공간 (test shift 없음)
        y_true = all_cases[tc]["vb"]            # 절대 VB
        if collector is not None:
            collect(collector, model_name, seed, tc, runs, y_true, y_pred, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
        per_fold[tc] = float(np.sqrt(mean_squared_error(y_true[obs], y_pred[obs])))
    macro = float(np.mean(list(per_fold.values()))) if per_fold else float("nan")
    return macro, per_fold


def eval_arm(all_cases, offset, input_dim, cfg, device, shift_on, model_name, collector):
    seed_rmses, fold_acc = [], {c: [] for c in CASE_SCOPE}
    for seed in SEEDS:
        macro, pf = locv_seed(all_cases, offset, input_dim, cfg, device, seed,
                              shift_on, model_name, collector)
        seed_rmses.append(macro)
        for c, v in pf.items():
            fold_acc[c].append(v)
    return {
        "rmse_mean": float(np.mean(seed_rmses)),
        "rmse_std": float(np.std(seed_rmses)),
        "seed_rmses": seed_rmses,
        "per_fold_mean": {c: float(np.mean(v)) for c, v in fold_acc.items() if v},
    }


def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/I5/S1" / f"{ts}_trainshift_excluded"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I5_S1: Train-only VB-offset shift for excluded-run cases (2,12) ===")
    log(f"model = I4 winner config {BEST_CFG}")
    log("정책 ①: 평가는 baseline A1 완전 동일(절대 VB), train 타겟만 shift → 누설 없음")

    # ── Data (B1 파이프라인) ──────────────────────────────────────────────────
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + b1.SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = b1.preprocess(process_df)
    raw_cache, first_run = b1.build_raw_cache(signal_df, proc_clean)
    all_cases  = b1.build_delta_meta(raw_cache, first_run, proc_clean)
    input_dim  = bin(MASK).count("1") * 4 + len(META_FEATURES)
    offset     = make_offset(all_cases)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | input_dim={input_dim} | seeds={SEEDS}")
    log(f"offset: " + ", ".join(f"case{c}={offset[c]:.4f}" for c in sorted(SHIFT_CASES)))

    pred_rows: list[dict] = []
    t0 = time_mod.time()

    log("\n── arm A: best_noshift (I4 winner 재현) ──")
    resA = eval_arm(all_cases, offset, input_dim, BEST_CFG, device,
                    shift_on=False, model_name="best_noshift", collector=pred_rows)
    log(f"  RMSE = {resA['rmse_mean']:.6f} ± {resA['rmse_std']:.6f}  "
        f"(I4 winner ref {WINNER_REF:.6f}, Δ={resA['rmse_mean']-WINNER_REF:+.6f})")

    log("\n── arm B: best_trainshift (case 2/12 train 타겟 평행이동) ──")
    resB = eval_arm(all_cases, offset, input_dim, BEST_CFG, device,
                    shift_on=True, model_name="best_trainshift", collector=pred_rows)
    log(f"  RMSE = {resB['rmse_mean']:.6f} ± {resB['rmse_std']:.6f}")

    delta = resB["rmse_mean"] - resA["rmse_mean"]
    log(f"\n  Δ(shift − noshift) = {delta:+.6f}  "
        f"⇒ {'개선' if delta < 0 else '악화/중립'}")

    # ── per-case 비교 ──────────────────────────────────────────────────────────
    pfA, pfB = resA["per_fold_mean"], resB["per_fold_mean"]
    common = [c for c in CASE_SCOPE if c in pfA and c in pfB]
    log("\n  per-case RMSE (noshift → shift, Δ):")
    for c in common:
        tag = "  ← SHIFT_CASE" if c in SHIFT_CASES else ""
        log(f"    case {c:>2}: {pfA[c]:.4f} → {pfB[c]:.4f}  ({pfB[c]-pfA[c]:+.4f}){tag}")
    others = [c for c in common if c not in SHIFT_CASES]
    log(f"\n  shift-case(2,12) 평균: {np.mean([pfA[c] for c in SHIFT_CASES]):.4f} "
        f"→ {np.mean([pfB[c] for c in SHIFT_CASES]):.4f}")
    log(f"  나머지 13 case 평균  : {np.mean([pfA[c] for c in others]):.4f} "
        f"→ {np.mean([pfB[c] for c in others]):.4f}")

    # ── 산출물 ─────────────────────────────────────────────────────────────────
    pred_df = save_predictions(pred_rows, out / "metrics")
    plot_case_trajectories(pred_df, out / "figures",
                           title="I5_S1 noshift vs trainshift (FeatLSTM best)")

    # per-case 비교 막대
    fig, ax = plt.subplots(figsize=(13, 4.6))
    x = np.arange(len(common)); w = 0.4
    ax.bar(x - w/2, [pfA[c] for c in common], w, label="noshift", color="#888")
    ax.bar(x + w/2, [pfB[c] for c in common], w, label="trainshift", color="#d62728")
    for i, c in enumerate(common):
        if c in SHIFT_CASES:
            ax.axvspan(i - 0.5, i + 0.5, color="gold", alpha=0.18, zorder=0)
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in common])
    ax.axhline(resA["rmse_mean"], ls=":", color="#555", lw=1, label=f"noshift macro {resA['rmse_mean']:.4f}")
    ax.axhline(resB["rmse_mean"], ls="--", color="#d62728", lw=1.1, label=f"shift macro {resB['rmse_mean']:.4f}")
    ax.set_xlabel("Case (gold = shift cases 2,12)"); ax.set_ylabel("RMSE (5-seed mean)")
    ax.set_title(f"I5_S1: per-case RMSE  noshift vs train-only shift  (Δmacro={delta:+.6f})")
    ax.legend(fontsize=8, ncol=2); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_per_case_compare.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figures" / "01_per_case_compare.svg", bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame([
        {"arm": "best_noshift", **{k: BEST_CFG[k] for k in BEST_CFG},
         "rmse_mean": resA["rmse_mean"], "rmse_std": resA["rmse_std"],
         "seed_rmses": resA["seed_rmses"]},
        {"arm": "best_trainshift", **{k: BEST_CFG[k] for k in BEST_CFG},
         "rmse_mean": resB["rmse_mean"], "rmse_std": resB["rmse_std"],
         "seed_rmses": resB["seed_rmses"]},
    ]).to_csv(out / "metrics" / "arms.csv", index=False)

    (out / "metrics" / "summary.json").write_text(json.dumps({
        "experiment": "I5_S1_trainshift_excluded",
        "model_cfg": BEST_CFG, "shift_cases": sorted(SHIFT_CASES), "offset": offset,
        "arm_noshift": {k: resA[k] for k in ("rmse_mean", "rmse_std", "seed_rmses")},
        "arm_trainshift": {k: resB[k] for k in ("rmse_mean", "rmse_std", "seed_rmses")},
        "delta_shift_minus_noshift": delta,
        "per_case_noshift": pfA, "per_case_trainshift": pfB,
        "winner_ref": WINNER_REF,
    }, indent=2, default=str), encoding="utf-8")

    log("\n=== SUMMARY ===")
    log(f"  arm A noshift    : {resA['rmse_mean']:.6f} ± {resA['rmse_std']:.6f}")
    log(f"  arm B trainshift : {resB['rmse_mean']:.6f} ± {resB['rmse_std']:.6f}")
    log(f"  Δ                : {delta:+.6f}  [{time_mod.time()-t0:.0f}s]")
    (out / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone → {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
