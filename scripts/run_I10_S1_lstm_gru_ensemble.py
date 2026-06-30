#!/usr/bin/env python3
"""I10_S1: FeatLSTM + FeatGRU Ensemble (I8 HPO-best).

전략:
  1. Ens_PerSeed  : (LSTM_k + GRU_k)/2 for each seed k → 5+10 seed ensemble
  2. Ens_FullAvg  : 모든 (n_seeds × 2) 예측의 단순 평균 → 단일 예측
  3. Ens_w{w}     : LSTM avg × w + GRU avg × (1-w), w ∈ sweep
  4. LSTM_avg/GRU_avg : 모델별 seed 평균 (비교 기준)

기존 I8_S4 predictions(seeds 0-4) 활용 + seeds 5-9 추가 실행.
"""
from __future__ import annotations

import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, preprocess, compute_sigma,
    build_raw_cases,
)
from _i8_hpo_runner import fit_predict_rnn_hpo   # noqa: E402
from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories,
    locv_metrics_from_predictions,
)

# ─── 상수 ────────────────────────────────────────────────────────────────────
I8_PRED_CSV = ROOT / "experiments/executions/I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv"

SEEDS_BASE = [0, 1, 2, 3, 4]
SEEDS_EXT  = [5, 6, 7, 8, 9]

WEIGHT_SWEEP = [0.3, 0.4, 0.5, 0.6, 0.7]

FEATLSTM_BEST: dict = {
    "hidden_size": 64, "num_layers": 4, "dropout": 0.19817977374853749,
    "head_hidden": 128, "lr": 0.003310704753633179,
    "weight_decay": 0.0005849744274292497, "noise_alpha": 0.20,
}
FEATGRU_BEST: dict = {
    "hidden_size": 128, "num_layers": 2, "dropout": 0.10250332782519057,
    "head_hidden": 32, "lr": 0.0010802651928861684,
    "weight_decay": 1.584086778692536e-05, "noise_alpha": 0.25,
}
MODEL_CFGS: dict[str, dict] = {
    "FeatLSTM": FEATLSTM_BEST,
    "FeatGRU":  FEATGRU_BEST,
}

I6_BEST = 0.084386   # current overall best


# ─── 헬퍼 ────────────────────────────────────────────────────────────────────

def per_seed_case_rmse(df_obs: pd.DataFrame) -> tuple[float, float, list[float]]:
    seed_rmses = []
    for _, sg in df_obs.groupby("seed"):
        case_rmses = [
            float(np.sqrt(np.mean((cg["vb_pred"] - cg["vb_true"]) ** 2)))
            for _, cg in sg.groupby("case")
        ]
        seed_rmses.append(float(np.mean(case_rmses)))
    return float(np.mean(seed_rmses)), float(np.std(seed_rmses)), seed_rmses


def single_rmse(sub_obs: pd.DataFrame) -> float:
    case_rmses = [
        float(np.sqrt(np.mean((cg["vb_pred"] - cg["vb_true"]) ** 2)))
        for _, cg in sub_obs.groupby("case")
    ]
    return float(np.mean(case_rmses))


def run_extra_seeds(all_cases: dict, device: torch.device, log) -> list[dict]:
    """SEEDS_EXT (5~9)에 대해 FeatLSTM + FeatGRU LOCV 예측."""
    rows: list[dict] = []
    for model_name, cfg in MODEL_CFGS.items():
        alpha = float(cfg["noise_alpha"])
        log(f"  [{model_name}] seeds {SEEDS_EXT}")
        for seed in SEEDS_EXT:
            for tc in CASE_SCOPE:
                if tc not in all_cases:
                    continue
                train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                sigma = compute_sigma(train, alpha)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred = fit_predict_rnn_hpo(
                        train, all_cases[tc], model_name, sigma, device, seed,
                        hidden_size=int(cfg["hidden_size"]),
                        num_layers=int(cfg["num_layers"]),
                        dropout=float(cfg["dropout"]),
                        head_hidden=int(cfg["head_hidden"]),
                        lr=float(cfg["lr"]),
                        weight_decay=float(cfg["weight_decay"]),
                    )
                collect(rows, model_name, seed, tc,
                        all_cases[tc]["runs"], all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
    return rows


def build_ensemble_predictions(indiv_obs: pd.DataFrame) -> list[dict]:
    """개별 모델 observed 예측 → 앙상블 전략별 rows."""
    rows: list[dict] = []
    all_seeds = sorted(indiv_obs["seed"].unique())

    lstm_pred = indiv_obs[indiv_obs["model"] == "FeatLSTM"].set_index(["seed", "case", "run"])["vb_pred"]
    gru_pred  = indiv_obs[indiv_obs["model"] == "FeatGRU"].set_index(["seed", "case", "run"])["vb_pred"]
    lstm_avg  = lstm_pred.groupby(level=["case", "run"]).mean()
    gru_avg   = gru_pred.groupby(level=["case", "run"]).mean()

    cr_meta = (indiv_obs[indiv_obs["model"] == "FeatLSTM"]
               .drop_duplicates(["case", "run"])
               [["case", "run", "vb_true", "observed"]])

    # Per-seed ensemble
    for seed in all_seeds:
        for _, row_t in cr_meta.iterrows():
            c, r = int(row_t["case"]), int(row_t["run"])
            k = (seed, c, r)
            if k not in lstm_pred.index or k not in gru_pred.index:
                continue
            rows.append({
                "model": "Ens_PerSeed", "seed": seed, "case": c, "run": r,
                "vb_pred": float((lstm_pred[k] + gru_pred[k]) / 2.0),
                "vb_true": float(row_t["vb_true"]),
                "observed": bool(row_t["observed"]),
            })

    # Full average (n_seeds × 2)
    for _, row_t in cr_meta.iterrows():
        c, r = int(row_t["case"]), int(row_t["run"])
        if (c, r) not in lstm_avg.index or (c, r) not in gru_avg.index:
            continue
        rows.append({
            "model": "Ens_FullAvg", "seed": 0, "case": c, "run": r,
            "vb_pred": float((lstm_avg[(c, r)] + gru_avg[(c, r)]) / 2.0),
            "vb_true": float(row_t["vb_true"]),
            "observed": bool(row_t["observed"]),
        })

    # Weight sweep
    for w in WEIGHT_SWEEP:
        label = f"Ens_w{int(round(w * 10))}LSTM"
        for _, row_t in cr_meta.iterrows():
            c, r = int(row_t["case"]), int(row_t["run"])
            if (c, r) not in lstm_avg.index or (c, r) not in gru_avg.index:
                continue
            rows.append({
                "model": label, "seed": 0, "case": c, "run": r,
                "vb_pred": float(w * lstm_avg[(c, r)] + (1 - w) * gru_avg[(c, r)]),
                "vb_true": float(row_t["vb_true"]),
                "observed": bool(row_t["observed"]),
            })

    # Model seed averages
    for label, avg_s in [("LSTM_avg", lstm_avg), ("GRU_avg", gru_avg)]:
        for _, row_t in cr_meta.iterrows():
            c, r = int(row_t["case"]), int(row_t["run"])
            if (c, r) not in avg_s.index:
                continue
            rows.append({
                "model": label, "seed": 0, "case": c, "run": r,
                "vb_pred": float(avg_s[(c, r)]),
                "vb_true": float(row_t["vb_true"]),
                "observed": bool(row_t["observed"]),
            })

    return rows


def report_results(indiv_obs: pd.DataFrame, ens_df: pd.DataFrame,
                   label: str, log) -> dict[str, dict]:
    results: dict[str, dict] = {}
    ens_obs = ens_df[ens_df["observed"]]

    log(f"\n=== {label} ===")
    log(f"  {'Model':<22} {'RMSE':>10} {'std':>10}  {'Δ vs I6_S1':>12}")
    log("-" * 62)

    for model_name in ["FeatLSTM", "FeatGRU"]:
        sub = indiv_obs[indiv_obs["model"] == model_name]
        m, s, _ = per_seed_case_rmse(sub)
        results[model_name] = {"mean": m, "std": s}
        log(f"  {model_name:<22}  {m:.6f}  ±{s:.6f}  {m-I6_BEST:+.6f}")

    log("")
    ens_model_order = (
        ["Ens_PerSeed"]
        + [f"Ens_w{int(round(w*10))}LSTM" for w in WEIGHT_SWEEP]
        + ["Ens_FullAvg", "LSTM_avg", "GRU_avg"]
    )
    for model_name in ens_model_order:
        sub = ens_obs[ens_obs["model"] == model_name]
        if sub.empty:
            continue
        if model_name == "Ens_PerSeed":
            m, s, _ = per_seed_case_rmse(sub)
            std_str = f"±{s:.6f}"
        else:
            m = single_rmse(sub)
            s = float("nan")
            std_str = "  (single) "
        results[model_name] = {"mean": m, "std": s}
        log(f"  {model_name:<22}  {m:.6f}  {std_str}  {m-I6_BEST:+.6f}")

    return results


def per_case_breakdown(indiv_obs: pd.DataFrame, log) -> None:
    log("\n=== PER-CASE BREAKDOWN (seed-avg predictions) ===")
    log(f"  {'Case':>5} {'LSTM':>8} {'GRU':>8} {'Ens(avg)':>10} {'Best_indiv':>11} {'Δ_ens':>8}")
    log("-" * 60)
    lstm_avg = indiv_obs[indiv_obs["model"] == "FeatLSTM"].groupby(["case", "run"])["vb_pred"].mean()
    gru_avg  = indiv_obs[indiv_obs["model"] == "FeatGRU"].groupby(["case", "run"])["vb_pred"].mean()
    true_cr  = (indiv_obs[indiv_obs["model"] == "FeatLSTM"]
                .drop_duplicates(["case", "run"]).set_index(["case", "run"])["vb_true"])
    ens_avg  = (lstm_avg + gru_avg) / 2
    for c in sorted(indiv_obs["case"].unique()):
        y_t    = true_cr.xs(c, level="case")
        lr     = float(np.sqrt(np.mean((lstm_avg.xs(c, level="case") - y_t) ** 2)))
        gr     = float(np.sqrt(np.mean((gru_avg.xs(c, level="case") - y_t) ** 2)))
        er     = float(np.sqrt(np.mean((ens_avg.xs(c, level="case") - y_t) ** 2)))
        best_i = min(lr, gr)
        log(f"  {c:5d}  {lr:8.4f}  {gr:8.4f}  {er:10.4f}  {best_i:11.4f}  {er-best_i:+8.4f}")


# ─── 메인 ────────────────────────────────────────────────────────────────────

def main() -> None:
    ts_str  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I10" / "S1" / f"{ts_str}_lstm_gru_ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I10_S1: FeatLSTM + FeatGRU Ensemble (I8 HPO-best) ===")
    log(f"Base seeds: {SEEDS_BASE}  |  Extra seeds: {SEEDS_EXT}")
    log(f"I6_S1 baseline RMSE: {I6_BEST}")

    # ── Step 1: 기존 I8_S4 predictions 로드 ────────────────────────────────
    log(f"\nLoading I8_S4 predictions: {I8_PRED_CSV}")
    base_df = pd.read_csv(I8_PRED_CSV)
    base_obs = base_df[
        (base_df["model"].isin(["FeatLSTM", "FeatGRU"])) & base_df["observed"]
    ].copy()
    log(f"  {len(base_obs)} observed rows (FeatLSTM + FeatGRU, seeds 0-4)")

    # ── Step 2: 5-seed 앙상블 분석 ──────────────────────────────────────────
    ens_5s = pd.DataFrame(build_ensemble_predictions(base_obs))
    res_5s = report_results(base_obs, ens_5s, "RESULTS (5-seed base)", log)
    per_case_breakdown(base_obs, log)

    # ── Step 3: 추가 seeds (5~9) 실행 ───────────────────────────────────────
    log("\nRunning extra seeds (5-9) for FeatLSTM + FeatGRU…")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases  = build_raw_cases(signal_df, proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    t0 = time_mod.time()
    ext_rows = run_extra_seeds(all_cases, device, log)
    log(f"  Extra seeds done in {time_mod.time()-t0:.0f}s")

    ext_df  = pd.DataFrame(ext_rows)
    ext_obs = ext_df[ext_df["observed"]].copy()
    all_obs = pd.concat([base_obs, ext_obs], ignore_index=True)
    log(f"  Total: {len(all_obs)} observed rows (seeds 0-9)")

    # ── Step 4: 10-seed 앙상블 분석 ─────────────────────────────────────────
    ens_10s = pd.DataFrame(build_ensemble_predictions(all_obs))
    res_10s = report_results(all_obs, ens_10s, "RESULTS (10-seed extended)", log)
    per_case_breakdown(all_obs, log)

    # ── Step 5: 최적 찾기 ───────────────────────────────────────────────────
    all_results = {
        **{f"{k}_5s":  v for k, v in res_5s.items()},
        **{f"{k}_10s": v for k, v in res_10s.items()},
    }
    best_key  = min(all_results, key=lambda k: all_results[k]["mean"])
    best_rmse = all_results[best_key]["mean"]

    log(f"\n→ Best ensemble: {best_key}  RMSE={best_rmse:.6f}")
    log(f"→ I6_S1 target:  {I6_BEST}")
    log(f"→ Gap:           {best_rmse - I6_BEST:+.6f}")

    # ── Step 6: 산출물 저장 ─────────────────────────────────────────────────
    metrics_dir = out_dir / "metrics"
    figures_dir = out_dir / "figures"
    logs_dir    = out_dir / "logs"
    for d in (metrics_dir, figures_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Individual 10-seed (base + ext) + 10-seed ensemble 합쳐서 저장
    indiv_all = (
        base_df[base_df["model"].isin(["FeatLSTM", "FeatGRU"])].to_dict("records")
        + ext_rows
    )
    all_pred_rows = indiv_all + ens_10s.to_dict("records")
    df_all = save_predictions(all_pred_rows, metrics_dir)

    locv_df = locv_metrics_from_predictions(df_all)
    locv_df.to_csv(metrics_dir / "locv_metrics.csv", index=False)

    plot_models = ["FeatLSTM", "FeatGRU", "Ens_PerSeed", "Ens_FullAvg"]
    plot_case_trajectories(
        df_all[df_all["model"].isin(plot_models)],
        figures_dir,
        title="I10_S1: FeatLSTM+GRU Ensemble (10-seed)",
        models=plot_models,
    )

    summary = {
        "experiment": "I10_S1_lstm_gru_ensemble",
        "i6_s1_best": I6_BEST,
        "seeds_base": SEEDS_BASE,
        "seeds_ext": SEEDS_EXT,
        "results_5seed":  {k: {"mean": v["mean"], "std": v["std"]} for k, v in res_5s.items()},
        "results_10seed": {k: {"mean": v["mean"], "std": v["std"]} for k, v in res_10s.items()},
        "best_ensemble":  best_key,
        "best_rmse":      best_rmse,
        "gap_to_i6":      best_rmse - I6_BEST,
        "execution_dir":  str(out_dir),
    }
    (logs_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    (logs_dir / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
