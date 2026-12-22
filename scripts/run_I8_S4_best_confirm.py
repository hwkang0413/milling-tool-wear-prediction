#!/usr/bin/env python3
"""I8_S4: Best-config confirmation — S1/S2/S3 최적 파라미터 → 5-seed 공식 평가.

S1/S2/S3 study.db에서 best params를 로드하고 LOCV-15 5-seed 재실행.
산출물 정책 적용: predictions.csv + case별 vb_trajectories.

사용법:
  python run_I8_S4_best_confirm.py --s1 <S1 exec dir> --s2 <S2 exec dir> --s3 <S3 exec dir>
  python run_I8_S4_best_confirm.py --auto   # executions/I8/S{1,2,3}에서 최신 자동 탐색
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, META_FEATURES,
    build_raw_cases, preprocess, compute_sigma, obs_mask,
)
from _i8_hpo_runner import (  # noqa: E402
    fit_predict_rnn_hpo, fit_predict_tcn_hpo,
)
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def load_best_params(exec_dir: Path) -> dict:
    summary_path = exec_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.json not found in {exec_dir}")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return data["best_params"], data["model"], data.get("best_value")


def find_latest_exec(base: Path) -> Path:
    dirs = sorted(base.glob("*/"), key=lambda p: p.name)
    if not dirs:
        raise FileNotFoundError(f"No exec dirs found under {base}")
    return dirs[-1]


def run_locv_5seed(
    model_type: str,
    best_params: dict,
    all_cases: dict,
    device: torch.device,
    pred_rows: list,
    log,
) -> dict:
    """5-seed LOCV-15 실행 → per-seed, per-case RMSE 수집."""
    noise_alpha = float(best_params.get("noise_alpha", 0.0))
    seed_rmses: list[float] = []

    for seed in SEEDS:
        fold_rmses: list[float] = []
        for tc in CASE_SCOPE:
            if tc not in all_cases:
                continue
            train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
            sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if model_type in ("FeatLSTM", "FeatGRU"):
                    pred = fit_predict_rnn_hpo(
                        train, all_cases[tc], model_type, sigma, device, seed,
                        hidden_size=int(best_params["hidden_size"]),
                        num_layers=int(best_params["num_layers"]),
                        dropout=float(best_params["dropout"]),
                        head_hidden=int(best_params["head_hidden"]),
                        lr=float(best_params["lr"]),
                        weight_decay=float(best_params["weight_decay"]),
                    )
                else:  # FeatTCN
                    pred = fit_predict_tcn_hpo(
                        train, all_cases[tc], sigma, device, seed,
                        n_layers=int(best_params["n_layers"]),
                        channels=int(best_params["channels"]),
                        kernel_size=int(best_params["kernel_size"]),
                        dropout=float(best_params["dropout"]),
                        lr=float(best_params["lr"]),
                        weight_decay=float(best_params["weight_decay"]),
                    )

            runs = all_cases[tc]["runs"]
            collect(pred_rows, model_type, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(tc, runs)
            if omask.sum() == 0:
                continue
            from sklearn.metrics import mean_squared_error
            fold_rmses.append(float(np.sqrt(mean_squared_error(
                all_cases[tc]["vb"][omask], pred[omask]))))

        seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
        seed_rmses.append(seed_rmse)
        log(f"    seed={seed}  RMSE={seed_rmse:.6f}")

    return {
        "mean": float(np.mean(seed_rmses)),
        "std": float(np.std(seed_rmses)),
        "seed_rmses": seed_rmses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1", type=Path, default=None)
    parser.add_argument("--s2", type=Path, default=None)
    parser.add_argument("--s3", type=Path, default=None)
    parser.add_argument("--auto", action="store_true", help="최신 S1/S2/S3 exec 자동 탐색")
    args = parser.parse_args()

    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I8" / "S4" / f"{ts}_best_confirm"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I8_S4: Best-config 5-seed confirmation ===")

    # ── S1/S2/S3 exec dir 결정 ─────────────────────────────────────────────────
    base_I8 = ROOT / "experiments" / "executions" / "I8"
    if args.auto or (args.s1 is None and args.s2 is None and args.s3 is None):
        s1_dir = find_latest_exec(base_I8 / "S1")
        s2_dir = find_latest_exec(base_I8 / "S2")
        s3_dir = find_latest_exec(base_I8 / "S3")
        log(f"Auto-detected dirs: S1={s1_dir.name}, S2={s2_dir.name}, S3={s3_dir.name}")
    else:
        s1_dir = args.s1
        s2_dir = args.s2
        s3_dir = args.s3

    configs = {}
    for label, d in [("FeatLSTM", s1_dir), ("FeatGRU", s2_dir), ("FeatTCN", s3_dir)]:
        params, model_type, proxy_rmse = load_best_params(d)
        configs[label] = {"params": params, "model_type": model_type, "proxy_rmse": proxy_rmse}
        log(f"  [{label}] proxy_RMSE={proxy_rmse:.6f}  params={params}")

    # ── 데이터 로드 ────────────────────────────────────────────────────────────
    log("\nLoading data…")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases  = build_raw_cases(signal_df, proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    # ── 5-seed LOCV 실행 ───────────────────────────────────────────────────────
    results = {}
    pred_rows: list[dict] = []
    t_total = time_mod.time()

    for model_type, cfg in configs.items():
        log(f"\n[{model_type}] 5-seed LOCV…")
        t0 = time_mod.time()
        res = run_locv_5seed(model_type, cfg["params"], all_cases, device, pred_rows, log)
        elapsed = time_mod.time() - t0
        log(f"  [{model_type}] mean={res['mean']:.6f}  std={res['std']:.6f}  [{elapsed:.0f}s]")
        results[model_type] = {**res, "proxy_rmse": cfg["proxy_rmse"], "best_params": cfg["params"]}

    # ── 산출물 저장 ────────────────────────────────────────────────────────────
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I8_S4: Best-config VB Trajectory (5-seed)")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    # ── 요약 ──────────────────────────────────────────────────────────────────
    log("\n=== SUMMARY ===")
    log(f"{'Model':<12} {'Proxy':>8} {'5-seed mean':>12} {'std':>8}")
    log("-" * 50)
    for m, r in results.items():
        log(f"{m:<12} {r['proxy_rmse']:>8.6f} {r['mean']:>12.6f} {r['std']:>8.6f}")

    log(f"\nTotal elapsed: {time_mod.time() - t_total:.0f}s")

    summary = {
        "experiment": "I8_S4_best_confirm",
        "seeds": SEEDS,
        "results": results,
        "execution_dir": str(out_dir),
        "total_elapsed_s": time_mod.time() - t_total,
    }
    (out_dir / "logs" / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text(
        "\n".join(log_lines), encoding="utf-8")

    log(f"Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
