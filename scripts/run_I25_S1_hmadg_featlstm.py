#!/usr/bin/env python3
"""I25_S1: H-MADG (Mo et al. 2025, RCIM) 학습 전략을 FeatLSTM에 적용 — LOCV-15.

앙상블 prior가 아니라 **base 모델의 학습 방식**을 교체하는 실험. 매 fold에서:
  1. train 14-case를 held-out의 DOC 기준으로 Ds(다른 DOC)/Dq(같은 DOC)로 분할
  2. FOMAML meta-learning (Ds→Dq 방향 meta-prediction task 반복)
  3. Dq로 fine-tune 후 held-out 예측
상세는 scripts/_i25_hmadg_runner.py, 하이퍼파라미터는 configs/techniques/mo2025_hmadg.yaml.

아키텍처·noise_alpha·데이터 파이프라인(3-stat+C7R8)은 I8_S5 plain과 완전 동일
(MODEL_PARAMS를 run_I8_S5_best_confirm_3stat에서 그대로 import) — 비교:
  - I8_S5 None(FeatLSTM)   = 0.089260±0.001772  (올바른 plain baseline)
  - I14_S5 MonoReg-trainonly = 0.086718          (현 leakage-free 공식 RS arm)
성공 기준: I8_S5 대비 유의미한 개선, 이상적으로 I14_S5 돌파.

A9 준수: held-out case의 신호/라벨은 어느 단계에서도 미사용. Ds/Dq 분할에 쓰는
held-out의 DOC는 가공 전 알려진 설정값(A6 meta와 동일 지위) — (a)/(b) 위반 아님.

Output: experiments/executions/class_I/I25/S1/{timestamp}_hmadg_featlstm/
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
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, build_raw_cases, preprocess, compute_sigma, obs_mask,
)
from run_I8_S5_best_confirm_3stat import MODEL_PARAMS  # noqa: E402  (I8 HPO-best 단일 출처)
from _i25_hmadg_runner import fit_predict_rnn_hmadg  # noqa: E402
from _configs import load_technique_config  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
MODEL_NAME = "FeatLSTM"
I8_S5_NONE = 0.089260      # I8_S5 FeatLSTM (plain, 올바른 None baseline)
I14_S5_REF = 0.086718      # MonoReg train-only (현 leakage-free 공식 RS arm)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_technique_config("mo2025_hmadg")
    ml, ft = cfg["meta_learning"], cfg["fine_tuning"]
    seeds = [0] if args.smoke else SEEDS
    meta_epochs = 5 if args.smoke else int(ml["meta_epochs"])
    ft_epochs = 5 if args.smoke else int(ft["epochs"])

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _sfx = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I25/S1" / f"{ts}_hmadg_featlstm{_sfx}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I25_S1: H-MADG (FOMAML + Doc-split + Dq fine-tune) on FeatLSTM ===")
    log(f"technique cfg: split={cfg['split']['criterion']}  inner_lr={ml['inner_lr']}  "
        f"outer_lr={ml['outer_lr']}  ft_lr={ft['lr']}  meta_epochs={meta_epochs}  "
        f"tasks/epoch={ml['tasks_per_epoch']}  k_support={ml['k_support_cases']}  "
        f"q_query={ml['q_query_cases']}  ft_epochs={ft_epochs}")
    p = MODEL_PARAMS[MODEL_NAME]
    log(f"model params (I8 HPO-best, I8_S5와 동일): {p}")
    log(f"baselines: I8_S5 None={I8_S5_NONE}  I14_S5 MonoReg-trainonly={I14_S5_REF}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)
    log(f"Clean cases: {len(all_cases)} (C7R8 included)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    noise_alpha = float(p["noise_alpha"])
    pred_rows = []
    seed_rmses = []
    split_diag_logged = False
    t_total = time_mod.time()
    for seed in seeds:
        fold_rmses = []
        for tc in CASE_SCOPE:
            if tc not in all_cases:
                continue
            train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
            sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred, diag = fit_predict_rnn_hmadg(
                    train, all_cases[tc], "LSTM", sigma, device, seed,
                    hidden_size=int(p["hidden_size"]), num_layers=int(p["num_layers"]),
                    dropout=float(p["dropout"]), head_hidden=int(p["head_hidden"]),
                    weight_decay=float(p["weight_decay"]),
                    inner_lr=float(ml["inner_lr"]), outer_lr=float(ml["outer_lr"]),
                    ft_lr=float(ft["lr"]), meta_epochs=meta_epochs,
                    tasks_per_epoch=int(ml["tasks_per_epoch"]),
                    k_support=int(ml["k_support_cases"]), q_query=int(ml["q_query_cases"]),
                    ft_epochs=ft_epochs,
                )
            if not split_diag_logged and seed == seeds[0]:
                log(f"  [split diag] held-out={tc}: Ds({len(diag['ds'])})={diag['ds']}  "
                    f"Dq({len(diag['dq'])})={diag['dq']}")
            runs = all_cases[tc]["runs"]
            collect(pred_rows, MODEL_NAME, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(tc, runs)
            if omask.sum():
                fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
        split_diag_logged = True
        seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
        seed_rmses.append(seed_rmse)
        log(f"  seed={seed}  RMSE={seed_rmse:.6f}  [{time_mod.time()-t_total:.0f}s elapsed]")

    mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
    log(f"\n=== SUMMARY ===")
    log(f"  I25_S1 H-MADG FeatLSTM = {mu:.6f}±{sd:.6f}")
    log(f"  I8_S5 None(plain)      = {I8_S5_NONE:.6f}  (Δ={mu-I8_S5_NONE:+.6f})")
    log(f"  I14_S5 MonoReg-trainonly = {I14_S5_REF:.6f}  (Δ={mu-I14_S5_REF:+.6f})")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="I25_S1: H-MADG FeatLSTM VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    summary = {
        "experiment": "I25_S1_hmadg_featlstm",
        "model": MODEL_NAME, "seeds": seeds, "model_params": p,
        "technique_cfg": cfg, "meta_epochs": meta_epochs, "ft_epochs": ft_epochs,
        "rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses,
        "i8_s5_none_ref": I8_S5_NONE, "i14_s5_ref": I14_S5_REF,
        "delta_vs_none": mu - I8_S5_NONE, "delta_vs_i14_s5": mu - I14_S5_REF,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
