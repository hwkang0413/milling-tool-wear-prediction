#!/usr/bin/env python3
"""I18_S1: Run-Late 지수 가중 손실(Exponential Late-Run Loss Weighting) — FeatLSTM.

고마모 구간 과소예측 문제(I7 비대칭손실 NEGATIVE, I13 IMMD 표현공간 NEGATIVE)에 대한
세 번째 각도: 손실 "크기"를 run 위치로 가중한다.

    w(tau) = exp(beta * tau),   tau = (t-1)/(T-1) in [0,1]  (case별 정규화 run 위치)

case 내에서 w를 평균 1로 재정규화(w /= mean(w))해서 beta에 따라 전체 loss 스케일이
바뀌지 않게 한다. beta=0이면 w==1이라 기존 무가중 MSE와 수학적으로 동일(sanity check).

Leakage 주의: 직전 I17_S3에서 SFS(198회 자동탐색)가 LOCV-15를 fitness로 써서 selection
bias를 일으킨 사건이 있었음. 이번엔 beta를 자동 탐색하지 않고, 사전에 지정한 소수 값
{0,1,2,3,5}만 표준 single-level LOCV-15로 전부 투명하게 보고한다(최고값만 골라 감추지
않음) — HPO/ablation류의 "약한" 편향 수준으로 취급, 대규모 자동탐색이 아님.

모델: FeatLSTM, I8 HPO-best 아키텍처/하이퍼파라미터 고정. Feature pool: 원본 19-dim
(16 raw + 3 meta) — I17의 확장/축소 pool은 사용하지 않음(I17은 보류 상태).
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
import torch.nn as nn
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, INPUT_DIM,
    preprocess, obs_mask, compute_sigma, add_noise, raw_to_delta_meta, build_raw_cases,
)
from _i8_hpo_runner import DeltaMetaRNNParam, _pad_seq_batch  # noqa: E402
from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions,
    locv_metrics_excluding_case1, inference_timer,
)

MODEL_TYPE = "FeatLSTM"
EPOCHS = 200
GRAD_CLIP = 1.0
SEEDS = [0, 1, 2, 3, 4]
BASELINE_I8_19DIM = 0.08794114775427342
BETAS = [0.0, 1.0, 2.0, 3.0, 5.0]   # 사전 지정(자동탐색 아님), leakage-care

BEST_PARAMS = dict(
    hidden_size=64, num_layers=4, dropout=0.19817977374853749, head_hidden=128,
    lr=0.003310704753633179, weight_decay=0.0005849744274292497, noise_alpha=0.2,
)
HARD_CASES = [1, 8, 11, 13]   # project_highwear_underprediction에서 반복 지목된 case


def make_weight(lengths: torch.Tensor, beta: float, T_max: int, device: torch.device) -> torch.Tensor:
    """[B, T_max] run-position 가중치. case별 tau=(t-1)/(T-1)에 exp(beta*tau), 평균 1로 정규화."""
    w = torch.zeros(len(lengths), T_max)
    for i, L in enumerate(lengths.tolist()):
        if L <= 1:
            tau = torch.zeros(L)
        else:
            tau = torch.linspace(0.0, 1.0, L)
        wi = torch.exp(beta * tau)
        wi = wi / wi.mean()
        w[i, :L] = wi
    return w.to(device)


def fit_predict(train_cases, test_case, sigma, beta: float, device, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(INPUT_DIM, MODEL_TYPE, int(BEST_PARAMS["hidden_size"]),
                              int(BEST_PARAMS["num_layers"]), float(BEST_PARAMS["dropout"]),
                              int(BEST_PARAMS["head_hidden"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(BEST_PARAMS["lr"]),
                           weight_decay=float(BEST_PARAMS["weight_decay"]))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        w = make_weight(lengths, beta, y.shape[1], device)

        opt.zero_grad()
        pred = model(x, lengths)
        loss = (w[mask] * (pred[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None), xt, lt, model


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I18" / "S1" / f"{ts}_exp_late_weighted_loss"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I18_S1: Run-Late Exponential Weighted Loss (FeatLSTM) ===")
    log(f"beta grid (사전 지정, 자동탐색 아님): {BETAS}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv")
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)
    log(f"Cases: {len(all_cases)}, input_dim={INPUT_DIM}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    noise_alpha = float(BEST_PARAMS["noise_alpha"])
    beta_results: dict[float, dict] = {}
    all_pred_rows: list[dict] = []
    t_total = time_mod.time()

    for beta in BETAS:
        t_beta = time_mod.time()
        pred_rows: list[dict] = []
        seed_rmses: list[float] = []
        for seed in SEEDS:
            fold_rmses = []
            for tc in CASE_SCOPE:
                if tc not in all_cases:
                    continue
                train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                sigma = compute_sigma(train, noise_alpha) if noise_alpha > 0 else None
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred, _, _, _ = fit_predict(train, all_cases[tc], sigma, beta, device, seed)
                runs = all_cases[tc]["runs"]
                collect(pred_rows, f"beta_{beta:g}", seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                omask = obs_mask(tc, runs)
                if omask.sum() == 0:
                    continue
                fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
            seed_rmses.append(seed_rmse)
        rmse_mean = float(np.mean(seed_rmses))
        rmse_std = float(np.std(seed_rmses))
        elapsed_beta = time_mod.time() - t_beta
        delta = rmse_mean - BASELINE_I8_19DIM
        log(f"  beta={beta:g}  RMSE={rmse_mean:.6f}±{rmse_std:.6f}  (Δ_I8={delta:+.6f})  [{elapsed_beta:.0f}s]")
        beta_results[beta] = {"rmse_mean": rmse_mean, "rmse_std": rmse_std, "seed_rmses": seed_rmses,
                              "delta_i8": delta}
        all_pred_rows.extend(pred_rows)

    total_elapsed = time_mod.time() - t_total
    log(f"\n=== Beta sensitivity (전부 투명 보고, 최고값만 골라 감추지 않음) ===")
    for beta in BETAS:
        r = beta_results[beta]
        log(f"  beta={beta:g}: RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  Δ_I8={r['delta_i8']:+.6f}")
    best_beta = min(BETAS, key=lambda b: beta_results[b]["rmse_mean"])
    log(f"\nBest beta (참고용, 이 값 자체를 '고른' 게 아니라 사전 그리드 중 최소): {best_beta:g} "
        f"RMSE={beta_results[best_beta]['rmse_mean']:.6f}  [total {total_elapsed:.0f}s]")

    pred_df = save_predictions(all_pred_rows, out / "metrics")
    plot_case_trajectories(pred_df, out / "figures",
                           title="I18_S1: Run-Late Exponential Weighted Loss VB Trajectory")

    # beta별 case-level 비교(hard cases 확대)
    metrics_by_beta = {}
    for beta in BETAS:
        sub = pred_df[pred_df["model"] == f"beta_{beta:g}"]
        m_all = locv_metrics_from_predictions(sub)
        m_no1 = locv_metrics_excluding_case1(sub)
        metrics_by_beta[beta] = {
            "rmse_mean_all15": float(m_all["rmse_mean"].iloc[0]),
            "r2_mean_all15": float(m_all["r2_mean"].iloc[0]),
            "rmse_mean_case1_excluded": float(m_no1["rmse_mean"].iloc[0]),
            "r2_mean_case1_excluded": float(m_no1["r2_mean"].iloc[0]),
        }
        log(f"  beta={beta:g}  Case1 제외(14-case): RMSE={metrics_by_beta[beta]['rmse_mean_case1_excluded']:.6f} "
            f"R2={metrics_by_beta[beta]['r2_mean_case1_excluded']:.3f}")

    # hard case별 beta=0 vs best_beta 오차 비교
    log(f"\n=== Hard case별 beta=0(baseline) vs beta={best_beta:g}(best) 오차 비교 ===")
    hard_case_compare = []
    for hc in HARD_CASES:
        for beta_tag, beta_val in [("baseline", 0.0), ("best", best_beta)]:
            sub = pred_df[(pred_df["model"] == f"beta_{beta_val:g}") & (pred_df["case"] == hc) & (pred_df["observed"])]
            if sub.empty:
                continue
            rmse_hc = float(np.sqrt(mean_squared_error(sub["vb_true"], sub["vb_pred"])))
            bias_hc = float((sub["vb_pred"] - sub["vb_true"]).mean())  # 음수=과소예측
            hard_case_compare.append({"case": hc, "beta_tag": beta_tag, "beta": beta_val,
                                      "rmse": rmse_hc, "mean_bias": bias_hc})
            log(f"  case{hc} beta={beta_val:g}({beta_tag}): RMSE={rmse_hc:.4f} mean_bias={bias_hc:+.4f}")

    # inference time (beta 무관, 아키텍처 동일하므로 1회만 측정)
    tc_ref = CASE_SCOPE[0]
    train_ref = {c: all_cases[c] for c in CASE_SCOPE if c != tc_ref}
    sigma_ref = compute_sigma(train_ref, noise_alpha)
    _, xt_ref, lt_ref, model_ref = fit_predict(train_ref, all_cases[tc_ref], sigma_ref, best_beta, device, 0, epochs=20)
    model_ref.eval()
    for _ in range(3):
        with torch.no_grad():
            model_ref(xt_ref, lt_ref)
    if device.type == "cuda":
        torch.cuda.synchronize()
    timing: dict = {}
    with inference_timer(timing, "inference_time_ms_total"):
        with torch.no_grad():
            for _ in range(20):
                model_ref(xt_ref, lt_ref)
        if device.type == "cuda":
            torch.cuda.synchronize()
    timing["inference_time_ms_per_call"] = timing["inference_time_ms_total"] / 20
    timing["inference_time_ms_per_run"] = timing["inference_time_ms_per_call"] / all_cases[tc_ref]["n_runs"]
    log(f"  Inference time: {timing['inference_time_ms_per_run']:.4f} ms/run")

    summary = {
        "experiment": "I18_S1_exp_late_weighted_loss",
        "model": MODEL_TYPE, "best_params": BEST_PARAMS,
        "beta_grid": BETAS, "beta_results": beta_results, "metrics_by_beta": metrics_by_beta,
        "best_beta": best_beta, "baseline_i8_19dim": BASELINE_I8_19DIM,
        "hard_case_compare": hard_case_compare, "hard_cases": HARD_CASES,
        "inference_time": timing, "total_elapsed_s": total_elapsed, "execution_dir": str(out),
        "leakage_note": "beta는 사전 지정 5개 값만 사용, 자동탐색/nested CV 아님 — 전체 값 투명 보고",
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
