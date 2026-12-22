#!/usr/bin/env python3
"""I7_S1: Asymmetric Loss for High-Wear Underprediction (FeatLSTM, NoiseAug a15).

진단(I6 후속): base 예측의 약점은 고마모(후반 run) **과소예측**.
  - VB 0.45+ 구간 signed error(pred-true) = -0.025, |e|=0.087 (최대), 훈련 샘플 최소
  - Case 8/9/4/5 후반 signed error 모두 음수(과소예측)
  - 원인: 고마모 과소대표 → 회귀가 극단을 평균으로 끌어당김 → 가속 마모 추적 실패

해법: 과소예측(pred<true)에 β배 페널티를 주는 비대칭 가중 MSE.
  loss = mean( w·e² ),  e = pred - true (정규화 VB 공간),  w = β if e<0 else 1.0
  β>1 → 예측을 위로 밀어 고마모 과소예측 완화.

설계:
  - FeatLSTM + NoiseAug α=0.15 파이프라인을 I5_S1 모듈에서 그대로 import (재현 보장)
  - 변경점은 손실함수 단 하나. 그 외(DeltaMetaRNN, per-epoch noise, VB 정규화, raw→delta+meta) 동일
  - β arms: {1.0(=MSE baseline), 1.5, 2.0, 3.0, 5.0}.  β=1.0은 I5 FeatLSTM a15(≈0.0884) 재현
  - LOCV-15, 5-seed, observed-VB-only RMSE

참고선:
  I5 FeatLSTM a15 (MSE)  : 0.088379
  I6_S1 prior_A (ensemble): 0.084386
  SOTA                    : 0.0783

Output: experiments/executions/I7/S1/{timestamp}_asymmetric_loss/
"""
from __future__ import annotations

import importlib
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
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# I5_S1 파이프라인 재사용 (모듈 import — main()은 __main__ 가드라 실행 안 됨)
i5 = importlib.import_module("run_I5_S1_noise_aug_all_b1")
from _artifacts import (collect, save_predictions, plot_case_trajectories,  # noqa: E402
                        locv_metrics_from_predictions)

# ── constants (I5에서 승계) ───────────────────────────────────────────────────
CASE_SCOPE        = i5.CASE_SCOPE
SEEDS             = i5.SEEDS
NON_OBSERVED_RUNS = i5.NON_OBSERVED_RUNS
SENSORS           = i5.SENSORS
INPUT_DIM         = i5.INPUT_DIM
RNN_CFG           = i5.RNN_CFG

ALPHA      = 0.15                       # NoiseAug a15 고정
BETA_ARMS  = [1.0, 1.5, 2.0, 3.0, 5.0]  # 과소예측 페널티 비율 (1.0=MSE baseline)
HIGH_WEAR_CASES = [4, 5, 8, 9]          # 진단된 고마모 과소예측 케이스 (Case1=데이터한계 제외, 12=별도)
VB_HIGH    = 0.45                       # 고마모 임계
REF = {"I5_FeatLSTM_a15_MSE": 0.088379, "I6_S1_prior_A": 0.084386, "SOTA": 0.0783}


# ── 비대칭 손실 FeatLSTM (i5.fit_predict_rnn에서 loss만 교체) ─────────────────
def fit_predict_rnn_asym(train_cases: dict, test_case: dict, sigma: np.ndarray,
                         device: torch.device, seed: int, epochs: int,
                         beta: float) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = i5.DeltaMetaRNN(INPUT_DIM, "FeatLSTM").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw  = i5.add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(i5.raw_to_delta_meta(raw, info["meta"]))
        x, lengths = i5._pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        e = model(x, lengths)[mask] - y[mask]            # pred - true (정규화)
        # 과소예측(e<0)에 β배 가중
        w = torch.where(e < 0, torch.as_tensor(beta, device=device, dtype=e.dtype),
                        torch.ones_like(e))
        loss = (w * e ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = i5.raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


# ── LOCV per β arm ────────────────────────────────────────────────────────────
def run_beta_arm(cases: dict, beta: float, seed: int, collector: list,
                 device: torch.device, epochs: int) -> float:
    rng_unused = np.random.default_rng(seed)  # noqa: F841 (compute_sigma는 train만 사용)
    key = f"FeatLSTM::asym_b{beta}"
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in CASE_SCOPE if c != tc and c in cases}
        sigma = i5.compute_sigma(train, ALPHA)
        test_case = cases[tc]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = fit_predict_rnn_asym(train, test_case, sigma, device, seed, epochs, beta)
        runs = test_case["runs"]
        collect(collector, key, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = i5.obs_mask(tc, runs)
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ── 진단: signed error / 고마모 ───────────────────────────────────────────────
def diagnose(pred_df: pd.DataFrame) -> dict:
    """β arm별 고마모 과소예측 진단."""
    d = pred_df[pred_df["observed"]].copy()
    g = (d.groupby(["model", "case", "run"], as_index=False)
           .agg(vb_true=("vb_true", "mean"), vb_pred=("vb_pred", "mean")))
    g["signed"] = g["vb_pred"] - g["vb_true"]
    out = {}
    for m in sorted(g["model"].unique()):
        sub = g[g["model"] == m]
        hi  = sub[sub["vb_true"] >= VB_HIGH]
        # 고마모 케이스 평균 RMSE
        hw_rmse = []
        for c in HIGH_WEAR_CASES:
            cc = sub[sub["case"] == c]
            if len(cc):
                hw_rmse.append(float(np.sqrt((cc["signed"] ** 2).mean())))
        out[m] = {
            "vb_high_signed_mean": float(hi["signed"].mean()) if len(hi) else float("nan"),
            "vb_high_abserr_mean": float(hi["signed"].abs().mean()) if len(hi) else float("nan"),
            "vb_high_n": int(len(hi)),
            "highwear_case_rmse": float(np.mean(hw_rmse)) if hw_rmse else float("nan"),
        }
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds   = [0] if args.smoke else SEEDS
    betas   = [1.0, 3.0] if args.smoke else BETA_ARMS
    epochs  = 3 if args.smoke else RNN_CFG["epochs"]
    scope   = [1, 4, 8, 9] if args.smoke else CASE_SCOPE
    tag     = "smoke_asym" if args.smoke else "asymmetric_loss"

    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/I7/S1" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I7_S1: Asymmetric Loss (under-prediction penalty) — FeatLSTM NoiseAug a15 ===")
    log(f"β arms: {betas}  | seeds: {seeds} | epochs: {epochs} | α=NoiseAug {ALPHA}")
    log(f"high-wear cases: {HIGH_WEAR_CASES} | VB_HIGH={VB_HIGH}")
    for k, v in REF.items():
        log(f"  REF {k:<22}: {v:.6f}")

    log("\n[1/3] Loading data & building raw cases (I5 pipeline)...")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(scope)].copy()
    signal_df  = signal_df[signal_df["case"].isin(scope)].copy()
    proc_clean = i5.preprocess(process_df)
    cases = i5.build_raw_cases(signal_df, proc_clean)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  Cases: {len(cases)} | Device: {device} | INPUT_DIM={INPUT_DIM}")

    log("\n[2/3] Running β arms (5-seed LOCV)...")
    t0 = time_mod.time()
    pred_rows: list[dict] = []
    arm_results: dict = {}
    for beta in betas:
        seed_rmses = []
        for seed in seeds:
            r = run_beta_arm(cases, beta, seed, pred_rows, device, epochs)
            seed_rmses.append(r)
            log(f"    β={beta} seed={seed}: macro-RMSE={r:.6f}")
        arm_results[f"asym_b{beta}"] = {
            "beta": beta,
            "rmse_mean": float(np.nanmean(seed_rmses)),
            "rmse_std": float(np.nanstd(seed_rmses)),
            "seed_rmses": seed_rmses,
        }
        m = arm_results[f"asym_b{beta}"]
        log(f"  [β={beta}] RMSE={m['rmse_mean']:.6f} ±{m['rmse_std']:.6f}"
            f"  Δ_MSE={m['rmse_mean']-REF['I5_FeatLSTM_a15_MSE']:+.6f}")

    elapsed = time_mod.time() - t0
    best_arm = min(arm_results, key=lambda k: arm_results[k]["rmse_mean"])

    # ── metrics + diagnostics ──────────────────────────────────────────────────
    pred_df = save_predictions(pred_rows, out / "metrics")
    met_df  = locv_metrics_from_predictions(pred_df)
    met_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    diag = diagnose(pred_df)

    log(f"\n[3/3] Summary (elapsed={elapsed:.1f}s)  best={best_arm}")
    log(f"\n  {'arm':<14} {'RMSE':>10} {'±std':>9} {'Δ_MSE':>10} "
        f"{'HW-RMSE':>9} {'VB0.45+signed':>14} {'VB0.45+|e|':>11}")
    base_key = "FeatLSTM::asym_b1.0"
    for n, r in arm_results.items():
        mk = f"FeatLSTM::asym_b{r['beta']}"
        dg = diag.get(mk, {})
        tag_b = " ←best" if n == best_arm else ""
        log(f"  {n:<14} {r['rmse_mean']:>10.6f} {r['rmse_std']:>9.6f}"
            f" {r['rmse_mean']-REF['I5_FeatLSTM_a15_MSE']:>+10.6f}"
            f" {dg.get('highwear_case_rmse', float('nan')):>9.4f}"
            f" {dg.get('vb_high_signed_mean', float('nan')):>+14.4f}"
            f" {dg.get('vb_high_abserr_mean', float('nan')):>11.4f}{tag_b}")

    # ── figures ────────────────────────────────────────────────────────────────
    # (1) arm comparison: overall + high-wear-case RMSE + VB0.45+ |e|
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("I7_S1: Asymmetric Loss (under-prediction penalty β) — FeatLSTM a15",
                 fontsize=12, fontweight="bold")
    names = list(arm_results.keys())
    means = [arm_results[n]["rmse_mean"] for n in names]
    stds  = [arm_results[n]["rmse_std"]  for n in names]
    hw    = [diag[f"FeatLSTM::asym_b{arm_results[n]['beta']}"]["highwear_case_rmse"] for n in names]
    colors = ["#27AE60" if n == best_arm else "#4C9BE8" for n in names]
    ax = axes[0]
    ax.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor="black")
    for k in ["I5_FeatLSTM_a15_MSE", "I6_S1_prior_A", "SOTA"]:
        ax.axhline(REF[k], ls="--", lw=1.2, label=f"{k}: {REF[k]:.5f}")
    for i, (mn, sd) in enumerate(zip(means, stds)):
        ax.text(i, mn + sd + 2e-4, f"{mn:.5f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Overall RMSE (LOCV-15, observed-VB)")
    ax.set_title("Overall RMSE by β"); ax.legend(fontsize=8)
    ax.set_ylim(min(means + [REF["SOTA"]]) * 0.985, max(means) * 1.02)
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    ax2 = axes[1]
    sgn = [diag[f"FeatLSTM::asym_b{arm_results[n]['beta']}"]["vb_high_signed_mean"] for n in names]
    ax2.bar(names, hw, color="#E8843C", alpha=0.8, edgecolor="black", label="high-wear-case RMSE")
    ax2b = ax2.twinx()
    ax2b.plot(names, sgn, "o-", color="purple", lw=2, label="VB≥0.45 signed err")
    ax2b.axhline(0, ls=":", color="purple", alpha=0.5)
    ax2.set_ylabel("High-wear-case RMSE (4/5/8/9)", color="#E8843C")
    ax2b.set_ylabel("VB≥0.45 signed error (→0 good)", color="purple")
    ax2.set_title("High-wear diagnostics"); ax2.grid(True, axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / "figures" / "arm_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # (2) per-case VB trajectory: baseline(β=1) vs best β
    best_beta = arm_results[best_arm]["beta"]
    show = pred_df[pred_df["model"].isin([base_key, f"FeatLSTM::asym_b{best_beta}"])].copy()
    plot_case_trajectories(
        show, out / "figures",
        title=f"I7_S1 VB trajectory: MSE(β=1) vs Asymmetric(β={best_beta})",
        models=[base_key, f"FeatLSTM::asym_b{best_beta}"])

    # ── save summary ───────────────────────────────────────────────────────────
    summary = {
        "experiment": "I7_S1", "model": "FeatLSTM", "noise_alpha": ALPHA,
        "loss": "asymmetric weighted MSE, w=β if (pred-true)<0 else 1",
        "beta_arms": betas, "high_wear_cases": HIGH_WEAR_CASES, "vb_high": VB_HIGH,
        "arm_results": arm_results, "diagnostics": diag,
        "best_arm": best_arm, "best_beta": best_beta,
        "ref": REF, "elapsed_s": round(elapsed, 1),
    }
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone → {out}")


if __name__ == "__main__":
    main()
