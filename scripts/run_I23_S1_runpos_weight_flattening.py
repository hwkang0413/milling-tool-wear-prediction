#!/usr/bin/env python3
"""I23_S1: Run-Position Dependent Weight Flattening — 통계적 후처리 보정.

I22(causal GRU sequence 주입)는 NEGATIVE(경미)로 끝났음 — 게이트 구조를 바꿔도
가중치가 prior 근처에 정체되는 근본 병목은 그대로였음. 이번엔 게이트 구조 변경이나
재학습 없이, 이미 학습된 I16_S1 MLP 게이트의 출력 가중치를 **run 진행도(runpos)에
비례해 완만하게 uniform 쪽으로 당기는 후처리**를 적용한다.

동기(사용자 관찰): 현재 가중치 분포는 FeatLSTM/FeatGRU 두 모델에 강하게 쏠려 있고
(카이제곱형), run이 진행될수록(마모가 진행될수록, 모델 간 disagreement도 커지는
경향) 이 쏠림이 완화돼 다른 모델에도 조금씩 기회를 주고 싶다 — 단, 너무 강하게
uniform으로 만들면 오히려 성능 좋은 모델의 신뢰를 깎아먹으므로 flatten 강도(alpha_max)
는 작게(≤0.4) 유지한다.

수식:
    w'(t) = (1 - alpha(t)) * w_gate(t) + alpha(t) * uniform_16
    alpha(t) = alpha_max * runpos(t),   runpos(t) = (t-1)/(T_c-1) ∈ [0,1] (case별 정규화)

runpos=0(run1)에서는 alpha=0 → 원본 게이트 가중치 그대로. runpos=1(마지막 run)에서
alpha=alpha_max로 최대. 게이트 자체(prior=tau=0.007, I16_S1/S2에서 확정)는 재학습
없이 그대로 재사용 — flatten은 순수 추론 시점 후처리이므로 1회 게이트 학습으로
모든 alpha_max arm을 동시에 평가 가능(재탐색 비용 없음).

alpha_max 스윕 {0.0(baseline=I16_S1 재현), 0.1, 0.2, 0.3, 0.4}은 I16_S1의 prior tau
5-arm 스윕과 동일한 소규모 비교(자동탐색 아님, leakage-care).

성공기준: I16_S1(0.080965)/I20(0.080786, I16+PGA) 대비 개선.
"""
from __future__ import annotations

import json
import sys
import time as time_mod
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess  # noqa: E402
from _i16_pool_cache import load_pool_df, ALL_MODELS, N_BASE  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    compute_prior, build_cache, make_feature, train_gate, predict_gate,
)
from _artifacts import (  # noqa: E402
    plot_case_trajectories, locv_metrics_from_predictions, locv_metrics_excluding_case1,
    inference_timer,
)

SEEDS = [0, 1, 2, 3, 4]
TAU_BEST = 0.007                              # I16_S1/S2 확정 sweet spot
ALPHA_ARMS = [0.0, 0.1, 0.2, 0.3, 0.4]
I16_S1_RMSE = 0.080965
I20_RMSE = 0.080786
ORACLE_16 = 0.060474


def flatten_weights(w: np.ndarray, runpos: np.ndarray, alpha_max: float) -> np.ndarray:
    """w:(T,16), runpos:(T,) in [0,1] -> (1-alpha)*w + alpha*uniform, alpha=alpha_max*runpos."""
    n = w.shape[1]
    uniform = np.full(n, 1.0 / n)
    alpha = (alpha_max * runpos)[:, None]
    return (1.0 - alpha) * w + alpha * uniform[None, :]


def run_locv_with_weights(cache, vb_map, meta_map, runpos, prior: torch.Tensor, device):
    """게이트를 1회 학습하고, 매 test run의 원본 가중치 w_te와 base 예측 P_te를 그대로 보존."""
    per_fold: dict[tuple[int, int], dict] = {}
    for seed in SEEDS:
        for tc in CASE_SCOPE:
            if (seed, tc) not in cache:
                continue
            oof_train, test_pred = cache[(seed, tc)]
            common = set.intersection(*[set(oof_train[m].keys()) for m in ALL_MODELS])
            Xtr, Ptr, ytr = [], [], []
            for (c, r) in sorted(common):
                if (c, r) not in vb_map:
                    continue
                preds = np.array([oof_train[m][(c, r)] for m in ALL_MODELS], float)
                Xtr.append(make_feature(preds, runpos.get((c, r), 0.0), meta_map[c]))
                Ptr.append(preds); ytr.append(vb_map[(c, r)])
            if len(ytr) < 10:
                continue

            net, mu_x, sd_x = train_gate(np.array(Xtr), np.array(Ptr), np.array(ytr), prior, device, seed)

            test_runs = [r for r in test_pred[ALL_MODELS[0]] if all(r in test_pred[m] for m in ALL_MODELS)]
            Xte, Pte = [], []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in ALL_MODELS], float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(preds)
            if not Xte:
                continue

            w_te, _ = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            rp_te = np.array([runpos.get((tc, r), 0.0) for r in test_runs])
            per_fold[(seed, tc)] = {
                "runs": test_runs, "w": w_te, "P": np.array(Pte), "rp": rp_te,
                "y_true": np.array([vb_map[(tc, r)] for r in test_runs]),
            }
    return per_fold


def macro_rmse(rows: list[dict]) -> float:
    df = pd.DataFrame(rows)
    rs = [float(np.sqrt(mean_squared_error(g["vb_true"], g["vb_pred"])))
          for _, g in df[df["observed"]].groupby("case") if len(g)]
    return float(np.mean(rs)) if rs else float("nan")


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I23" / "S1" / f"{ts}_runpos_weight_flattening"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I23_S1: Run-Position Dependent Weight Flattening (post-hoc, no retraining) ===")
    log(f"tau={TAU_BEST}(fixed) | alpha_max arms={ALPHA_ARMS}")
    log(f"Reference: I16_S1={I16_S1_RMSE}, I20(I16+PGA)={I20_RMSE}, oracle_16={ORACLE_16}")

    pool_df = load_pool_df()
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
               for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    prior_np = compute_prior(TAU_BEST)
    prior_t = torch.tensor(prior_np, dtype=torch.float32)

    t0 = time_mod.time()
    timing_summary: dict = {}
    with inference_timer(timing_summary, "gate_train_and_infer_ms_total"):
        per_fold = run_locv_with_weights(cache, vb_map, meta_map, runpos, prior_t, device)
    log(f"게이트 학습 1회(5-seed x 15-fold) 완료: {time_mod.time()-t0:.0f}s — 이후 alpha arm들은 재학습 없이 재사용")

    results = {}
    all_pred_rows = []
    for alpha_max in ALPHA_ARMS:
        arm_name = f"flatten_a{alpha_max:.1f}"
        rows = []
        for (seed, tc), d in per_fold.items():
            w_flat = flatten_weights(d["w"], d["rp"], alpha_max)
            y_flat = (w_flat * d["P"]).sum(axis=1)
            for i, r in enumerate(d["runs"]):
                rows.append({"model": arm_name, "seed": seed, "case": tc, "run": r,
                            "vb_true": float(d["y_true"][i]), "vb_pred": float(y_flat[i]),
                            "observed": (tc, r) not in NON_OBSERVED_RUNS})
        seed_rmses = []
        for seed in SEEDS:
            seed_rows = [r for r in rows if r["seed"] == seed]
            seed_rmses.append(macro_rmse(seed_rows))
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta = mu - I16_S1_RMSE
        log(f"  [{arm_name}] RMSE={mu:.6f}±{sd:.6f}  Δ_I16_S1={delta:+.6f}")
        results[arm_name] = {"alpha_max": alpha_max, "rmse_mean": mu, "rmse_std": sd,
                             "seed_rmses": seed_rmses, "delta_i16_s1": delta}
        all_pred_rows.extend(rows)

    pred_df = pd.DataFrame(all_pred_rows)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:14s} alpha_max={r['alpha_max']:.1f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I16_S1={r['delta_i16_s1']:+.6f}{star}")
    log(f"\n  I16_S1(raw MLP, alpha=0 재현) = {I16_S1_RMSE:.6f}")
    log(f"  I20(I16+PGA)                 = {I20_RMSE:.6f}")
    log(f"  oracle-16(상한)               = {ORACLE_16:.6f}")

    metrics_all = locv_metrics_from_predictions(pred_df)
    metrics_no1 = locv_metrics_excluding_case1(pred_df)
    metrics_all.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    metrics_no1.to_csv(out / "metrics" / "locv_metrics_case1_excluded.csv", index=False)

    plot_case_trajectories(pred_df, out / "figures", title="I23_S1: Run-Position Weight Flattening (alpha arms)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    arms = list(results.keys())
    means = [results[a]["rmse_mean"] for a in arms]
    stds = [results[a]["rmse_std"] for a in arms]
    ax.bar(arms, means, yerr=stds, capsize=4, color="#4c72b0", alpha=0.85)
    ax.axhline(I16_S1_RMSE, color="red", ls="--", lw=1.3, label=f"I16_S1(raw) {I16_S1_RMSE:.6f}")
    ax.axhline(I20_RMSE, color="darkorange", ls="-.", lw=1.3, label=f"I20(I16+PGA) {I20_RMSE:.6f}")
    ax.axhline(ORACLE_16, color="green", ls=":", lw=1.3, label=f"oracle-16 {ORACLE_16:.6f}")
    ax.set_ylabel("RMSE"); ax.set_title("I23_S1: alpha_max arm comparison")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "arm_comparison.png", dpi=140, bbox_inches="tight")
    fig.savefig(out / "figures" / "arm_comparison.svg", bbox_inches="tight")
    plt.close(fig)

    # 최선 arm의 case별 delta (I16_S1 raw 대비)
    raw_rows = []
    for (seed, tc), d in per_fold.items():
        y_raw = (d["w"] * d["P"]).sum(axis=1)
        for i, r in enumerate(d["runs"]):
            raw_rows.append({"seed": seed, "case": tc, "run": r, "vb_true": float(d["y_true"][i]),
                            "vb_pred": float(y_raw[i]), "observed": (tc, r) not in NON_OBSERVED_RUNS})
    raw_df = pd.DataFrame(raw_rows)

    def per_case_rmse(df):
        obs = df[df["observed"]]
        out_d = {}
        for c, g in obs.groupby("case"):
            ps = g.groupby("seed").apply(lambda s: np.sqrt(mean_squared_error(s["vb_true"], s["vb_pred"])))
            out_d[c] = float(ps.mean())
        return out_d

    pc_raw = per_case_rmse(raw_df)
    pc_best = per_case_rmse(pred_df[pred_df["model"] == best_arm])
    case_compare = [{"case": c, "raw": pc_raw[c], "best_arm": pc_best.get(c, float("nan")),
                     "delta": pc_best.get(c, float("nan")) - pc_raw[c]} for c in sorted(pc_raw)]
    log(f"\n=== Case별 비교 (raw vs {best_arm}) ===")
    for cc in sorted(case_compare, key=lambda x: x["delta"]):
        log(f"  case={cc['case']:2d}  raw={cc['raw']:.4f}  {best_arm}={cc['best_arm']:.4f}  Δ={cc['delta']:+.4f}")

    summary = {
        "experiment": "I23_S1_runpos_weight_flattening",
        "tau": TAU_BEST, "alpha_arms": ALPHA_ARMS, "results": results, "best_arm": best_arm,
        "i16_s1_ref": I16_S1_RMSE, "i20_ref": I20_RMSE, "oracle_16": ORACLE_16,
        "case_compare_best_vs_raw": case_compare,
        "metrics_all": metrics_all.to_dict("records"),
        "metrics_case1_excluded": metrics_no1.to_dict("records"),
        "timing": timing_summary,
        "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
