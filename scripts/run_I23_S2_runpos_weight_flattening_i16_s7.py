#!/usr/bin/env python3
"""I23_S2: Run-Position Dependent Weight Flattening — I16_S7(leakage-free, 13-model
pool, 현재 공식 I16) 게이트 출력에 재적용.

I23_S1은 I16_S1(구 4-stat, 16-model, test-case RS, tau=0.007) 게이트 출력에
적용했음(0.080965->0.080857, alpha_max=0.1 최선). I16이 2026-07-08 leakage-free
13-model pool로 재정의되면서(S7, best arm=prior_A_sharp/tau=0.01, RMSE=0.085027)
I23도 이 새 pool/tau 기준으로 재실행이 필요하다는 것이 ledger에 명시돼 있었음 —
이번이 그 재실행.

메커니즘은 I23_S1과 완전히 동일(w'(t) = (1-alpha(t))*w_gate(t) + alpha(t)*uniform,
alpha(t) = alpha_max*runpos(t)). 게이트 구조·prior 공식은 그대로, ALL_MODELS/N_BASE만
13-model leakage-free pool(_i16_pool_cache_leakagefree_3stat)로 교체하고 tau를
I16_S7 확정 sweet spot(0.01)으로 갱신. 게이트는 1회만 학습, alpha_max arm들은
재학습 없이 재사용.

alpha_max 스윕 {0.0(baseline=I16_S7 재현), 0.1, 0.2, 0.3, 0.4}은 I23_S1과 동일.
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

from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
import run_I16_S1_full_pool_gating as gate_mod  # noqa: E402
import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    build_cache, make_feature, train_gate, predict_gate,
)
from _artifacts import (  # noqa: E402
    plot_case_trajectories, locv_metrics_from_predictions, locv_metrics_excluding_case1,
    inference_timer,
)

# build_cache/train_gate/predict_gate resolve ALL_MODELS/N_BASE from run_I16_S1's
# own module namespace (late-binding free variables) — monkeypatch to 13-model pool
# (same approach as run_I16_S7_full_pool_gating_leakagefree_13model.py).
gate_mod.ALL_MODELS = pool.ALL_MODELS
gate_mod.N_BASE = pool.N_BASE

SEEDS = [0, 1, 2, 3, 4]
TAU_BEST = 0.01                                # I16_S7 확정 sweet spot(prior_A_sharp)
ALPHA_ARMS = [0.0, 0.1, 0.2, 0.3, 0.4]
I16_S7_RMSE = 0.085027
I11_RMSE = 0.083059
ORACLE_16 = 0.060474                           # 참고용(구 16-model pool 기준, 13-model 재계산 안 됨)


def compute_prior_leakagefree(tau: float) -> np.ndarray:
    rmse = np.array([pool.FAMILY_RMSE[m] for m in pool.ALL_MODELS])
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def flatten_weights(w: np.ndarray, runpos: np.ndarray, alpha_max: float) -> np.ndarray:
    """w:(T,13), runpos:(T,) in [0,1] -> (1-alpha)*w + alpha*uniform, alpha=alpha_max*runpos."""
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
            common = set.intersection(*[set(oof_train[m].keys()) for m in pool.ALL_MODELS])
            Xtr, Ptr, ytr = [], [], []
            for (c, r) in sorted(common):
                if (c, r) not in vb_map:
                    continue
                preds = np.array([oof_train[m][(c, r)] for m in pool.ALL_MODELS], float)
                Xtr.append(make_feature(preds, runpos.get((c, r), 0.0), meta_map[c]))
                Ptr.append(preds); ytr.append(vb_map[(c, r)])
            if len(ytr) < 10:
                continue

            net, mu_x, sd_x = train_gate(np.array(Xtr), np.array(Ptr), np.array(ytr), prior, device, seed)

            test_runs = [r for r in test_pred[pool.ALL_MODELS[0]] if all(r in test_pred[m] for m in pool.ALL_MODELS)]
            Xte, Pte = [], []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in pool.ALL_MODELS], float)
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
    out = ROOT / "experiments" / "executions" / "class_I" / "I23" / "S2" / f"{ts}_runpos_weight_flattening_i16_s7"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I23_S2: Run-Position Dependent Weight Flattening on I16_S7 (13-model, leakage-free) ===")
    log(f"tau={TAU_BEST}(fixed, I16_S7 sweet spot) | alpha_max arms={ALPHA_ARMS}")
    log(f"Reference: I16_S7={I16_S7_RMSE}, I11={I11_RMSE}, oracle_16(구 pool, 참고용)={ORACLE_16}")
    log(f"ALL_MODELS ({pool.N_BASE}): {pool.ALL_MODELS}")

    pool_df = pool.load_pool_df()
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

    prior_np = compute_prior_leakagefree(TAU_BEST)
    prior_t = torch.tensor(prior_np, dtype=torch.float32)
    log(f"prior={dict(zip(pool.ALL_MODELS, prior_np.round(3)))}")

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
        delta = mu - I16_S7_RMSE
        log(f"  [{arm_name}] RMSE={mu:.6f}±{sd:.6f}  Δ_I16_S7={delta:+.6f}")
        results[arm_name] = {"alpha_max": alpha_max, "rmse_mean": mu, "rmse_std": sd,
                             "seed_rmses": seed_rmses, "delta_i16_s7": delta}
        all_pred_rows.extend(rows)

    pred_df = pd.DataFrame(all_pred_rows)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:14s} alpha_max={r['alpha_max']:.1f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I16_S7={r['delta_i16_s7']:+.6f}{star}")
    log(f"\n  I16_S7(raw MLP, alpha=0 재현) = {I16_S7_RMSE:.6f}")
    log(f"  I11(전체 공식 best)           = {I11_RMSE:.6f}")

    metrics_all = locv_metrics_from_predictions(pred_df)
    metrics_no1 = locv_metrics_excluding_case1(pred_df)
    metrics_all.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    metrics_no1.to_csv(out / "metrics" / "locv_metrics_case1_excluded.csv", index=False)

    plot_case_trajectories(pred_df, out / "figures", title="I23_S2: Run-Position Weight Flattening on I16_S7 (alpha arms)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    arms = list(results.keys())
    means = [results[a]["rmse_mean"] for a in arms]
    stds = [results[a]["rmse_std"] for a in arms]
    ax.bar(arms, means, yerr=stds, capsize=4, color="#4c72b0", alpha=0.85)
    ax.axhline(I16_S7_RMSE, color="red", ls="--", lw=1.3, label=f"I16_S7(raw) {I16_S7_RMSE:.6f}")
    ax.axhline(I11_RMSE, color="darkorange", ls="-.", lw=1.3, label=f"I11 {I11_RMSE:.6f}")
    ax.set_ylabel("RMSE"); ax.set_title("I23_S2: alpha_max arm comparison (I16_S7 base)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "arm_comparison.png", dpi=140, bbox_inches="tight")
    fig.savefig(out / "figures" / "arm_comparison.svg", bbox_inches="tight")
    plt.close(fig)

    # 최선 arm의 case별 delta (I16_S7 raw 대비)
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
        "experiment": "I23_S2_runpos_weight_flattening_i16_s7",
        "tau": TAU_BEST, "alpha_arms": ALPHA_ARMS, "results": results, "best_arm": best_arm,
        "all_models": pool.ALL_MODELS, "n_base": pool.N_BASE,
        "i16_s7_ref": I16_S7_RMSE, "i11_ref": I11_RMSE,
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
