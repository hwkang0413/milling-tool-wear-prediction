#!/usr/bin/env python3
"""I16_S2: (1) tau 미세 탐색(0.006~0.009)으로 성공기준(Δ<-0.003 vs I11) 돌파 여부 확인,
(2) I16_S1 최적 arm의 case5/11/13 악화 원인 진단(gate weight 분석).

I16_S1 결과: tau sweep이 tau=0.007 부근에서 비단조 최적(sweet spot). 이 스크립트는 그
주변을 더 촘촘히 탐색하고, best arm의 per-case gate weight를 저장해 어떤 모델에
과도/과소 의존하는지 case5/11/13에서 확인한다.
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
from _i16_pool_cache import load_pool_df, ALL_MODELS, N_BASE, FAMILY_RMSE  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    compute_prior, build_cache, train_gate, predict_gate, macro_rmse_df, make_feature,
    SEEDS, I11_RMSE,
)

FINE_TAUS = [0.0060, 0.0065, 0.0070, 0.0075, 0.0080, 0.0085, 0.0090]
DIAG_CASES = [5, 11, 13]


def run_locv_with_weights(cache, vb_map, meta_map, runpos, prior, device):
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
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
            w_te, y_te = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            for i, r in enumerate(test_runs):
                rec = {"seed": seed, "case": tc, "run": r, "observed": (tc, r) not in NON_OBSERVED_RUNS,
                      "y_true": vb_map[(tc, r)], "y_final": float(y_te[i])}
                for j, m in enumerate(ALL_MODELS):
                    rec[f"w_{m}"] = float(w_te[i][j])
                    rec[f"p_{m}"] = float(Pte[i][j])
                rows.append(rec)
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S2" / f"{ts}_finetau_and_diagnosis"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S2: Fine tau sweep + case5/11/13 진단 ===")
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

    # ── (1) Fine tau sweep ──────────────────────────────────────────────────────
    log("\n[1/2] Fine tau sweep")
    results = {}
    for tau in FINE_TAUS:
        prior_np = compute_prior(tau)
        prior = torch.tensor(prior_np, dtype=torch.float32)
        t0 = time_mod.time()
        seed_frames = run_locv_with_weights(cache, vb_map, meta_map, runpos, prior, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta = mu - I11_RMSE
        log(f"  tau={tau:.4f}  RMSE={mu:.6f}±{sd:.6f}  Δ_I11={delta:+.6f}  [{time_mod.time()-t0:.0f}s]")
        results[tau] = {"rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses, "delta_i11": delta,
                        "seed_frames": seed_frames}

    best_tau = min(results, key=lambda t: results[t]["rmse_mean"])
    best_rmse = results[best_tau]["rmse_mean"]
    log(f"\n  Best fine-sweep: tau={best_tau}  RMSE={best_rmse:.6f}  Δ_I11={results[best_tau]['delta_i11']:+.6f}")
    log(f"  성공기준(Δ<-0.003) {'충족' if results[best_tau]['delta_i11'] < -0.003 else '미충족'}")

    # ── Fig: fine tau curve ──────────────────────────────────────────────────────
    taus_sorted = sorted(results)
    means = [results[t]["rmse_mean"] for t in taus_sorted]
    stds = [results[t]["rmse_std"] for t in taus_sorted]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(taus_sorted, means, yerr=stds, marker="o", capsize=3, color="#4c72b0")
    ax.axhline(I11_RMSE, color="red", ls="--", lw=1.2, label=f"I11 {I11_RMSE:.6f}")
    ax.axhline(I11_RMSE - 0.003, color="orange", ls=":", lw=1.2, label=f"성공기준 {I11_RMSE-0.003:.6f}")
    ax.set_xlabel("tau"); ax.set_ylabel("RMSE"); ax.set_title("I16_S2: Fine tau sweep (0.006~0.009)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fine_tau_sweep.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ── (2) case5/11/13 진단 (best_tau arm) ────────────────────────────────────────
    log(f"\n[2/2] Case {DIAG_CASES} 진단 (best_tau={best_tau})")
    long = pd.concat(results[best_tau]["seed_frames"].values(), ignore_index=True)
    long_obs = long[long["observed"]]

    diag_rows = []
    for c in DIAG_CASES:
        sub = long_obs[long_obs["case"] == c]
        mean_w = {m: sub[f"w_{m}"].mean() for m in ALL_MODELS}
        top3 = sorted(mean_w.items(), key=lambda kv: -kv[1])[:3]
        # 이 case에서 개별 모델별 RMSE(오라클 관점) 계산
        indiv_rmse = {}
        for m in ALL_MODELS:
            r = np.sqrt(mean_squared_error(sub["y_true"], sub[f"p_{m}"]))
            indiv_rmse[m] = r
        best_indiv = min(indiv_rmse, key=indiv_rmse.get)
        gate_rmse = np.sqrt(mean_squared_error(sub["y_true"], sub["y_final"]))
        log(f"  case{c}: gate_RMSE={gate_rmse:.4f}  top3_weight={top3}  "
            f"best_individual={best_indiv}({indiv_rmse[best_indiv]:.4f})")
        diag_rows.append({"case": c, "gate_rmse": gate_rmse, "top3_weight": top3,
                          "best_individual": best_indiv, "best_individual_rmse": indiv_rmse[best_indiv],
                          "mean_weight": mean_w, "individual_rmse": indiv_rmse})

    (out / "logs" / "case_diagnosis.json").write_text(
        json.dumps(diag_rows, indent=2, default=str), encoding="utf-8")

    # Fig: weight bar per diagnosed case
    fig2, axes = plt.subplots(1, len(DIAG_CASES), figsize=(6 * len(DIAG_CASES), 4.5), squeeze=False)
    for i, c in enumerate(DIAG_CASES):
        ax = axes[0][i]
        row = diag_rows[i]
        ws = [row["mean_weight"][m] for m in ALL_MODELS]
        colors = ["red" if m == row["best_individual"] else "#4c72b0" for m in ALL_MODELS]
        ax.bar(range(N_BASE), ws, color=colors, alpha=0.85)
        ax.set_xticks(range(N_BASE)); ax.set_xticklabels(ALL_MODELS, rotation=60, ha="right", fontsize=7)
        ax.set_title(f"Case {c}: mean gate weight\n(red=best individual model)")
        ax.set_ylabel("mean weight")
    fig2.tight_layout()
    fig2.savefig(out / "figures" / "case_diagnosis_weights.png", dpi=140, bbox_inches="tight")
    plt.close(fig2)

    summary = {
        "experiment": "I16_S2_finetau_and_diagnosis",
        "fine_tau_results": {str(t): {k: v for k, v in r.items() if k != "seed_frames"}
                             for t, r in results.items()},
        "best_tau": best_tau, "best_rmse": best_rmse, "delta_i11": results[best_tau]["delta_i11"],
        "i16_s1_best_rmse": 0.080965, "i11_ref": I11_RMSE,
        "case_diagnosis": diag_rows,
        "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
