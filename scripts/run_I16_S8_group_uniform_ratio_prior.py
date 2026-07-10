#!/usr/bin/env python3
"""I16_S8: Group-Uniform Ratio Prior — RS/RI 그룹 정체성만으로 prior를 구성하는 ablation.

I16_S1~S7의 prior=softmax(-RMSE/tau)는 개별 모델 RMSE를 정교하게 반영하는 성능비례
공식이었다. 이번 실험은 그 반대 극단을 시험한다: 개별 모델 성능은 완전히 무시하고,
**RS(run-sequential: FeatLSTM/FeatGRU/FeatTCN) 그룹과 RI(run-independent: 나머지
10종) 그룹 정체성만으로** prior를 구성 — 그룹 내부는 uniform, 그룹 간 비율(ratio_rs)만
스윕한다.

    prior_i = ratio_rs / |RS|   (i가 RS 그룹)
            = (1-ratio_rs) / |RI|  (i가 RI 그룹)

ratio_rs 스윕 {0.9, 0.8, ..., 0.1}(9-arm, 사용자 지정). I16 tau 5-arm sweep/I23
alpha_max 5-arm sweep과 동일한 성격의 소규모 수동 그리드(자동탐색 아님) — 동일 기준으로
논문에 **전체 sweep 곡선을 그대로 제시**(cherry-pick 금지, 2026-07-09 사용자 확인).

Pool/게이트 구조/학습은 I16_S7과 완전히 동일(13-model, Repr* 제외, leakage-free —
A9(b) 준수: RS 3종은 I14_S5 MonoReg-only **train-only** 버전만 사용, I15_S5 test-case는
쓰지 않음). A9(a)는 이 실험 자체가 runpos를 prior/게이트 입력으로 쓰지 않으므로 무관.

질문: "개별 모델 RMSE를 정교하게 반영하지 않고 그룹 정체성만으로도 앙상블 이득 대부분을
얻을 수 있는가?" — I16_S7(prior_A_sharp, τ=0.01)에 대한 ablation으로 프레이밍한다.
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402
import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
import run_I16_S1_full_pool_gating as gate_mod  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    GATE_CFG, LAMBDA_KL, SEEDS, I11_RMSE,
    make_feature, train_gate, predict_gate, build_cache, run_locv, macro_rmse_df,
)

gate_mod.ALL_MODELS = pool.ALL_MODELS
gate_mod.N_BASE = pool.N_BASE

RS_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN"]
RI_MODELS = [m for m in pool.ALL_MODELS if m not in RS_MODELS]
RATIO_ARMS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]   # ratio_rs (그룹 전체 비중)
I16_S7_RMSE = 0.085027   # prior_A_sharp(tau=0.01), 현 공식 I16


def compute_prior_group_uniform(ratio_rs: float) -> np.ndarray:
    w = np.zeros(pool.N_BASE)
    for i, m in enumerate(pool.ALL_MODELS):
        w[i] = ratio_rs / len(RS_MODELS) if m in RS_MODELS else (1.0 - ratio_rs) / len(RI_MODELS)
    return w


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S8" / f"{ts}_group_uniform_ratio_prior"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S8: Group-Uniform Ratio Prior (RS vs RI, ratio_rs sweep) ===")
    log(f"RS_MODELS({len(RS_MODELS)}): {RS_MODELS}")
    log(f"RI_MODELS({len(RI_MODELS)}): {RI_MODELS}")
    log(f"lambda_kl={LAMBDA_KL}  I11={I11_RMSE}  I16_S7(prior_A_sharp)={I16_S7_RMSE}")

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
        rs_runs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs_runs):
            runpos[(c, r)] = i / (len(rs_runs) - 1) if len(rs_runs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for ratio_rs in RATIO_ARMS:
        arm_name = f"rs{ratio_rs:.1f}_ri{1-ratio_rs:.1f}"
        prior_np = compute_prior_group_uniform(ratio_rs)
        log(f"\n[{arm_name}] prior={dict(zip(pool.ALL_MODELS, prior_np.round(4)))}")
        prior = torch.tensor(prior_np, dtype=torch.float32)
        t0 = time_mod.time()
        seed_frames = run_locv(cache, vb_map, meta_map, runpos, prior, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta_i11 = mu - I11_RMSE
        delta_s7 = mu - I16_S7_RMSE
        log(f"  RMSE = {mu:.6f} ± {sd:.6f}  (Δ_I11={delta_i11:+.6f}, Δ_I16_S7={delta_s7:+.6f})  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"ratio_rs": ratio_rs, "prior": prior_np.tolist(), "rmse_mean": mu,
                             "rmse_std": sd, "seed_rmses": seed_rmses,
                             "delta_i11": delta_i11, "delta_i16_s7": delta_s7}

        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = arm_name
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY (전체 sweep, cherry-pick 금지 — 곡선 전체를 논문에 제시) ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:16s} ratio_rs={r['ratio_rs']:.1f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I11={r['delta_i11']:+.6f}  Δ_I16_S7={r['delta_i16_s7']:+.6f}{star}")
    log(f"\n  I11(전체 공식 best)              = {I11_RMSE:.6f}")
    log(f"  I16_S7(prior_A_sharp, 성능비례)   = {I16_S7_RMSE:.6f}")

    plot_case_trajectories(pred_df, out / "figures",
                           title="I16_S8: Group-Uniform Ratio Prior (RS vs RI sweep)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ratios = [results[a]["ratio_rs"] for a in results]
    means = [results[a]["rmse_mean"] for a in results]
    stds = [results[a]["rmse_std"] for a in results]
    ax.errorbar(ratios, means, yerr=stds, marker="o", capsize=4, color="#4c72b0", lw=1.6)
    ax.axhline(I16_S7_RMSE, color="red", ls="--", lw=1.3, label=f"I16_S7(prior_A_sharp) {I16_S7_RMSE:.6f}")
    ax.axhline(I11_RMSE, color="darkorange", ls="-.", lw=1.3, label=f"I11 {I11_RMSE:.6f}")
    ax.set_xlabel("ratio_rs (RS group total weight)"); ax.set_ylabel("RMSE")
    ax.set_title("I16_S8: RMSE vs RS/RI group-uniform ratio")
    ax.invert_xaxis()
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "ratio_sweep.png", dpi=140, bbox_inches="tight")
    fig.savefig(out / "figures" / "ratio_sweep.svg", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "experiment": "I16_S8_group_uniform_ratio_prior",
        "rs_models": RS_MODELS, "ri_models": RI_MODELS, "lambda_kl": LAMBDA_KL,
        "ratio_arms": RATIO_ARMS,
        "results": results, "best_arm": best_arm,
        "i11_ref": I11_RMSE, "i16_s7_ref": I16_S7_RMSE,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
