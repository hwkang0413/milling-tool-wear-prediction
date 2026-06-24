#!/usr/bin/env python3
"""B5_S5: Gating Meta-Learner with FeatLSTM KL Prior.

B5_S2(GatingNet) 한계: per-run 노이즈 과적합 → static E1보다 열위.
FeatLSTM 우선 KL prior를 추가해 정규화.

  Loss = MSE + λ_kl · KL(w ‖ prior)
  prior = [FeatLSTM=0.5, FeatGRU=0.125, XGBoost=0.125, RF=0.125, SVR=0.125]

arm 4종:
  bias_init  : GatingNet 마지막 Linear bias를 prior로 초기화, λ_kl=0 (warm start)
  kl_0.01    : MSE + 0.01·KL
  kl_0.1     : MSE + 0.1·KL
  kl_1.0     : MSE + 1.0·KL (strong prior → near-static)

통제변수 전부 S2와 동일(base·sensor·loss·LOCV). S2 OOF 기계 재사용.
참고선: E1 static-seq 0.090741, S2 GatingNet 0.094747.

Output: experiments/executions/B5/S5/{timestamp}_gating_with_lstm_prior/
"""
from __future__ import annotations

import json
import math
import pickle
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
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_B6_S1_inverse_disagreement_sequence_weighted_ensemble as s1  # noqa: E402

CACHE_PATH = ROOT / "experiments/executions/B5/.cache/base_pred_cache.pkl"

CASE_SCOPE        = s1.CASE_SCOPE
SENSORS           = s1.SENSORS
ALL_MODELS        = s1.ALL_MODELS          # [FeatGRU, FeatLSTM, XGBoost, RandomForest, SVR]
META_FEATURES     = s1.META_FEATURES
MASK_ALL          = s1.MASK_ALL
NON_OBSERVED_RUNS = s1.NON_OBSERVED_RUNS
SEEDS             = s1.SEEDS
N_BASE            = len(ALL_MODELS)        # 5

LSTM_IDX  = ALL_MODELS.index("FeatLSTM")  # index of FeatLSTM in ALL_MODELS
TARGET_W  = 0.5                            # FeatLSTM prior weight (a priori)
GATE_CFG  = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)

# λ_kl 실험 arm 정의
ARMS = {
    "bias_init": 0.0,   # prior bias init, no KL loss
    "kl_0.01":   0.01,
    "kl_0.1":    0.1,
    "kl_1.0":    1.0,
}

# 참고 baseline
REF = {"E1_static(S1)": 0.090741, "GatingNet_S2": 0.094747}


# ── Model ──────────────────────────────────────────────────────────────────
class GatingNet(nn.Module):
    def __init__(self, in_dim: int, n_base: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_base),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(feat), dim=-1)


def make_prior(n_base: int, target_idx: int, target_w: float) -> torch.Tensor:
    """FeatLSTM = target_w, 나머지 균등 분배."""
    p = torch.full((n_base,), (1.0 - target_w) / (n_base - 1))
    p[target_idx] = target_w
    return p


def init_bias_to_prior(net: GatingNet, n_base: int, target_idx: int, target_w: float) -> None:
    """마지막 Linear bias를 prior에 맞게 설정 (weight=0 → 순수 bias 출발)."""
    # softmax(b)[target_idx] = target_w
    # → b[target_idx] = log(target_w * (n_base-1) / (1-target_w))
    b_lstm = math.log(target_w * (n_base - 1) / (1.0 - target_w))
    bias = torch.zeros(n_base)
    bias[target_idx] = b_lstm
    net.net[-1].bias.data.copy_(bias)
    nn.init.zeros_(net.net[-1].weight)


def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    D = float(np.std(preds))
    return np.concatenate([preds, [D, runpos], meta]).astype(np.float64)


# ── Training ───────────────────────────────────────────────────────────────
def train_gate(X, P, y, device, seed, lambda_kl: float, use_bias_init: bool):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd

    net = GatingNet(X.shape[1], N_BASE, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    if use_bias_init:
        init_bias_to_prior(net, N_BASE, LSTM_IDX, TARGET_W)

    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                           weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])

    xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt = torch.tensor(P, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)

    prior = make_prior(N_BASE, LSTM_IDX, TARGET_W).to(device)       # [n_base]
    log_prior = torch.log(prior + 1e-8).unsqueeze(0)                # [1, n_base]

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        w = net(xt)                                                  # [N, n_base]
        y_hat = (w * pt).sum(dim=1)
        mse = ((y_hat - yt) ** 2).mean()

        if lambda_kl > 0:
            # KL(w ‖ prior) = sum(w * log(w/prior))
            # F.kl_div(log_prior, w) = sum(w*(log(w) - log_prior)) / N = KL(w‖prior)/N
            kl = F.kl_div(log_prior.expand_as(w),
                           w.clamp(min=1e-8),
                           reduction="batchmean")
            loss = mse + lambda_kl * kl
        else:
            loss = mse

        loss.backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_gate(net, mu, sd, X, P, device):
    net.eval()
    with torch.no_grad():
        Xs = (X - mu) / sd
        w = net(torch.tensor(Xs, dtype=torch.float32, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


# ── Base prediction cache (arm 공통, 한 번만 계산) ──────────────────────────
def build_base_cache(seq_cases, seq_input_dim, ml_feat_dfs, vb_map, meta_map,
                     runpos, device, seeds, log_fn):
    """seed × fold별 (oof_train, test_pred) 캐시. arm 루프 밖에서 한 번만 호출."""
    cache: dict[tuple[int, int], tuple] = {}   # (seed, tc) → (oof_train, test_pred)
    total = len(seeds) * len(CASE_SCOPE)
    done  = 0
    for seed in seeds:
        for tc in CASE_SCOPE:
            if tc not in seq_cases:
                done += 1; continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                oof_train, test_pred = s1.base_predictions_for_fold(
                    tc, seq_cases, seq_input_dim, ml_feat_dfs, device, seed)
            cache[(seed, tc)] = (oof_train, test_pred)
            done += 1
            if done % 10 == 0:
                log_fn(f"  base cache {done}/{total}")
    log_fn(f"  base cache complete ({len(cache)} entries)")
    return cache


# ── LOCV (캐시 활용) ────────────────────────────────────────────────────────
def run_locv_arm(arm_name: str, lambda_kl: float, use_bias_init: bool,
                 base_cache, vb_map, meta_map, runpos, device, seeds):
    seed_frames = {}
    for seed in seeds:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in base_cache:
                continue
            oof_train, test_pred = base_cache[(seed, tc)]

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

            net, mu_x, sd_x = train_gate(
                np.array(Xtr), np.array(Ptr), np.array(ytr),
                device, seed, lambda_kl, use_bias_init)

            test_runs = [int(r) for r in base_cache[(seed, tc)][1].get(ALL_MODELS[0], {})
                         if all(int(r) in test_pred[m] for m in ALL_MODELS)]
            Xte, Pte = [], []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in ALL_MODELS], float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(preds)
            if not Xte:
                continue

            w_te, y_te = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            for i, r in enumerate(test_runs):
                rec = {"arm": arm_name, "case": tc, "run": r,
                       "observed": (tc, r) not in NON_OBSERVED_RUNS,
                       "y_true": vb_map[(tc, r)], "y_final": float(y_te[i])}
                for j, m in enumerate(ALL_MODELS):
                    rec[f"w_{m}"] = float(w_te[i][j])
                rows.append(rec)
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames


def macro_rmse_df(df: pd.DataFrame, col: str) -> float:
    rs = [float(np.sqrt(mean_squared_error(g["y_true"], g[col])))
          for _, g in df[df["observed"]].groupby("case") if len(g)]
    return float(np.mean(rs)) if rs else float("nan")


# ── Main ───────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/B5/S5" / f"{ts}_gating_with_lstm_prior"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== B5_S5: Gating Meta-Learner with FeatLSTM KL Prior ===")
    log(f"ALL_MODELS={ALL_MODELS}")
    log(f"FeatLSTM idx={LSTM_IDX}, prior target_w={TARGET_W}")
    log(f"Arms: {list(ARMS.keys())}")

    # ── Data ────────────────────────────────────────────────────────────────
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = s1.preprocess(process_df)
    full_cache, first_run = s1.build_full_raw_cache(signal_df, proc_clean)
    seq_cases, seq_input_dim = s1.build_sequences(full_cache, first_run, proc_clean)
    ml_feat_dfs = {m: s1.build_feat_df_for_mask(full_cache, first_run, proc_clean,
                                                  s1.label_to_mask(s1.ML_OWN_BEST[m]))
                   for m in s1.ML_MODELS}

    vb_map   = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | seq_cases={len(seq_cases)} | input_dim={seq_input_dim}")

    # ── Base prediction cache — 디스크에서 로드 또는 빌드 ───────────────────
    t_total = time_mod.time()
    if CACHE_PATH.exists():
        log(f"\n[1/2] Loading base prediction cache from disk...")
        with open(CACHE_PATH, "rb") as f:
            base_cache = pickle.load(f)
        log(f"  loaded {len(base_cache)} entries [{time_mod.time()-t_total:.1f}s]")
    else:
        log(f"\n[1/2] Cache not found. Run scripts/run_B5_precompute_base_cache.py first.")
        log(f"  Building now (5 seed × 15 fold, ~44min)...")
        base_cache = build_base_cache(seq_cases, seq_input_dim, ml_feat_dfs,
                                      vb_map, meta_map, runpos, device, SEEDS, log)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH, "wb") as f:
            pickle.dump(base_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        log(f"  cache saved → {CACHE_PATH}  [{time_mod.time()-t_total:.0f}s]")

    # ── Run arms ─────────────────────────────────────────────────────────────
    log("\n[2/2] Running GatingNet arms...")
    arm_results: dict[str, dict] = {}
    all_frames: list[pd.DataFrame] = []

    for arm_name, lkl in ARMS.items():
        log(f"\n{'='*10} ARM: {arm_name}  (λ_kl={lkl}, bias_init={arm_name=='bias_init'}) {'='*10}")
        t_arm = time_mod.time()
        seed_frames = run_locv_arm(
            arm_name, lkl, arm_name == "bias_init",
            base_cache, vb_map, meta_map, runpos, device, SEEDS)

        seed_rmses = [macro_rmse_df(seed_frames[s], "y_final") for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        arm_results[arm_name] = {"lambda_kl": lkl, "rmse_mean": mu, "rmse_std": sd,
                                  "seed_rmses": seed_rmses}
        log(f"  RMSE = {mu:.6f} ± {sd:.6f}  [{time_mod.time()-t_arm:.0f}s]")

        # seed-averaged predictions
        long = pd.concat(seed_frames.values(), ignore_index=True)
        num_cols = ["y_true", "y_final"] + [f"w_{m}" for m in ALL_MODELS]
        avg = (long.groupby(["arm", "case", "run", "observed"], as_index=False)[num_cols]
               .mean().sort_values(["case", "run"]).reset_index(drop=True))
        all_frames.append(avg)

    # ── Save predictions ──────────────────────────────────────────────────────
    pred_df = pd.concat(all_frames, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    # ── Summary table ─────────────────────────────────────────────────────────
    log("\n=== SUMMARY (observed-VB macro RMSE, 5-seed mean±std) ===")
    log(f"  {'arm':<14} {'RMSE':>10} {'±std':>8} {'Δ vs E1':>10} {'Δ vs S2':>10}")
    log("-" * 58)
    for name, r in arm_results.items():
        d_e1 = r["rmse_mean"] - REF["E1_static(S1)"]
        d_s2 = r["rmse_mean"] - REF["GatingNet_S2"]
        log(f"  {name:<14} {r['rmse_mean']:>10.6f} {r['rmse_std']:>8.6f} "
            f"{d_e1:>+10.6f} {d_s2:>+10.6f}")
    log(f"  {'E1_static':14} {REF['E1_static(S1)']:>10.6f} {'---':>8} {'0.000000':>10} "
        f"{REF['E1_static(S1)']-REF['GatingNet_S2']:>+10.6f}")
    log(f"  {'GatingNet_S2':14} {REF['GatingNet_S2']:>10.6f} {'~0.003':>8} "
        f"{REF['GatingNet_S2']-REF['E1_static(S1)']:>+10.6f} {'0.000000':>10}")

    # ── Figures ───────────────────────────────────────────────────────────────
    # Fig 1: λ vs RMSE + baselines
    fig, ax = plt.subplots(figsize=(8, 4.5))
    kl_arms = [(n, r) for n, r in arm_results.items() if n != "bias_init"]
    lkl_vals = [r["lambda_kl"] for _, r in kl_arms]
    rmse_vals = [r["rmse_mean"] for _, r in kl_arms]
    err_vals  = [r["rmse_std"]  for _, r in kl_arms]
    ax.errorbar(lkl_vals, rmse_vals, yerr=err_vals, fmt="-o", color="#1f77b4",
                lw=2, markersize=7, capsize=5, label="KL prior arm (mean±std)")
    bi = arm_results["bias_init"]
    ax.axhline(bi["rmse_mean"], ls="-.", color="#ff7f0e", lw=1.5,
               label=f"bias_init  {bi['rmse_mean']:.4f}")
    ax.axhline(REF["E1_static(S1)"],  ls="--", color="#2ca02c", lw=1.4,
               label=f"E1 static  {REF['E1_static(S1)']:.4f}")
    ax.axhline(REF["GatingNet_S2"],   ls=":",  color="#9467bd", lw=1.4,
               label=f"GatingNet_S2  {REF['GatingNet_S2']:.4f}")
    for x, y in zip(lkl_vals, rmse_vals):
        ax.text(x, y - 0.0006, f"{y:.4f}", ha="center", fontsize=8.5, color="#1f77b4")
    ax.set_xscale("log")
    ax.set_xlabel("λ_kl  (log scale)", fontsize=11)
    ax.set_ylabel("Observed-VB macro RMSE", fontsize=11)
    ax.set_title("B5_S5: GatingNet + FeatLSTM KL prior (λ sweep)", fontsize=13)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_lambda_vs_rmse.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figures" / "01_lambda_vs_rmse.svg", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: per-arm weight distribution (violin/bar of w_FeatLSTM)
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.4, N_BASE))
    arm_order = list(ARMS.keys())
    for ai, arm_name in enumerate(arm_order):
        d = pred_df[(pred_df["arm"] == arm_name) & pred_df["observed"]]
        mean_ws = [d[f"w_{m}"].mean() for m in ALL_MODELS]
        axes2[0].bar(np.arange(N_BASE) + ai * 0.18, mean_ws, width=0.17,
                     label=arm_name, color=plt.cm.tab10(ai / 4), alpha=0.85)
    axes2[0].axhline(TARGET_W, ls="--", color="gray", lw=1.2, label=f"prior FeatLSTM={TARGET_W}")
    axes2[0].set_xticks(np.arange(N_BASE) + 0.27)
    axes2[0].set_xticklabels(ALL_MODELS, rotation=15)
    axes2[0].set_ylabel("Mean weight"); axes2[0].set_title("Mean per-run weight by arm")
    axes2[0].legend(fontsize=8); axes2[0].grid(axis="y", alpha=0.3)

    # Fig 2b: w_FeatLSTM distribution per arm (boxplot)
    lstm_col = f"w_FeatLSTM"
    w_data = [pred_df[(pred_df["arm"] == a) & pred_df["observed"]][lstm_col].dropna().values
              for a in arm_order]
    bp = axes2[1].boxplot(w_data, labels=arm_order, patch_artist=True)
    for patch, c in zip(bp["boxes"], [plt.cm.tab10(i/4) for i in range(len(arm_order))]):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    axes2[1].axhline(TARGET_W, ls="--", color="gray", lw=1.2, label=f"prior={TARGET_W}")
    axes2[1].set_ylabel("w_FeatLSTM per run")
    axes2[1].set_title("w_FeatLSTM distribution (observed runs)")
    axes2[1].legend(fontsize=8); axes2[1].grid(axis="y", alpha=0.3)

    fig2.suptitle("B5_S5: Per-arm weight distribution", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(out / "figures" / "02_weight_distribution.png", dpi=150, bbox_inches="tight")
    fig2.savefig(out / "figures" / "02_weight_distribution.svg", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: best arm trajectory (3×5 grid)
    best_arm = min(arm_results, key=lambda n: arm_results[n]["rmse_mean"])
    log(f"\n  best arm: {best_arm}  RMSE={arm_results[best_arm]['rmse_mean']:.6f}")
    d_best = pred_df[pred_df["arm"] == best_arm]
    cases  = sorted(d_best["case"].unique())
    ncols, nrows = 5, 3
    fig3, axes3 = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), squeeze=False)
    for idx, c in enumerate(cases):
        ax = axes3[idx // ncols][idx % ncols]
        d  = d_best[d_best["case"] == c].sort_values("run")
        runs = d["run"].to_numpy(int); obs = d["observed"].to_numpy(bool)
        yt   = d["y_true"].to_numpy(float)
        ax.plot(runs, d["y_final"], "-", color="#d62728", lw=1.4, marker="o", ms=3.5,
                label=f"{best_arm}", zorder=4)
        ax.plot(runs[obs],  yt[obs],  "k-", lw=1.0, marker="o", ms=4, zorder=5, label="VB true")
        ax.scatter(runs[~obs], yt[~obs], facecolors="none", edgecolors="gray", s=22, zorder=5,
                   label="Interpolated VB")
        ax.set_title(f"Case {c}", fontsize=9)
        ax.set_xlabel("run"); ax.set_ylabel("VB"); ax.tick_params(labelsize=8)
    for j in range(len(cases), nrows * ncols):
        axes3[j // ncols][j % ncols].axis("off")
    h, l = axes3[0][0].get_legend_handles_labels()
    fig3.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                fontsize=8, frameon=False)
    best_rmse = arm_results[best_arm]["rmse_mean"]
    fig3.suptitle(f"B5_S5 best arm: {best_arm}  RMSE={best_rmse:.6f}", y=0.99, fontsize=12)
    fig3.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig3.savefig(out / "figures" / "03_trajectory_best_arm.png", dpi=140, bbox_inches="tight")
    fig3.savefig(out / "figures" / "03_trajectory_best_arm.svg", bbox_inches="tight")
    plt.close(fig3)

    # ── Save ─────────────────────────────────────────────────────────────────
    summary = {
        "experiment": "B5_S5_gating_with_lstm_prior",
        "lstm_idx": LSTM_IDX, "target_w": TARGET_W,
        "arm_results": arm_results, "reference": REF,
        "best_arm": best_arm,
        "gate_cfg": GATE_CFG, "seeds": SEEDS,
        "execution_dir": str(out),
        "total_elapsed_s": time_mod.time() - t_total,
    }
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {time_mod.time()-t_total:.0f}s → {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
