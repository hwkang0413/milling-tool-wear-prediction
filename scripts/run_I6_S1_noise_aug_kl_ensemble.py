#!/usr/bin/env python3
"""I6_S1: KL Ensemble — Noise-aug FeatLSTM + FeatGRU + GPR (GatingNet + KL prior).

B5_S5 kl_1.0(RMSE=0.08849) 구조를 noise-aug 기반 base 모델로 확장.
- Base 예측: I5_S1 predictions.csv 직접 재사용 (모델 재학습 없음)
  · FeatLSTM :: NoiseAug_a15   (global best 0.0884)
  · FeatGRU  :: NoiseAug_a25   (C5/9/11/12/14 전문, 0.0895)
  · GPR      :: NoiseAug_a10   (C1/8/12 전문, global 0.1189)
- GatingNet 입력: [p_LSTM, p_GRU, p_GPR, std(p), runpos, DOC, feed, material] = 8-dim
  (B5_S5/S6의 make_feature 구조 동일, N_BASE=3)
- λ_kl=1.0 고정 (B5_S5 best arm)
- Prior arms (3종):
  · prior_A: LSTM=0.50, GRU=0.30, GPR=0.20  (GRU-GPR 균형)
  · prior_B: LSTM=0.50, GRU=0.20, GPR=0.30  (GPR 부스트 — C1 라우팅 강화)
  · prior_C: LSTM=0.60, GRU=0.25, GPR=0.15  (LSTM 중심 보수적)
- 5-seed LOCV-15 (observed-VB-only RMSE)

B5_S6 실패 원인 교정:
  1. XGBoost(prior=0.30) → FeatGRU(a25): 전체 RMSE 유사하면서 FeatLSTM 보완
  2. GPR prior 0.10 → 0.20~0.30: C1에서 GPR(0.057) 활용도 제고
  3. FeatLSTM baseline(0.0959) → noise-aug(0.0884): 더 강한 base 모델

참고선:
  B5_S5 kl_1.0     : 0.08849
  I5 FeatLSTM(a15) : 0.08838
  목표              : 0.085 이하

Output: experiments/executions/I6/S1/{timestamp}_noise_aug_kl_ensemble/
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._artifacts import collect, save_predictions, locv_metrics_from_predictions  # noqa: E402

# ── constants ─────────────────────────────────────────────────────────────────
CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SEEDS      = [0, 1, 2, 3, 4]
META_FEATURES     = ["DOC", "feed", "material"]
NON_OBSERVED_RUNS = {
    (1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
    (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4),
}
EXCLUDED_RUNS = {(2, 1), (12, 1)}

ALL_MODELS = ["FeatLSTM", "FeatGRU", "GPR"]   # prior index order 고정
MODEL_ARMS = {
    "FeatLSTM": "NoiseAug_a15",
    "FeatGRU":  "NoiseAug_a25",
    "GPR":      "NoiseAug_a10",
}
N_BASE = len(ALL_MODELS)   # 3

# GatingNet input = [p_0, p_1, p_2, std(p), runpos, DOC, feed, material] = 8
GATE_IN_DIM = N_BASE + 1 + 1 + len(META_FEATURES)   # 8

LAMBDA_KL = 1.0
PRIOR_ARMS = {
    "prior_A": [0.50, 0.30, 0.20],  # LSTM, GRU, GPR
    "prior_B": [0.50, 0.20, 0.30],
    "prior_C": [0.60, 0.25, 0.15],
}
GATE_CFG = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)

I5_PREDS = ROOT / "experiments/executions/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"
REF = {"B5_S5_kl_1.0": 0.088492, "I5_FeatLSTM_a15": 0.088379}


# ── GatingNet ─────────────────────────────────────────────────────────────────
class GatingNet(nn.Module):
    def __init__(self, in_dim: int, n_base: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_base),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)


def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    """B5_S5/S6와 동일: [p..., std(p), runpos, meta]."""
    return np.concatenate([preds, [float(np.std(preds)), runpos], meta]).astype(np.float64)


def init_prior_bias(net: GatingNet, prior: list[float]) -> None:
    """마지막 Linear bias → log(prior) - mean(log(prior)) → 초기 softmax ≈ prior."""
    with torch.no_grad():
        lp = np.log(np.array(prior, dtype=np.float32) + 1e-8)
        net.net[-1].bias.copy_(torch.tensor(lp - lp.mean()))


def train_gate(X: np.ndarray, P: np.ndarray, y: np.ndarray,
               prior_vec: list[float], device: torch.device, seed: int):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = ((X - mu) / sd).astype(np.float32)

    net = GatingNet(GATE_IN_DIM, N_BASE, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    init_prior_bias(net, prior_vec)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                           weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])

    xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt = torch.tensor(P,  dtype=torch.float32, device=device)
    yt = torch.tensor(y,  dtype=torch.float32, device=device)
    log_prior = torch.log(torch.tensor(prior_vec, dtype=torch.float32, device=device) + 1e-8)

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        w     = net(xt)
        y_hat = (w * pt).sum(dim=1)
        mse   = ((y_hat - yt) ** 2).mean()
        kl    = F.kl_div(log_prior.unsqueeze(0).expand_as(w),
                         w.clamp(min=1e-8), reduction="batchmean")
        (mse + LAMBDA_KL * kl).backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_gate(net: GatingNet, mu: np.ndarray, sd: np.ndarray,
                 X: np.ndarray, P: np.ndarray, device: torch.device):
    net.eval()
    with torch.no_grad():
        Xs = ((X - mu) / sd).astype(np.float32)
        w  = net(torch.tensor(Xs, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


# ── data helpers ──────────────────────────────────────────────────────────────
def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def build_aux(proc_clean: pd.DataFrame):
    vb_map: dict[tuple, float] = {
        (int(r.case), int(r.run)): float(r.VB)
        for r in proc_clean.itertuples(index=False)
    }
    meta_map: dict[int, np.ndarray] = {}
    for r in proc_clean.itertuples(index=False):
        c = int(r.case)
        if c not in meta_map:
            meta_map[c] = np.array(
                [float(getattr(r, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
    runpos: dict[tuple, float] = {}
    for c in CASE_SCOPE:
        rs = sorted(r for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0
    return vb_map, meta_map, runpos


def build_pred_lookup(i5_df: pd.DataFrame) -> dict:
    """(seed, model_name, case, run) → vb_pred."""
    lookup: dict = {}
    for row in i5_df.itertuples(index=False):
        key = (int(row.seed), str(row.model_name), int(row.case), int(row.run))
        lookup[key] = float(row.vb_pred)
    return lookup


# ── LOCV ──────────────────────────────────────────────────────────────────────
def run_arm(lookup: dict, vb_map: dict, meta_map: dict, runpos: dict,
            prior_vec: list[float], device: torch.device,
            arm_name: str, log_fn) -> tuple[float, float, list[float], list[dict]]:
    log_fn(f"\n  --- arm: {arm_name}  prior={prior_vec} ---")
    all_rows: list[dict] = []

    for seed in SEEDS:
        seed_case_rmses: list[float] = []

        for tc in CASE_SCOPE:
            train_cases = [c for c in CASE_SCOPE if c != tc]

            # build GatingNet train matrix from I5 predictions on train cases
            Xtr, Ptr, ytr = [], [], []
            for c in train_cases:
                runs = sorted(r for (cc, r) in vb_map if cc == c)
                for r in runs:
                    p_vec = [lookup.get((seed, m, c, r)) for m in ALL_MODELS]
                    if any(p is None for p in p_vec):
                        continue
                    p_arr = np.array(p_vec, dtype=np.float32)
                    Xtr.append(make_feature(p_arr, runpos.get((c, r), 0.0), meta_map[c]))
                    Ptr.append(p_arr)
                    ytr.append(vb_map[(c, r)])

            if len(ytr) < 10:
                continue

            net, mu_x, sd_x = train_gate(
                np.array(Xtr, dtype=np.float64),
                np.array(Ptr, dtype=np.float32),
                np.array(ytr, dtype=np.float32),
                prior_vec, device, seed)

            # test: held-out tc
            test_runs = sorted(r for (cc, r) in vb_map if cc == tc)
            Xte, Pte, valid_runs = [], [], []
            for r in test_runs:
                p_vec = [lookup.get((seed, m, tc, r)) for m in ALL_MODELS]
                if any(p is None for p in p_vec):
                    continue
                p_arr = np.array(p_vec, dtype=np.float32)
                Xte.append(make_feature(p_arr, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(p_arr)
                valid_runs.append(r)

            if not Xte:
                continue

            _, y_te = predict_gate(net, mu_x, sd_x,
                                   np.array(Xte, dtype=np.float64),
                                   np.array(Pte, dtype=np.float32), device)

            valid_runs_arr = np.array(valid_runs)
            vb_true_arr    = np.array([vb_map[(tc, r)] for r in valid_runs], dtype=np.float32)

            # collect via _artifacts.collect (list-based)
            collect(all_rows, arm_name, seed, tc,
                    valid_runs_arr, vb_true_arr, y_te.astype(np.float32),
                    NON_OBSERVED_RUNS)

            # per-case RMSE for seed log
            obs_mask = np.array([(tc, r) not in NON_OBSERVED_RUNS for r in valid_runs])
            if obs_mask.any():
                err = y_te[obs_mask] - vb_true_arr[obs_mask]
                seed_case_rmses.append(float(np.sqrt((err ** 2).mean())))

        macro = float(np.mean(seed_case_rmses)) if seed_case_rmses else float("nan")
        log_fn(f"    seed={seed}: macro-RMSE(observed)={macro:.6f}")

    # aggregate metrics
    rows_df   = pd.DataFrame(all_rows)
    met_df    = locv_metrics_from_predictions(rows_df)
    if met_df.empty:
        return float("nan"), float("nan"), [], all_rows

    row       = met_df.iloc[0]   # single arm_name model
    rmse_mean = float(row["rmse_mean"])
    rmse_std  = float(row["rmse_std"])

    seed_means: list[float] = []
    for s in SEEDS:
        s_df = rows_df[(rows_df["seed"] == s) & rows_df["observed"]]
        vals = [float(np.sqrt(((g["vb_pred"] - g["vb_true"])**2).mean()))
                for _, g in s_df.groupby("case") if len(g)]
        seed_means.append(float(np.mean(vals)) if vals else float("nan"))

    return rmse_mean, rmse_std, seed_means, all_rows


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/I6/S1" / f"{ts}_noise_aug_kl_ensemble"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I6_S1: KL Ensemble — Noise-aug FeatLSTM + FeatGRU + GPR ===")
    log(f"BASE MODELS : {ALL_MODELS}  ARMS: {MODEL_ARMS}")
    log(f"GATE_IN_DIM : {GATE_IN_DIM}  (N_BASE={N_BASE} + std + runpos + {len(META_FEATURES)} meta)")
    log(f"λ_kl=1.0  |  PRIOR ARMS: {list(PRIOR_ARMS.keys())}  |  SEEDS: {SEEDS}")
    for k, v in REF.items():
        log(f"REF  {k:<22}: {v:.6f}")

    # ── load ─────────────────────────────────────────────────────────────────
    log("\n[1/3] Loading I5 predictions & process info...")
    raw = pd.read_csv(I5_PREDS)
    raw["model_name"] = raw["model"].str.split("::").str[0]
    raw["arm_label"]  = raw["model"].str.split("::").str[1]

    mask = pd.Series(False, index=raw.index)
    for m, a in MODEL_ARMS.items():
        mask |= (raw["model_name"] == m) & (raw["arm_label"] == a)
    i5_sub = raw[mask].copy()
    log(f"  Filtered: {len(i5_sub)} rows  |  models: {sorted(i5_sub['model_name'].unique())}")

    lookup = build_pred_lookup(i5_sub)
    log(f"  Lookup size: {len(lookup)}")

    proc_df    = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    proc_clean = preprocess(proc_df[proc_df["case"].isin(CASE_SCOPE)].copy())
    vb_map, meta_map, runpos = build_aux(proc_clean)
    log(f"  vb_map: {len(vb_map)} entries")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  Device: {device}")

    # ── run arms ─────────────────────────────────────────────────────────────
    log("\n[2/3] Running GatingNet arms...")
    t0 = time_mod.time()
    arm_results: dict = {}
    all_pred_rows: list[dict] = []

    for arm_name, prior_vec in PRIOR_ARMS.items():
        rmse_mean, rmse_std, seed_means, rows = run_arm(
            lookup, vb_map, meta_map, runpos, prior_vec, device, arm_name, log)
        arm_results[arm_name] = {
            "prior": prior_vec, "lambda_kl": LAMBDA_KL,
            "rmse_mean": rmse_mean, "rmse_std": rmse_std, "seed_rmses": seed_means,
        }
        all_pred_rows.extend(rows)
        d_b5 = rmse_mean - REF["B5_S5_kl_1.0"]
        d_i5 = rmse_mean - REF["I5_FeatLSTM_a15"]
        log(f"  [{arm_name}] RMSE={rmse_mean:.6f} ±{rmse_std:.6f}"
            f"  Δ_B5S5={d_b5:+.6f}  Δ_I5={d_i5:+.6f}")

    elapsed = time_mod.time() - t0
    best_arm = min(arm_results, key=lambda k: arm_results[k]["rmse_mean"])

    # ── summary ──────────────────────────────────────────────────────────────
    log(f"\n[3/3] Summary  (elapsed={elapsed:.1f}s)")
    log(f"\n  {'arm':<12} {'RMSE':>10} {'±std':>8} {'Δ_B5S5':>10} {'Δ_I5':>10}")
    for name, r in arm_results.items():
        tag = " ← best" if name == best_arm else ""
        log(f"  {name:<12} {r['rmse_mean']:>10.6f} {r['rmse_std']:>8.6f}"
            f" {r['rmse_mean']-REF['B5_S5_kl_1.0']:>+10.6f}"
            f" {r['rmse_mean']-REF['I5_FeatLSTM_a15']:>+10.6f}{tag}")
    log(f"  {'B5_S5_kl_1.0':<12} {REF['B5_S5_kl_1.0']:>10.6f}  (reference)")
    log(f"  {'I5_FeatLSTM':<12} {REF['I5_FeatLSTM_a15']:>10.6f}  (reference)")

    # ── save artifacts ────────────────────────────────────────────────────────
    pred_df = save_predictions(all_pred_rows, out / "metrics")
    log(f"  predictions.csv: {len(pred_df)} rows")

    met_df = locv_metrics_from_predictions(pred_df)
    met_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    log(f"  locv_metrics.csv: {len(met_df)} rows")

    # figure: arm comparison bar
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("I6_S1: KL Ensemble — FeatLSTM(a15) + FeatGRU(a25) + GPR(a10), λ=1.0",
                 fontsize=12, fontweight="bold")

    names  = list(arm_results.keys())
    means  = [arm_results[n]["rmse_mean"] for n in names]
    stds   = [arm_results[n]["rmse_std"]  for n in names]
    colors = ["#27AE60" if n == best_arm else "#4C9BE8" for n in names]

    ax = axes[0]
    ax.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor="black")
    for ref_k, ref_v in REF.items():
        ax.axhline(ref_v, ls="--", lw=1.4, label=f"{ref_k}: {ref_v:.5f}")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 3e-4, f"{m:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("RMSE (LOCV-15, observed-VB)", fontsize=10)
    ax.set_title("Prior arm comparison", fontsize=11)
    ax.legend(fontsize=8)
    ylo = min(means + list(REF.values())) * 0.97
    yhi = max(means + list(REF.values())) * 1.02
    ax.set_ylim(ylo, yhi)
    ax.grid(True, axis="y", ls=":", alpha=0.4)

    ax2 = axes[1]
    xs  = np.arange(len(SEEDS))
    w   = 0.22
    colors3 = ["#27AE60", "#E87B4C", "#4C9BE8"]
    for i, arm_name in enumerate(names):
        sv = arm_results[arm_name]["seed_rmses"]
        offset = (i - 1) * w
        ax2.bar(xs + offset, sv, w, color=colors3[i], alpha=0.85,
                label=f"{arm_name} prior={arm_results[arm_name]['prior']}")
    for ref_k, ref_v in REF.items():
        ax2.axhline(ref_v, ls="--", lw=1.2, label=f"{ref_k}")
    ax2.set_xticks(xs); ax2.set_xticklabels([f"seed={s}" for s in SEEDS])
    ax2.set_ylabel("RMSE", fontsize=10)
    ax2.set_title("Per-seed RMSE by arm", fontsize=11)
    ax2.legend(fontsize=7.5); ax2.grid(True, axis="y", ls=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out / "figures" / "arm_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # save summary.json
    summary = {
        "experiment": "I6_S1",
        "base_models": ALL_MODELS,
        "model_arms": MODEL_ARMS,
        "gate_in_dim": GATE_IN_DIM,
        "lambda_kl": LAMBDA_KL,
        "gate_cfg": GATE_CFG,
        "prior_arms": PRIOR_ARMS,
        "arm_results": arm_results,
        "best_arm": best_arm,
        "ref": REF,
        "elapsed_s": round(elapsed, 1),
    }
    with open(out / "metrics" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    (out / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {elapsed:.1f}s -> {out}")


if __name__ == "__main__":
    main()
