#!/usr/bin/env python3
"""I6_S2: Ablation — KL(λ=0 vs 1.0) + Equal-weight vs Learned Gating.

목적: I6_S1 설계의 두 핵심 선택을 분리 검증
  [A] KL 정규화 기여: λ_KL=0 (MSE only) vs λ_KL=1.0 (I6_S1 best)
  [C] 학습된 라우팅 가치: equal_weight(1/3 평균) vs GatingNet

Arms:
  1. equal_weight : FeatLSTM_a15 + FeatGRU_a25 + GPR_a10 단순 1/3 평균 (no training)
  2. kl_0.0      : GatingNet λ_KL=0, prior_A[0.50,0.30,0.20] init, 5-seed
  3. kl_1.0_ref  : I6_S1 prior_A 결과 (재계산 없이 참조)

Base 예측: I5_S1 predictions.csv 재사용 (모델 재학습 없음)
Output: experiments/executions/I6/S2/{timestamp}_kl_ablation/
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

# ── constants (I6_S1과 동일) ──────────────────────────────────────────────────
CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SEEDS      = [0, 1, 2, 3, 4]
META_FEATURES     = ["DOC", "feed", "material"]
NON_OBSERVED_RUNS = {
    (1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
    (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4),
}
EXCLUDED_RUNS = {(2, 1), (12, 1)}

ALL_MODELS = ["FeatLSTM", "FeatGRU", "GPR"]
MODEL_ARMS = {"FeatLSTM": "NoiseAug_a15", "FeatGRU": "NoiseAug_a25", "GPR": "NoiseAug_a10"}
N_BASE     = len(ALL_MODELS)
GATE_IN_DIM = N_BASE + 1 + 1 + len(META_FEATURES)  # 8

PRIOR_A    = [0.50, 0.30, 0.20]
GATE_CFG   = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)

I5_PREDS   = ROOT / "experiments/executions/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"
I6S1_REF   = {
    "I6_S1_prior_A_kl1.0": 0.08438599403106285,
    "I5_FeatLSTM_a15":      0.088379,
    "B5_S5_kl_1.0":         0.088492,
}


# ── GatingNet (I6_S1 동일) ────────────────────────────────────────────────────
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
    return np.concatenate([preds, [float(np.std(preds)), runpos], meta]).astype(np.float64)


def init_prior_bias(net: GatingNet, prior: list[float]) -> None:
    with torch.no_grad():
        lp = np.log(np.array(prior, dtype=np.float32) + 1e-8)
        net.net[-1].bias.copy_(torch.tensor(lp - lp.mean()))


def train_gate(X: np.ndarray, P: np.ndarray, y: np.ndarray,
               lambda_kl: float, prior_vec: list[float],
               device: torch.device, seed: int):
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
        loss  = mse
        if lambda_kl > 0:
            kl   = F.kl_div(log_prior.unsqueeze(0).expand_as(w),
                            w.clamp(min=1e-8), reduction="batchmean")
            loss = loss + lambda_kl * kl
        loss.backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_gate(net: GatingNet, mu: np.ndarray, sd: np.ndarray,
                 X: np.ndarray, P: np.ndarray, device: torch.device):
    net.eval()
    with torch.no_grad():
        Xs = ((X - mu) / sd).astype(np.float32)
        w  = net(torch.tensor(Xs, device=device)).cpu().numpy()
    return (w * P).sum(axis=1)


# ── data helpers (I6_S1 동일) ────────────────────────────────────────────────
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
    lookup: dict = {}
    for row in i5_df.itertuples(index=False):
        key = (int(row.seed), str(row.model_name), int(row.case), int(row.run))
        lookup[key] = float(row.vb_pred)
    return lookup


# ── arm runners ───────────────────────────────────────────────────────────────
def run_equal_weight(lookup: dict, vb_map: dict, log_fn) -> list[dict]:
    """Equal-weight: 1/3 평균 (seed=0 예측만 사용 — ML 모델 seed 불변)."""
    log_fn("  [equal_weight] simple 1/3 average, no GatingNet training")
    all_rows: list[dict] = []
    for tc in CASE_SCOPE:
        test_runs = sorted(r for (cc, r) in vb_map if cc == tc)
        valid_runs, vb_true_list, y_pred_list = [], [], []
        for r in test_runs:
            # use seed=0; for deterministic models (ML) all seeds identical
            preds = [lookup.get((s, m, tc, r)) for s in SEEDS for m in ALL_MODELS]
            # per-model mean across seeds
            p_per_model = []
            for m in ALL_MODELS:
                vals = [lookup.get((s, m, tc, r)) for s in SEEDS if lookup.get((s, m, tc, r)) is not None]
                if not vals:
                    break
                p_per_model.append(float(np.mean(vals)))
            if len(p_per_model) < N_BASE:
                continue
            valid_runs.append(r)
            vb_true_list.append(vb_map[(tc, r)])
            y_pred_list.append(float(np.mean(p_per_model)))  # equal 1/3

        if not valid_runs:
            continue
        collect(all_rows, "equal_weight", 0, tc,
                np.array(valid_runs), np.array(vb_true_list, dtype=np.float32),
                np.array(y_pred_list, dtype=np.float32), NON_OBSERVED_RUNS)
    return all_rows


def run_kl_arm(lookup: dict, vb_map: dict, meta_map: dict, runpos: dict,
               lambda_kl: float, arm_name: str,
               device: torch.device, log_fn) -> list[dict]:
    log_fn(f"  [{arm_name}] λ_KL={lambda_kl}, prior_A={PRIOR_A}, 5-seed LOCV")
    all_rows: list[dict] = []

    for seed in SEEDS:
        for tc in CASE_SCOPE:
            train_cases = [c for c in CASE_SCOPE if c != tc]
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
                lambda_kl, PRIOR_A, device, seed)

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

            y_te = predict_gate(net, mu_x, sd_x,
                                np.array(Xte, dtype=np.float64),
                                np.array(Pte, dtype=np.float32), device)

            vb_true_arr = np.array([vb_map[(tc, r)] for r in valid_runs], dtype=np.float32)
            collect(all_rows, arm_name, seed, tc,
                    np.array(valid_runs), vb_true_arr, y_te.astype(np.float32),
                    NON_OBSERVED_RUNS)

    return all_rows


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/I6/S2" / f"{ts}_kl_ablation"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I6_S2: Ablation — λ_KL(0 vs 1.0) + Equal-weight vs Learned Gating ===")
    log(f"Arms: equal_weight | kl_0.0 | (kl_1.0 = I6_S1 reference)")
    for k, v in I6S1_REF.items():
        log(f"  REF {k}: {v:.6f}")

    # ── load ─────────────────────────────────────────────────────────────────
    log("\n[1/3] Loading I5 predictions & process info...")
    raw = pd.read_csv(I5_PREDS)
    raw["model_name"] = raw["model"].str.split("::").str[0]
    raw["arm_label"]  = raw["model"].str.split("::").str[1]

    mask = pd.Series(False, index=raw.index)
    for m, a in MODEL_ARMS.items():
        mask |= (raw["model_name"] == m) & (raw["arm_label"] == a)
    i5_sub = raw[mask].copy()
    lookup = build_pred_lookup(i5_sub)

    proc_df    = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    proc_clean = preprocess(proc_df[proc_df["case"].isin(CASE_SCOPE)].copy())
    vb_map, meta_map, runpos = build_aux(proc_clean)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  Lookup: {len(lookup)} entries | Device: {device}")

    # ── run arms ─────────────────────────────────────────────────────────────
    log("\n[2/3] Running ablation arms...")
    t0 = time_mod.time()
    all_pred_rows: list[dict] = []

    # C: equal-weight
    rows_eq = run_equal_weight(lookup, vb_map, log)
    all_pred_rows.extend(rows_eq)

    # A: kl_0.0
    rows_kl0 = run_kl_arm(lookup, vb_map, meta_map, runpos,
                           lambda_kl=0.0, arm_name="kl_0.0", device=device, log_fn=log)
    all_pred_rows.extend(rows_kl0)

    elapsed = time_mod.time() - t0

    # ── metrics ──────────────────────────────────────────────────────────────
    pred_df = save_predictions(all_pred_rows, out / "metrics")
    met_df  = locv_metrics_from_predictions(pred_df)
    met_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)

    log(f"\n[3/3] Summary (elapsed={elapsed:.1f}s)")
    log(f"\n  {'arm':<18} {'RMSE':>10} {'±std':>8} {'R²':>7} {'MAE':>10}")
    results: dict[str, dict] = {}
    for _, row in met_df.iterrows():
        n = row["model"]
        results[n] = {"rmse": row["rmse_mean"], "std": row["rmse_std"],
                      "r2": row["r2_mean"], "mae": row["mae_mean"]}
        log(f"  {n:<18} {row['rmse_mean']:>10.6f} {row['rmse_std']:>8.6f}"
            f" {row['r2_mean']:>+7.3f} {row['mae_mean']:>10.6f}")

    log(f"\n  {'kl_1.0 (I6_S1)':<18} {I6S1_REF['I6_S1_prior_A_kl1.0']:>10.6f}   (reference)")

    # Δ table
    ref_kl1 = I6S1_REF["I6_S1_prior_A_kl1.0"]
    log(f"\n  Comparison vs kl_1.0 (I6_S1 prior_A):")
    for n, r in results.items():
        delta = r["rmse"] - ref_kl1
        log(f"    {n:<18}: Δ = {delta:+.6f} ({delta/ref_kl1*100:+.2f}%)")

    # ── figure ───────────────────────────────────────────────────────────────
    arm_names  = list(results.keys()) + ["kl_1.0\n(I6_S1)"]
    arm_rmses  = [results[n]["rmse"] for n in results] + [ref_kl1]
    arm_stds   = [results[n]["std"]  for n in results] + [0.000774]
    colors = ["#E84C4C", "#E8B84C", "#27AE60"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(arm_names, arm_rmses, yerr=arm_stds, capsize=6,
                  color=colors, alpha=0.85, edgecolor="black")
    for ref_k, ref_v in {"SOTA (0.0783)": 0.0783, "I5_FeatLSTM_a15": 0.088379}.items():
        ax.axhline(ref_v, ls="--", lw=1.3, label=f"{ref_k}: {ref_v:.5f}")
    for bar, rmse, std in zip(bars, arm_rmses, arm_stds):
        ax.text(bar.get_x() + bar.get_width() / 2, rmse + std + 2e-4,
                f"{rmse:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("RMSE (LOCV-15, observed-VB)")
    ax.set_title("I6_S2 Ablation: Equal-weight vs GatingNet × λ_KL", fontweight="bold")
    ax.legend(fontsize=8)
    ylo = min(arm_rmses + [0.0783]) * 0.97
    yhi = max(arm_rmses) * 1.025
    ax.set_ylim(ylo, yhi)
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / "figures" / "ablation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── save summary ─────────────────────────────────────────────────────────
    summary = {
        "experiment": "I6_S2",
        "ablation": {"A": "lambda_kl 0.0 vs 1.0", "C": "equal_weight vs learned_gating"},
        "arms": {n: r for n, r in results.items()},
        "ref_kl_1.0": ref_kl1,
        "elapsed_s": round(elapsed, 1),
    }
    (out / "metrics" / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "logs"    / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone → {out}")


if __name__ == "__main__":
    main()
