#!/usr/bin/env python3
"""I22_S1: Sequence GatingNet(causal GRU)을 I16 16-모델 Full-Pool에 적용.

I6_S4(3-모델 pool: FeatLSTM/FeatGRU/GPR)에서 per-run MLP 게이트를 causal GRU로
바꿔봤으나 NULL(0.084378 vs MLP 0.084386, 노이즈 내 동률) — 원인 진단(I6_S3)은
"단일 run feature로는 Case1 vs Case9(동일 DOC/feed/material) 구분 불가", 즉 pool
크기와 무관한 정보이론적 병목이라는 것.

이번엔 base pool이 16개로 훨씬 다양(시퀀스 DL/표현학습 DL/트리/선형/GPR/BNN)해져,
매 run의 disagreement 패턴(16차원)이 3차원보다 case 정체성 정보를 더 담고 있을
가능성을 검증한다. 아키텍처는 I6_S4의 SeqGatingNet(단방향 GRU, causal, leakage-free)
그대로, N_BASE만 16으로 확장. prior는 I16_S1에서 이미 확정된 tau=0.007(prior_E_sharper,
0.080965)을 그대로 사용 — 이 실험을 위해 새로 튜닝하지 않음(leakage-care).

λ_KL 스윕 {0.3, 0.5, 1.0}은 I6_S4와 동일 소규모 비교(자동탐색 아님).

성공기준: I16_S1 prior_E_sharper(0.080965) 대비 개선.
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
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess  # noqa: E402
from _i16_pool_cache import load_pool_df, ALL_MODELS, N_BASE, FAMILY_RMSE  # noqa: E402
from run_I16_S1_full_pool_gating import compute_prior, build_cache  # noqa: E402
from _artifacts import plot_case_trajectories  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
TAU_BEST = 0.007                     # I16_S1/S2에서 확정된 sweet spot (prior_E_sharper)
LAMBDA_ARMS = [0.3, 0.5, 1.0]        # I6_S4와 동일한 소규모 비교
GRU_CFG = dict(hidden=32, layers=1, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.2)
GATE_IN_DIM = N_BASE + 1 + 1 + len(META_FEATURES)   # 16 + std + runpos + 3 meta = 21

I16_S1_RMSE = 0.080965   # I16_S1 prior_E_sharper (현재 공식 best raw ensemble)
ORACLE_16 = 0.060474


class SeqGatingNet(nn.Module):
    """단방향 GRU meta-learner (I6_S4와 동일 구조, N_BASE=16으로 확장)."""

    def __init__(self, in_dim: int, n_base: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        h = self.drop(h)
        return torch.softmax(self.head(h), dim=-1)


def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    return np.concatenate([preds, [float(np.std(preds)), runpos], meta]).astype(np.float64)


def init_prior_bias(net: SeqGatingNet, prior: np.ndarray) -> None:
    with torch.no_grad():
        lp = np.log(prior.astype(np.float32) + 1e-8)
        net.head.bias.copy_(torch.tensor(lp - lp.mean()))


def build_case_sequence(oof: dict, case_id: int, vb_map: dict, meta_map: dict, runpos: dict):
    """oof[m] = {(c,r): pred} pooled dict에서 case_id 하나의 (X,P,y) 시퀀스를 뽑는다."""
    runs = sorted({r for m in ALL_MODELS for (c, r) in oof[m] if c == case_id})
    Xc, Pc, yc = [], [], []
    for r in runs:
        p_vec = [oof[m].get((case_id, r)) for m in ALL_MODELS]
        if any(p is None for p in p_vec) or (case_id, r) not in vb_map:
            continue
        p_arr = np.array(p_vec, dtype=np.float64)
        Xc.append(make_feature(p_arr, runpos.get((case_id, r), 0.0), meta_map[case_id]))
        Pc.append(p_arr)
        yc.append(vb_map[(case_id, r)])
    if not yc:
        return None
    return np.array(Xc), np.array(Pc), np.array(yc, dtype=np.float64), runs


def pad_batch(seqs_X, seqs_P, seqs_y, mu, sd):
    n = len(seqs_X)
    T = max(len(s) for s in seqs_X)
    X = np.zeros((n, T, GATE_IN_DIM), dtype=np.float32)
    P = np.zeros((n, T, N_BASE), dtype=np.float32)
    y = np.zeros((n, T), dtype=np.float32)
    m = np.zeros((n, T), dtype=np.float32)
    for i, (sx, sp, sy) in enumerate(zip(seqs_X, seqs_P, seqs_y)):
        L = len(sx)
        X[i, :L] = ((sx - mu) / sd).astype(np.float32)
        P[i, :L] = sp.astype(np.float32)
        y[i, :L] = sy.astype(np.float32)
        m[i, :L] = 1.0
    return X, P, y, m


def train_seq_gate(seqs_X, seqs_P, seqs_y, lambda_kl: float, prior: np.ndarray, device, seed: int):
    torch.manual_seed(seed); np.random.seed(seed)
    stacked = np.concatenate(seqs_X, axis=0)
    mu, sd = stacked.mean(0), stacked.std(0) + 1e-8

    X, P, y, mask = pad_batch(seqs_X, seqs_P, seqs_y, mu, sd)
    xt = torch.tensor(X, device=device); pt = torch.tensor(P, device=device)
    yt = torch.tensor(y, device=device); mt = torch.tensor(mask, device=device)
    log_prior = torch.log(torch.tensor(prior, dtype=torch.float32, device=device) + 1e-8)
    denom = mt.sum()

    net = SeqGatingNet(GATE_IN_DIM, N_BASE, GRU_CFG["hidden"], GRU_CFG["layers"], GRU_CFG["dropout"]).to(device)
    init_prior_bias(net, prior)
    opt = torch.optim.Adam(net.parameters(), lr=GRU_CFG["lr"], weight_decay=GRU_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GRU_CFG["epochs"])

    net.train()
    for _ in range(GRU_CFG["epochs"]):
        opt.zero_grad()
        w = net(xt)
        y_hat = (w * pt).sum(dim=-1)
        mse = (((y_hat - yt) ** 2) * mt).sum() / denom
        kl_pos = (w * (torch.log(w.clamp(min=1e-8)) - log_prior)).sum(dim=-1)
        kl = (kl_pos * mt).sum() / denom
        (mse + lambda_kl * kl).backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_seq_gate(net, mu, sd, seq_X, seq_P, device):
    net.eval()
    with torch.no_grad():
        x = torch.tensor(((seq_X - mu) / sd).astype(np.float32), device=device).unsqueeze(0)
        w = net(x).squeeze(0).cpu().numpy()
    y_hat = (w * seq_P).sum(axis=-1)
    return w, y_hat


def run_locv(cache, vb_map, meta_map, runpos, prior_np: np.ndarray, lambda_kl: float, device):
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in cache:
                continue
            oof_train, test_pred = cache[(seed, tc)]
            train_ids = [c for c in CASE_SCOPE if c != tc]
            seqs_X, seqs_P, seqs_y = [], [], []
            for c in train_ids:
                seq = build_case_sequence(oof_train, c, vb_map, meta_map, runpos)
                if seq is not None:
                    seqs_X.append(seq[0]); seqs_P.append(seq[1]); seqs_y.append(seq[2])
            if len(seqs_X) < 5:
                continue

            net, mu_x, sd_x = train_seq_gate(seqs_X, seqs_P, seqs_y, lambda_kl, prior_np, device, seed)

            test_runs = sorted({r for m in ALL_MODELS for r in test_pred[m]})
            Xte, Pte, valid_runs = [], [], []
            for r in test_runs:
                p_vec = [test_pred[m].get(r) for m in ALL_MODELS]
                if any(p is None for p in p_vec) or (tc, r) not in vb_map:
                    continue
                p_arr = np.array(p_vec, dtype=np.float64)
                Xte.append(make_feature(p_arr, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(p_arr); valid_runs.append(r)
            if not Xte:
                continue

            w_te, y_te = predict_seq_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            for i, r in enumerate(valid_runs):
                rows.append({"seed": seed, "case": tc, "run": r, "observed": (tc, r) not in NON_OBSERVED_RUNS,
                            "y_true": vb_map[(tc, r)], "y_final": float(y_te[i])})
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames


def macro_rmse_df(df: pd.DataFrame) -> float:
    rs = [float(np.sqrt(mean_squared_error(g["y_true"], g["y_final"])))
          for _, g in df[df["observed"]].groupby("case") if len(g)]
    return float(np.mean(rs)) if rs else float("nan")


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I22" / "S1" / f"{ts}_seq_gating_full_pool"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I22_S1: Sequence GatingNet (causal GRU) on I16 16-model Full-Pool ===")
    log(f"ALL_MODELS ({N_BASE}): {ALL_MODELS}")
    log(f"tau={TAU_BEST}(fixed, I16_S1/S2 sweet spot) | lambda_kl arms={LAMBDA_ARMS} | GATE_IN_DIM={GATE_IN_DIM}")
    log(f"Reference: I16_S1 prior_E_sharper(raw)={I16_S1_RMSE}, oracle_16={ORACLE_16}")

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
    log(f"prior(tau={TAU_BEST}): {dict(zip(ALL_MODELS, prior_np.round(3)))}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for lam in LAMBDA_ARMS:
        arm_name = f"SeqGate_kl{lam}"
        log(f"\n[{arm_name}]")
        t0 = time_mod.time()
        seed_frames = run_locv(cache, vb_map, meta_map, runpos, prior_np, lam, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta = mu - I16_S1_RMSE
        log(f"  RMSE = {mu:.6f} ± {sd:.6f}  (Δ_I16_S1={delta:+.6f})  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"lambda_kl": lam, "rmse_mean": mu, "rmse_std": sd,
                             "seed_rmses": seed_rmses, "delta_i16_s1": delta}

        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = arm_name
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY ===")
    for arm, r in results.items():
        star = " <- best" if arm == best_arm else ""
        log(f"  {arm:16s} lambda_kl={r['lambda_kl']:.1f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I16_S1={r['delta_i16_s1']:+.6f}{star}")
    log(f"\n  I16_S1 prior_E_sharper(raw MLP gate) = {I16_S1_RMSE:.6f}")
    log(f"  I6_S4 참고(3-모델 pool, SeqGate NULL)  = 0.084378 (vs MLP 0.084386, Δ=-0.000008)")
    log(f"  oracle-16(상한)                        = {ORACLE_16:.6f}")

    plot_case_trajectories(pred_df, out / "figures", title="I22_S1: Sequence GatingNet (causal GRU) on Full-Pool")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    arms = list(results.keys())
    means = [results[a]["rmse_mean"] for a in arms]
    stds = [results[a]["rmse_std"] for a in arms]
    ax.bar(arms, means, yerr=stds, capsize=4, color="#4c72b0", alpha=0.85)
    ax.axhline(I16_S1_RMSE, color="red", ls="--", lw=1.3, label=f"I16_S1 MLP gate (raw) {I16_S1_RMSE:.6f}")
    ax.axhline(ORACLE_16, color="green", ls=":", lw=1.3, label=f"oracle-16 {ORACLE_16:.6f}")
    ax.set_ylabel("RMSE"); ax.set_title("I22_S1: lambda_kl arm comparison (causal GRU gate)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "arm_comparison.png", dpi=140, bbox_inches="tight")
    fig.savefig(out / "figures" / "arm_comparison.svg", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "experiment": "I22_S1_seq_gating_full_pool",
        "models": ALL_MODELS, "n_base": N_BASE, "tau": TAU_BEST, "gate_in_dim": GATE_IN_DIM,
        "results": results, "best_arm": best_arm,
        "i16_s1_ref": I16_S1_RMSE, "i6_s4_ref": 0.084378, "oracle_16": ORACLE_16,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
