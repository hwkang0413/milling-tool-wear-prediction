#!/usr/bin/env python3
"""I6_S4: Sequence GatingNet — per-run MLP → run-sequence GRU meta-learner.

S3 발견: I6_S1 per-run MLP gate는 15-case 전체에서 weights ≈ prior로 고정.
원인: 단일 run에는 케이스 식별 단서(meta)뿐 → Case 1(비단조)을 Case 9(동일 meta)와 구분 불가.

해법: gate 자체를 run-sequence 모델(단방향 GRU)로 교체.
  - 입력 per-run x_t = [p_LSTM, p_GRU, p_GPR, std(p), runpos, DOC, feed, material] (8-dim, S1 동일)
  - 단방향 GRU(hidden=32) → Linear(→3) → per-timestep softmax w_t
  - w_t는 runs 1…t만 사용(forward GRU) → 인과적, leakage-free
  - ŷ_t = Σ_m w_m(t)·p_m(t)
  - 손실 = MSE + λ_kl·KL(w_t‖prior),  prior_A[0.50,0.30,0.20]
  - λ 스윕: {0.3, 0.5, 1.0}  (GRU 과적합 위험↑ → 더 약한 KL도 탐색)

Base 예측: I5_S1 predictions.csv 재사용 (모델 재학습 없음).
5-seed LOCV-15, observed-VB-only RMSE.

참고선:
  I6_S1 prior_A (MLP gate) : 0.084386
  equal_weight (1/3)        : 0.084987
  B5_S5 kl_1.0              : 0.088492
  SOTA                      : 0.0783

Output: experiments/executions/I6/S4/{timestamp}_sequence_gating/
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
HARD_CASES    = {1, 8, 12}

ALL_MODELS = ["FeatLSTM", "FeatGRU", "GPR"]
MODEL_ARMS = {"FeatLSTM": "NoiseAug_a15", "FeatGRU": "NoiseAug_a25", "GPR": "NoiseAug_a10"}
N_BASE     = len(ALL_MODELS)
GATE_IN_DIM = N_BASE + 1 + 1 + len(META_FEATURES)   # 8

PRIOR_A     = [0.50, 0.30, 0.20]   # LSTM, GRU, GPR
LAMBDA_ARMS = [0.3, 0.5, 1.0]
GRU_CFG     = dict(hidden=32, layers=1, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.2)
VIZ_SEED    = 2

I5_PREDS   = ROOT / "experiments/executions/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"
REF = {
    "I6_S1_MLP_kl1.0":   0.084386,
    "equal_weight":      0.084987,
    "I5_FeatLSTM_a15":   0.088379,
    "B5_S5_kl_1.0":      0.088492,
    "SOTA":              0.0783,
}

MODEL_COLORS = {"FeatLSTM": "#2E86AB", "FeatGRU": "#E8A838", "GPR": "#27AE60"}
MODEL_LABELS = {"FeatLSTM": "LSTM(a15)", "FeatGRU": "GRU(a25)", "GPR": "GPR(a10)"}


# ── Sequence GatingNet ────────────────────────────────────────────────────────
class SeqGatingNet(nn.Module):
    """단방향 GRU meta-learner. 입력 (B,T,in_dim) → per-timestep softmax (B,T,n_base)."""

    def __init__(self, in_dim: int, n_base: int, hidden: int,
                 layers: int, dropout: float) -> None:
        super().__init__()
        self.gru  = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)              # (B,T,hidden) — forward only, h_t = f(x_1..x_t)
        h = self.drop(h)
        return torch.softmax(self.head(h), dim=-1)


def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    """I6_S1과 동일: [p..., std(p), runpos, meta]."""
    return np.concatenate([preds, [float(np.std(preds)), runpos], meta]).astype(np.float64)


def init_prior_bias(net: SeqGatingNet, prior: list[float]) -> None:
    """출력 Linear bias → log(prior)-mean → 초기 softmax ≈ prior."""
    with torch.no_grad():
        lp = np.log(np.array(prior, dtype=np.float32) + 1e-8)
        net.head.bias.copy_(torch.tensor(lp - lp.mean()))


# ── data helpers (I6_S1과 동일) ──────────────────────────────────────────────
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
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map: dict[int, np.ndarray] = {}
    for r in proc_clean.itertuples(index=False):
        c = int(r.case)
        if c not in meta_map:
            meta_map[c] = np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES],
                                   dtype=np.float32)
    runpos: dict[tuple, float] = {}
    for c in CASE_SCOPE:
        rs = sorted(r for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0
    return vb_map, meta_map, runpos


def build_pred_lookup(i5_df: pd.DataFrame) -> dict:
    lookup: dict = {}
    for row in i5_df.itertuples(index=False):
        lookup[(int(row.seed), str(row.model_name), int(row.case), int(row.run))] = float(row.vb_pred)
    return lookup


# ── sequence construction ─────────────────────────────────────────────────────
def build_case_sequence(c: int, seed: int, lookup: dict, vb_map: dict,
                        meta_map: dict, runpos: dict):
    """한 케이스 → (X(T,8), P(T,3), y(T,), runs[T])  — 모든 valid run(보간 포함)."""
    runs = sorted(r for (cc, r) in vb_map if cc == c)
    Xc, Pc, yc, rc = [], [], [], []
    for r in runs:
        p_vec = [lookup.get((seed, m, c, r)) for m in ALL_MODELS]
        if any(p is None for p in p_vec):
            continue
        p_arr = np.array(p_vec, dtype=np.float64)
        Xc.append(make_feature(p_arr, runpos.get((c, r), 0.0), meta_map[c]))
        Pc.append(p_arr)
        yc.append(vb_map[(c, r)])
        rc.append(r)
    if not yc:
        return None
    return np.array(Xc), np.array(Pc), np.array(yc, dtype=np.float64), rc


def pad_batch(seqs_X, seqs_P, seqs_y, mu, sd):
    """가변 길이 시퀀스 → (n,T,·) 패딩 + mask. 패딩은 trailing(인과성 보존)."""
    n = len(seqs_X)
    lengths = [len(s) for s in seqs_X]
    T = max(lengths)
    X = np.zeros((n, T, GATE_IN_DIM), dtype=np.float32)
    P = np.zeros((n, T, N_BASE),      dtype=np.float32)
    y = np.zeros((n, T),              dtype=np.float32)
    m = np.zeros((n, T),              dtype=np.float32)
    for i, (sx, sp, sy) in enumerate(zip(seqs_X, seqs_P, seqs_y)):
        L = len(sx)
        X[i, :L] = ((sx - mu) / sd).astype(np.float32)
        P[i, :L] = sp.astype(np.float32)
        y[i, :L] = sy.astype(np.float32)
        m[i, :L] = 1.0
    return X, P, y, m


def train_seq_gate(seqs_X, seqs_P, seqs_y, lambda_kl: float,
                   prior: list[float], device: torch.device, seed: int):
    torch.manual_seed(seed); np.random.seed(seed)

    stacked = np.concatenate(seqs_X, axis=0)         # (sum_T, 8)
    mu, sd  = stacked.mean(0), stacked.std(0) + 1e-8

    X, P, y, mask = pad_batch(seqs_X, seqs_P, seqs_y, mu, sd)
    xt = torch.tensor(X, device=device)
    pt = torch.tensor(P, device=device)
    yt = torch.tensor(y, device=device)
    mt = torch.tensor(mask, device=device)
    log_prior = torch.log(torch.tensor(prior, dtype=torch.float32, device=device) + 1e-8)
    denom = mt.sum()

    net = SeqGatingNet(GATE_IN_DIM, N_BASE, GRU_CFG["hidden"],
                       GRU_CFG["layers"], GRU_CFG["dropout"]).to(device)
    init_prior_bias(net, prior)
    opt = torch.optim.Adam(net.parameters(), lr=GRU_CFG["lr"],
                           weight_decay=GRU_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GRU_CFG["epochs"])

    net.train()
    for _ in range(GRU_CFG["epochs"]):
        opt.zero_grad()
        w     = net(xt)                              # (n,T,3)
        y_hat = (w * pt).sum(dim=-1)                 # (n,T)
        mse   = (((y_hat - yt) ** 2) * mt).sum() / denom
        # KL(w || prior) per position = Σ w·(log w − log prior)
        kl_pos = (w * (torch.log(w.clamp(min=1e-8)) - log_prior)).sum(dim=-1)  # (n,T)
        kl     = (kl_pos * mt).sum() / denom
        (mse + lambda_kl * kl).backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_seq_gate(net, mu, sd, seq_X, seq_P, device):
    """단일 케이스 시퀀스 → (weights(T,3), y_pred(T,))."""
    net.eval()
    with torch.no_grad():
        Xs = ((seq_X - mu) / sd).astype(np.float32)[None]   # (1,T,8)
        w  = net(torch.tensor(Xs, device=device)).cpu().numpy()[0]   # (T,3)
    y_pred = (w * seq_P).sum(axis=1)
    return w, y_pred


# ── LOCV per arm ──────────────────────────────────────────────────────────────
def run_arm(lambda_kl: float, arm_name: str, lookup, vb_map, meta_map, runpos,
            device, log_fn, collect_weights_seed: int | None = None):
    log_fn(f"\n  --- arm: {arm_name}  λ_kl={lambda_kl}  prior_A={PRIOR_A} ---")
    all_rows: list[dict] = []
    weight_data: dict = {}

    for seed in SEEDS:
        seed_case_rmses: list[float] = []
        for tc in CASE_SCOPE:
            train_cases = [c for c in CASE_SCOPE if c != tc]

            seqs_X, seqs_P, seqs_y = [], [], []
            for c in train_cases:
                s = build_case_sequence(c, seed, lookup, vb_map, meta_map, runpos)
                if s is None:
                    continue
                seqs_X.append(s[0]); seqs_P.append(s[1]); seqs_y.append(s[2])
            if sum(len(s) for s in seqs_y) < 10:
                continue

            net, mu_x, sd_x = train_seq_gate(seqs_X, seqs_P, seqs_y,
                                             lambda_kl, PRIOR_A, device, seed)

            ts = build_case_sequence(tc, seed, lookup, vb_map, meta_map, runpos)
            if ts is None:
                continue
            seq_Xte, seq_Pte, seq_yte, te_runs = ts
            w_te, y_te = predict_seq_gate(net, mu_x, sd_x, seq_Xte, seq_Pte, device)

            valid_runs = np.array(te_runs)
            vb_true    = seq_yte.astype(np.float32)
            collect(all_rows, arm_name, seed, tc,
                    valid_runs, vb_true, y_te.astype(np.float32), NON_OBSERVED_RUNS)

            obs = np.array([(tc, r) not in NON_OBSERVED_RUNS for r in te_runs])
            if obs.any():
                err = y_te[obs] - vb_true[obs]
                seed_case_rmses.append(float(np.sqrt((err ** 2).mean())))

            if collect_weights_seed is not None and seed == collect_weights_seed:
                rmse_c = (float(np.sqrt(((y_te[obs] - vb_true[obs]) ** 2).mean()))
                          if obs.any() else float("nan"))
                weight_data[tc] = {
                    "runs": te_runs, "weights": w_te, "vb_true": vb_true,
                    "y_pred": y_te, "observed": obs, "rmse": rmse_c,
                }

        macro = float(np.mean(seed_case_rmses)) if seed_case_rmses else float("nan")
        log_fn(f"    seed={seed}: macro-RMSE(observed)={macro:.6f}")

    rows_df = pd.DataFrame(all_rows)
    met_df  = locv_metrics_from_predictions(rows_df)
    row     = met_df.iloc[0]
    return float(row["rmse_mean"]), float(row["rmse_std"]), all_rows, weight_data


# ── plotting ──────────────────────────────────────────────────────────────────
def plot_weight_grid(weight_data, out_dir, arm_name):
    fig = plt.figure(figsize=(5 * 4.5, 3 * 3.5))
    fig.suptitle(f"I6_S4 Sequence GatingNet — Softmax Weight Trajectory ({arm_name}, seed={VIZ_SEED})",
                 fontsize=12, fontweight="bold", y=1.01)
    for idx, tc in enumerate(CASE_SCOPE):
        ax = fig.add_subplot(3, 5, idx + 1); ax2 = ax.twinx()
        if tc not in weight_data:
            ax.set_visible(False); ax2.set_visible(False); continue
        d = weight_data[tc]
        x = np.arange(len(d["runs"]))
        if tc in HARD_CASES:
            ax.set_facecolor("#FFF3E0")
        obs = d["observed"]
        ax2.plot(x[obs],  d["vb_true"][obs],  "o", ms=4, color="gray", alpha=0.7)
        ax2.plot(x[~obs], d["vb_true"][~obs], "o", ms=4, mfc="none", mec="gray", alpha=0.6)
        ax2.plot(x, d["y_pred"], color="gray", lw=1.0, alpha=0.4, ls="--")
        ax2.set_ylabel("VB (mm)", fontsize=7, color="gray")
        ax2.tick_params(axis="y", labelsize=6, colors="gray")
        ax2.set_ylim(0, max(d["vb_true"].max() * 1.3, 0.05))
        for mi, mname in enumerate(ALL_MODELS):
            ax.plot(x, d["weights"][:, mi], "-o", ms=3.5, lw=1.6,
                    color=MODEL_COLORS[mname], label=MODEL_LABELS[mname])
            ax.axhline(PRIOR_A[mi], ls=":", lw=0.8, color=MODEL_COLORS[mname], alpha=0.5)
        wm = d["weights"].mean(0)
        ttl = f"Case {tc} | RMSE={d['rmse']:.3f}"
        if tc == 1:   ax.set_title(ttl + " ⚠non-mono", fontsize=9, color="red", fontweight="bold")
        elif tc in HARD_CASES: ax.set_title(ttl + " ⚠hard", fontsize=9, color="darkorange")
        else:         ax.set_title(ttl, fontsize=9)
        ax.set_ylim(-0.02, 1.05); ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_xlabel("Run index", fontsize=7); ax.set_ylabel("Softmax weight", fontsize=7)
        ax.tick_params(axis="both", labelsize=6); ax.grid(True, ls=":", alpha=0.3)
        ax.set_xticks(x); ax.set_xticklabels(d["runs"], fontsize=5, rotation=45)
        ax.text(0.02, 0.97, f"L={wm[0]:.2f} G={wm[1]:.2f} P={wm[2]:.2f}",
                transform=ax.transAxes, fontsize=6, va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))
    handles = [plt.Line2D([0],[0], color=MODEL_COLORS[m], lw=2, label=MODEL_LABELS[m]) for m in ALL_MODELS]
    handles += [plt.Line2D([0],[0], color="gray", lw=1, ls=":", label="Prior level"),
                plt.Line2D([0],[0], color="gray", marker="o", ms=4, lw=0, label="VB observed"),
                plt.Line2D([0],[0], color="gray", marker="o", ms=4, lw=0, mfc="none", label="VB interpolated")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    p = out_dir / "weight_trajectory_grid.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def plot_hard_cases(weight_data, out_dir):
    hard = sorted(c for c in HARD_CASES if c in weight_data)
    if not hard:
        return None
    fig, axes = plt.subplots(1, len(hard), figsize=(len(hard) * 5.5, 4.5))
    if len(hard) == 1:
        axes = [axes]
    fig.suptitle(f"I6_S4 Hard Cases — Sequence Gate Weight Trajectory (seed={VIZ_SEED})",
                 fontsize=12, fontweight="bold")
    for ax, tc in zip(axes, hard):
        d = weight_data[tc]; x = np.arange(len(d["runs"])); ax2 = ax.twinx()
        for mi, mname in enumerate(ALL_MODELS):
            ax.fill_between(x, 0, d["weights"][:, mi], alpha=0.15, color=MODEL_COLORS[mname])
            ax.plot(x, d["weights"][:, mi], "-o", ms=5, lw=2.0,
                    color=MODEL_COLORS[mname], label=MODEL_LABELS[mname])
            ax.axhline(PRIOR_A[mi], ls=":", lw=1.0, color=MODEL_COLORS[mname], alpha=0.6)
        obs = d["observed"]
        ax2.plot(x[obs],  d["vb_true"][obs],  "ks", ms=5)
        ax2.plot(x[~obs], d["vb_true"][~obs], "ks", ms=5, mfc="none")
        ax2.plot(x, d["y_pred"], color="gray", lw=1.2, alpha=0.6, label="pred")
        ax2.set_ylabel("VB (mm)", fontsize=9)
        title = f"Case {tc}" + (" (non-monotone VB)" if tc == 1 else "")
        ax.set_title(f"{title}\nRMSE={d['rmse']:.4f}", fontsize=10)
        ax.set_xlabel("Run index", fontsize=9); ax.set_ylabel("Softmax weight", fontsize=9)
        ax.set_ylim(-0.02, 1.05); ax.set_xticks(x); ax.set_xticklabels(d["runs"], fontsize=8)
        ax.grid(True, ls=":", alpha=0.3); ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p = out_dir / "weight_trajectory_hard_cases.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/I6/S4" / f"{ts}_sequence_gating"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I6_S4: Sequence GatingNet (run-sequence GRU meta-learner) ===")
    log(f"GRU_CFG: {GRU_CFG}  |  GATE_IN_DIM={GATE_IN_DIM}  |  λ arms: {LAMBDA_ARMS}")
    for k, v in REF.items():
        log(f"  REF {k:<18}: {v:.6f}")

    log("\n[1/3] Loading I5 predictions & process info...")
    raw = pd.read_csv(I5_PREDS)
    raw["model_name"] = raw["model"].str.split("::").str[0]
    raw["arm_label"]  = raw["model"].str.split("::").str[1]
    mask = pd.Series(False, index=raw.index)
    for m, a in MODEL_ARMS.items():
        mask |= (raw["model_name"] == m) & (raw["arm_label"] == a)
    lookup = build_pred_lookup(raw[mask].copy())

    proc_df    = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    proc_clean = preprocess(proc_df[proc_df["case"].isin(CASE_SCOPE)].copy())
    vb_map, meta_map, runpos = build_aux(proc_clean)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  Lookup: {len(lookup)} | vb_map: {len(vb_map)} | Device: {device}")

    log("\n[2/3] Running λ arms (5-seed LOCV-15)...")
    t0 = time_mod.time()
    arm_results: dict = {}
    all_pred_rows: list[dict] = []
    best_weight_data: dict = {}

    for lam in LAMBDA_ARMS:
        arm_name = f"SeqGate_kl{lam}"
        rmse_m, rmse_s, rows, wdata = run_arm(
            lam, arm_name, lookup, vb_map, meta_map, runpos, device, log,
            collect_weights_seed=VIZ_SEED)
        arm_results[arm_name] = {"lambda_kl": lam, "rmse_mean": rmse_m, "rmse_std": rmse_s}
        all_pred_rows.extend(rows)
        if wdata:
            best_weight_data[arm_name] = wdata
        d1 = rmse_m - REF["I6_S1_MLP_kl1.0"]
        log(f"  [{arm_name}] RMSE={rmse_m:.6f} ±{rmse_s:.6f}  Δ_S1(MLP)={d1:+.6f}")

    elapsed  = time_mod.time() - t0
    best_arm = min(arm_results, key=lambda k: arm_results[k]["rmse_mean"])
    best_rmse = arm_results[best_arm]["rmse_mean"]

    log(f"\n[3/3] Summary (elapsed={elapsed:.1f}s)  best={best_arm} RMSE={best_rmse:.6f}")
    log(f"\n  {'arm':<16} {'RMSE':>10} {'±std':>9} {'Δ_S1(MLP)':>11} {'Δ_SOTA':>9}")
    for n, r in arm_results.items():
        tag = " ← best" if n == best_arm else ""
        log(f"  {n:<16} {r['rmse_mean']:>10.6f} {r['rmse_std']:>9.6f}"
            f" {r['rmse_mean']-REF['I6_S1_MLP_kl1.0']:>+11.6f}"
            f" {r['rmse_mean']-REF['SOTA']:>+9.6f}{tag}")
    log(f"  {'I6_S1 MLP':<16} {REF['I6_S1_MLP_kl1.0']:>10.6f}   (reference)")
    log(f"  {'equal_weight':<16} {REF['equal_weight']:>10.6f}   (reference)")

    # ── artifacts ──────────────────────────────────────────────────────────────
    pred_df = save_predictions(all_pred_rows, out / "metrics")
    met_df  = locv_metrics_from_predictions(pred_df)
    met_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    log(f"  predictions.csv: {len(pred_df)} | locv_metrics.csv: {len(met_df)}")

    # arm comparison figure
    fig, ax = plt.subplots(figsize=(9, 5))
    names = list(arm_results.keys())
    means = [arm_results[n]["rmse_mean"] for n in names]
    stds  = [arm_results[n]["rmse_std"]  for n in names]
    colors = ["#27AE60" if n == best_arm else "#4C9BE8" for n in names]
    bars = ax.bar(names, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor="black")
    for k in ["I6_S1_MLP_kl1.0", "equal_weight", "SOTA"]:
        ax.axhline(REF[k], ls="--", lw=1.3, label=f"{k}: {REF[k]:.5f}")
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 2e-4, f"{m:.5f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("RMSE (LOCV-15, observed-VB)")
    ax.set_title("I6_S4: Sequence GatingNet — λ_KL sweep", fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_ylim(min(means + [REF["SOTA"]]) * 0.985, max(means) * 1.02)
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / "figures" / "arm_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # weight trajectories for best arm
    wd = best_weight_data.get(best_arm, {})
    if wd:
        g = plot_weight_grid(wd, out / "figures", best_arm)
        h = plot_hard_cases(wd, out / "figures")
        log(f"  weight figs: {g.name}" + (f", {h.name}" if h else ""))
        log("\n  Best-arm case-level mean weights [LSTM,GRU,GPR] + RMSE:")
        log(f"  {'Case':>5} {'RMSE':>8}  {'LSTM':>6} {'GRU':>6} {'GPR':>6}  dominant")
        for tc in CASE_SCOPE:
            if tc not in wd:
                continue
            wm = wd[tc]["weights"].mean(0); dom = ALL_MODELS[int(wm.argmax())]
            tag = " ⚠" if tc in HARD_CASES else ""
            log(f"  {tc:>5} {wd[tc]['rmse']:>8.4f}  {wm[0]:>6.3f} {wm[1]:>6.3f} {wm[2]:>6.3f}  {dom}{tag}")

    summary = {
        "experiment": "I6_S4",
        "architecture": "unidirectional GRU gate (causal)",
        "gru_cfg": GRU_CFG, "gate_in_dim": GATE_IN_DIM,
        "base_models": ALL_MODELS, "model_arms": MODEL_ARMS,
        "prior_A": PRIOR_A, "lambda_arms": LAMBDA_ARMS,
        "arm_results": arm_results, "best_arm": best_arm, "best_rmse": best_rmse,
        "ref": REF, "elapsed_s": round(elapsed, 1),
    }
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone → {out}")


if __name__ == "__main__":
    main()
