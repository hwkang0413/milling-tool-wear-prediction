#!/usr/bin/env python3
"""I6_S1 GatingNet 가중치 Trajectory 시각화.

각 LOCV fold에서 GatingNet이 test case의 각 run에 할당하는
모델별 softmax 가중치(w_LSTM, w_GRU, w_GPR)를 추출하여 시각화.

시각화:
  Fig 1: 15-case 그리드 (3×5)
    - x: run index, y_left: softmax weight (0~1), y_right: VB (mm)
    - 3개 line: LSTM(파랑), GRU(주황), GPR(초록)
    - VB ground truth: 회색 점선 (observed=채움, non-observed=열린 마커)
    - 하드케이스 (C1, C8, C12): 배경 강조

  Fig 2: 하드케이스(C1/C8/C12) 확대, 개별 페이지 품질

설정: prior_A[0.5,0.3,0.2], seed=2 (I6_S1 단일 best seed)

Output: experiments/analysis/{timestamp}_I6_weight_trajectory/figures/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── constants ─────────────────────────────────────────────────────────────────
CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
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
GATE_IN_DIM = N_BASE + 1 + 1 + len(META_FEATURES)

PRIOR_A    = [0.50, 0.30, 0.20]
LAMBDA_KL  = 1.0
GATE_CFG   = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)
VIZ_SEED   = 2  # best single seed from I6_S1 prior_A

I5_PREDS   = ROOT / "experiments/executions/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"

# visual
MODEL_COLORS = {"FeatLSTM": "#2E86AB", "FeatGRU": "#E8A838", "GPR": "#27AE60"}
MODEL_LABELS = {"FeatLSTM": "LSTM(a15)", "FeatGRU": "GRU(a25)", "GPR": "GPR(a10)"}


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


def train_gate(X: np.ndarray, P: np.ndarray, y: np.ndarray, device: torch.device):
    torch.manual_seed(VIZ_SEED); np.random.seed(VIZ_SEED)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = ((X - mu) / sd).astype(np.float32)

    net = GatingNet(GATE_IN_DIM, N_BASE, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    init_prior_bias(net, PRIOR_A)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                           weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])

    xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt = torch.tensor(P,  dtype=torch.float32, device=device)
    yt = torch.tensor(y,  dtype=torch.float32, device=device)
    log_prior = torch.log(torch.tensor(PRIOR_A, dtype=torch.float32, device=device) + 1e-8)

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
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map: dict[int, np.ndarray] = {}
    for r in proc_clean.itertuples(index=False):
        c = int(r.case)
        if c not in meta_map:
            meta_map[c] = np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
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


# ── weight extraction ─────────────────────────────────────────────────────────
def extract_weights(lookup: dict, vb_map: dict, meta_map: dict, runpos: dict,
                    device: torch.device) -> dict:
    """LOCV-15: 각 test case별 per-run GatingNet softmax weight 추출.

    Returns:
        {case: {"runs": [...], "weights": np.array(n_runs, 3),
                "vb_true": [...], "observed": [...]}}
    """
    print(f"  Extracting weights: prior_A={PRIOR_A}, seed={VIZ_SEED}, λ_KL={LAMBDA_KL}")
    result: dict = {}

    for tc in CASE_SCOPE:
        print(f"    case={tc:2d} ...", end="", flush=True)
        train_cases = [c for c in CASE_SCOPE if c != tc]

        # train matrix
        Xtr, Ptr, ytr = [], [], []
        for c in train_cases:
            runs = sorted(r for (cc, r) in vb_map if cc == c)
            for r in runs:
                p_vec = [lookup.get((VIZ_SEED, m, c, r)) for m in ALL_MODELS]
                if any(p is None for p in p_vec):
                    continue
                p_arr = np.array(p_vec, dtype=np.float32)
                Xtr.append(make_feature(p_arr, runpos.get((c, r), 0.0), meta_map[c]))
                Ptr.append(p_arr)
                ytr.append(vb_map[(c, r)])

        if len(ytr) < 10:
            print(" SKIP (too few train)")
            continue

        net, mu_x, sd_x = train_gate(
            np.array(Xtr, dtype=np.float64), np.array(Ptr, dtype=np.float32),
            np.array(ytr, dtype=np.float32), device)

        # test: extract weights
        test_runs = sorted(r for (cc, r) in vb_map if cc == tc)
        Xte, Pte, valid_runs = [], [], []
        for r in test_runs:
            p_vec = [lookup.get((VIZ_SEED, m, tc, r)) for m in ALL_MODELS]
            if any(p is None for p in p_vec):
                continue
            p_arr = np.array(p_vec, dtype=np.float32)
            Xte.append(make_feature(p_arr, runpos.get((tc, r), 0.0), meta_map[tc]))
            Pte.append(p_arr)
            valid_runs.append(r)

        if not Xte:
            print(" SKIP (no test)")
            continue

        net.eval()
        with torch.no_grad():
            Xs = ((np.array(Xte, dtype=np.float64) - mu_x) / (sd_x)).astype(np.float32)
            w  = net(torch.tensor(Xs, device=device)).cpu().numpy()  # (n_runs, 3)
            y_pred = (w * np.array(Pte, dtype=np.float32)).sum(axis=1)

        vb_true  = np.array([vb_map[(tc, r)] for r in valid_runs])
        observed = np.array([(tc, r) not in NON_OBSERVED_RUNS for r in valid_runs])

        obs_mask = observed
        if obs_mask.any():
            err = y_pred[obs_mask] - vb_true[obs_mask]
            rmse = float(np.sqrt((err ** 2).mean()))
        else:
            rmse = float("nan")

        result[tc] = {
            "runs":     valid_runs,
            "weights":  w,          # (n_runs, 3): [w_LSTM, w_GRU, w_GPR]
            "vb_true":  vb_true,
            "y_pred":   y_pred,
            "observed": observed,
            "rmse":     rmse,
        }
        print(f" RMSE={rmse:.4f}  w_mean=[{w.mean(0)[0]:.2f},{w.mean(0)[1]:.2f},{w.mean(0)[2]:.2f}]")

    return result


# ── plotting ──────────────────────────────────────────────────────────────────
def plot_weight_grid(weight_data: dict, out_dir: Path) -> None:
    """Fig 1: 15-case weight trajectory grid (3×5)."""
    cases = CASE_SCOPE  # 15 cases, skip 6
    n_col, n_row = 5, 3
    fig = plt.figure(figsize=(n_col * 4.5, n_row * 3.5))
    fig.suptitle(
        f"I6_S1 GatingNet Softmax Weight Trajectory per Case\n"
        f"(prior_A [LSTM={PRIOR_A[0]}, GRU={PRIOR_A[1]}, GPR={PRIOR_A[2]}], "
        f"seed={VIZ_SEED}, λ_KL={LAMBDA_KL})",
        fontsize=12, fontweight="bold", y=1.01)

    for idx, tc in enumerate(cases):
        ax = fig.add_subplot(n_row, n_col, idx + 1)
        ax2 = ax.twinx()

        if tc not in weight_data:
            ax.set_visible(False); ax2.set_visible(False)
            continue

        d = weight_data[tc]
        runs     = d["runs"]
        weights  = d["weights"]  # (n_runs, 3)
        vb_true  = d["vb_true"]
        observed = d["observed"]
        y_pred   = d["y_pred"]
        n_runs   = len(runs)
        x        = np.arange(n_runs)

        # background: hard case
        if tc in HARD_CASES:
            ax.set_facecolor("#FFF3E0")

        # VB ground truth on secondary axis
        ax2.plot(x[observed],  vb_true[observed],  "o", ms=4, color="gray",
                 alpha=0.7, zorder=2, label="VB obs")
        ax2.plot(x[~observed], vb_true[~observed], "o", ms=4, mfc="none",
                 mec="gray", alpha=0.6, zorder=2)
        ax2.plot(x, y_pred, "-", lw=1.0, color="gray", alpha=0.4, ls="--")
        ax2.set_ylabel("VB (mm)", fontsize=7, color="gray")
        ax2.tick_params(axis="y", labelsize=6, colors="gray")
        ax2.set_ylim(0, max(vb_true.max() * 1.3, 0.05))

        # weights on primary axis
        for mi, mname in enumerate(ALL_MODELS):
            ax.plot(x, weights[:, mi], "-o", ms=3.5, lw=1.6,
                    color=MODEL_COLORS[mname], label=MODEL_LABELS[mname], zorder=3)

        # prior reference lines
        for mi, mname in enumerate(ALL_MODELS):
            ax.axhline(PRIOR_A[mi], ls=":", lw=0.8, color=MODEL_COLORS[mname], alpha=0.5)

        # hard case: annotate Case 1 non-monotone info
        if tc == 1:
            ax.set_title(f"Case {tc} ⚠ non-mono | RMSE={d['rmse']:.3f}", fontsize=9,
                         color="red", fontweight="bold")
        elif tc in HARD_CASES:
            ax.set_title(f"Case {tc} ⚠ hard | RMSE={d['rmse']:.3f}", fontsize=9, color="darkorange")
        else:
            ax.set_title(f"Case {tc} | RMSE={d['rmse']:.3f}", fontsize=9)

        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(-0.5, n_runs - 0.5)
        ax.set_xlabel("Run index", fontsize=7)
        ax.set_ylabel("Softmax weight", fontsize=7)
        ax.tick_params(axis="both", labelsize=6)
        ax.grid(True, ls=":", alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(runs, fontsize=5, rotation=45)

        # mean weight annotation
        w_mean = weights.mean(0)
        ax.text(0.02, 0.97,
                f"⊘LSTM={w_mean[0]:.2f} GRU={w_mean[1]:.2f} GPR={w_mean[2]:.2f}",
                transform=ax.transAxes, fontsize=6, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    # legend (shared)
    handles = [plt.Line2D([0],[0], color=MODEL_COLORS[m], lw=2,
                           label=MODEL_LABELS[m]) for m in ALL_MODELS]
    handles += [
        plt.Line2D([0],[0], color="gray", lw=1, ls=":", label="Prior level"),
        plt.Line2D([0],[0], color="gray", marker="o", ms=4, lw=0, label="VB observed"),
        plt.Line2D([0],[0], color="gray", marker="o", ms=4, lw=0,
                   markerfacecolor="none", label="VB interpolated"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               fontsize=8, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout()
    path = out_dir / "weight_trajectory_grid.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_hard_cases(weight_data: dict, out_dir: Path) -> None:
    """Fig 2: 하드케이스(C1/C8/C12) 확대."""
    hard = [c for c in HARD_CASES if c in weight_data]
    if not hard:
        return

    fig, axes = plt.subplots(1, len(hard), figsize=(len(hard) * 5.5, 4.5), sharey=False)
    if len(hard) == 1:
        axes = [axes]

    fig.suptitle(f"Hard Cases — GatingNet Weight Trajectory (seed={VIZ_SEED})",
                 fontsize=12, fontweight="bold")

    for ax, tc in zip(axes, sorted(hard)):
        d = weight_data[tc]
        runs     = d["runs"]
        weights  = d["weights"]
        vb_true  = d["vb_true"]
        observed = d["observed"]
        y_pred   = d["y_pred"]
        x        = np.arange(len(runs))
        ax2 = ax.twinx()

        for mi, mname in enumerate(ALL_MODELS):
            ax.fill_between(x, 0, weights[:, mi],
                            alpha=0.15, color=MODEL_COLORS[mname])
            ax.plot(x, weights[:, mi], "-o", ms=5, lw=2.0,
                    color=MODEL_COLORS[mname], label=MODEL_LABELS[mname])
            ax.axhline(PRIOR_A[mi], ls=":", lw=1.0, color=MODEL_COLORS[mname], alpha=0.6)

        ax2.plot(x[observed],  vb_true[observed],  "ks", ms=5, label="VB obs", zorder=5)
        ax2.plot(x[~observed], vb_true[~observed], "ks", ms=5, mfc="none", zorder=5)
        ax2.plot(x, y_pred, "-", color="gray", lw=1.2, alpha=0.6, label="GatingNet pred")
        ax2.set_ylabel("VB (mm)", fontsize=9)
        ax2.tick_params(axis="y", labelsize=8)

        title = f"Case {tc}" + (" (non-monotone VB)" if tc == 1 else "")
        ax.set_title(f"{title}\nRMSE={d['rmse']:.4f}", fontsize=10)
        ax.set_xlabel("Run index", fontsize=9)
        ax.set_ylabel("Softmax weight", fontsize=9)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks(x); ax.set_xticklabels(runs, fontsize=8)
        ax.grid(True, ls=":", alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")

        # annotate dominant model per run
        dom_idx = weights.argmax(axis=1)
        for i, di in enumerate(dom_idx):
            mname = ALL_MODELS[di]
            ax.annotate(mname[:3], xy=(x[i], weights[i, di] + 0.02),
                        fontsize=6, ha="center", color=MODEL_COLORS[mname], alpha=0.7)

    fig.tight_layout()
    path = out_dir / "weight_trajectory_hard_cases.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_weight_heatmap(weight_data: dict, out_dir: Path) -> None:
    """Fig 3: 모델별 평균 가중치 히트맵 (case × model)."""
    cases_with_data = [c for c in CASE_SCOPE if c in weight_data]
    w_mean_matrix = np.array([weight_data[c]["weights"].mean(0) for c in cases_with_data])
    # shape: (n_cases, 3)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(w_mean_matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels([MODEL_LABELS[m] for m in ALL_MODELS], fontsize=10)
    ax.set_yticks(range(len(cases_with_data)))
    ax.set_yticklabels([f"Case {c}{'*' if c in HARD_CASES else ''}"
                        for c in cases_with_data], fontsize=9)
    ax.set_title("GatingNet Mean Weight per Case (prior_A, seed=2)\n"
                 "* = hard case (C1/C8/C12)", fontsize=10)
    plt.colorbar(im, ax=ax, label="Softmax weight")

    # text annotations
    for i in range(len(cases_with_data)):
        for j in range(3):
            val = w_mean_matrix[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color="black" if 0.2 < val < 0.8 else "white")

    # prior reference line annotation
    ax.axhline(-0.5, color="k", lw=0.3)
    prior_text = f"Prior: {[f'{p:.2f}' for p in PRIOR_A]}"
    ax.set_xlabel(prior_text, fontsize=9)

    fig.tight_layout()
    path = out_dir / "weight_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/analysis" / f"{ts}_I6_weight_trajectory"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print(f"=== I6_S1 Weight Trajectory Visualization ===")
    print(f"  prior_A={PRIOR_A}  seed={VIZ_SEED}  λ_KL={LAMBDA_KL}")

    # load
    print("\n[1/3] Loading data...")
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
    print(f"  Device: {device}")

    # extract weights
    print("\n[2/3] Training GatingNet per LOCV fold and extracting weights...")
    weight_data = extract_weights(lookup, vb_map, meta_map, runpos, device)

    # plot
    print("\n[3/3] Plotting...")
    plot_weight_grid(weight_data, out / "figures")
    plot_hard_cases(weight_data, out / "figures")
    plot_weight_heatmap(weight_data, out / "figures")

    # summary stats
    print("\n  Case-level mean weights [LSTM, GRU, GPR] + RMSE:")
    print(f"  {'Case':>5} {'RMSE':>8}  {'LSTM':>6} {'GRU':>6} {'GPR':>6}  dominant")
    for tc in CASE_SCOPE:
        if tc not in weight_data:
            continue
        d = weight_data[tc]
        wm = d["weights"].mean(0)
        dom = ALL_MODELS[int(wm.argmax())]
        tag = " ⚠" if tc in HARD_CASES else ""
        print(f"  {tc:>5} {d['rmse']:>8.4f}  {wm[0]:>6.3f} {wm[1]:>6.3f} {wm[2]:>6.3f}  {dom}{tag}")

    print(f"\nDone → {out}")


if __name__ == "__main__":
    main()
