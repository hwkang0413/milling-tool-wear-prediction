#!/usr/bin/env python3
"""B5_S2: Gating Meta-Learner — 학습형 base 결합 가중치 (ID-SWE의 학습 일반화)

[B5] ID-SWE(S1)는 disagreement의 *고정 규칙*으로 sequence vs ML 가중을 정한다.
본 S2는 그 가중을 **데이터로 학습**한다: 작은 게이팅 네트워크 g_θ가 각 run마다
5개 base 모델에 대한 볼록결합 가중치 w(t)(softmax, 합=1)를 출력하고
  y_final(t) = Σ_m w_m(t)·pred_m(t)
를 VB에 맞춰 MSE로 학습한다. → 각 VB 예측마다 모델별 가중치 w_m(t)를 그대로 기록.

Base 예측은 S1(ID-SWE)과 **동일한 nested-LOOCV OOF 기계**를 재사용해 공정 비교.
  - oof_train(14 train cases, leakage-free) → 게이팅 net 학습 데이터
  - test_pred(held-out case) → 학습된 net으로 w(t) 산출 → y_final

Control Variable(B class) 준수: 전 base AC+vT+vS+aS(mask=45)·MSE·19-dim,
LOCV-15 observed-VB, 5-seed. 게이팅 net loss=MSE.

산출물: per-run predictions.csv(base5 + w_* + y_final) + case별 weight stacked-area
trajectory + y_final VB trajectory.

Output: experiments/executions/B5/S2/{timestamp}_gating_meta_learner/
"""
from __future__ import annotations

import json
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
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ID-SWE(S1) 모듈에서 base-prediction 기계 + 상수 재사용 (동일 base로 공정 비교)
import run_B6_S1_inverse_disagreement_sequence_weighted_ensemble as s1  # noqa: E402

CASE_SCOPE        = s1.CASE_SCOPE
SENSORS           = s1.SENSORS
ALL_MODELS        = s1.ALL_MODELS          # [FeatGRU, FeatLSTM, XGBoost, RandomForest, SVR]
META_FEATURES     = s1.META_FEATURES
MASK_ALL          = s1.MASK_ALL            # 45 (AC+vT+vS+aS)
NON_OBSERVED_RUNS = s1.NON_OBSERVED_RUNS
SEEDS             = s1.SEEDS

GATE_CFG = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)


class GatingNet(nn.Module):
    """run별 feature → 5개 base에 대한 softmax 가중치(합=1)."""
    def __init__(self, in_dim: int, n_base: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_base),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(feat), dim=-1)


def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    """게이팅 net 입력: [5 base preds, D(std), run_norm, DOC, feed, material] = 10-dim."""
    D = float(np.std(preds))
    return np.concatenate([preds, [D, runpos], meta]).astype(np.float64)


def train_gate(X, P, y, device, seed):
    """X: feature(N,d) | P: base preds(N,n_base) | y: true VB(N,). 표준화는 X에만."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    n_base = P.shape[1]
    net = GatingNet(X.shape[1], n_base, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                           weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])
    xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt = torch.tensor(P, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        w = net(xt)
        y_hat = (w * pt).sum(dim=1)
        loss = ((y_hat - yt) ** 2).mean()       # 손실 정책: MSE
        loss.backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_gate(net, mu, sd, X, P, device):
    net.eval()
    with torch.no_grad():
        Xs = (X - mu) / sd
        w = net(torch.tensor(Xs, dtype=torch.float32, device=device)).cpu().numpy()
    y = (w * P).sum(axis=1)
    return w, y


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "B5" / "S2" / f"{ts}_gating_meta_learner"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== B5_S2: Gating Meta-Learner (learned base weights) ===")
    log(f"Base models: {ALL_MODELS} | sensors=AC+vT+vS+aS(mask={MASK_ALL}) | loss=MSE | seeds={SEEDS}")

    # ── Data (S1과 동일 준비) ──────────────────────────────────────────────────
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

    # vb / meta / run-position 맵
    vb_map   = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}; seq cases={len(seq_cases)}, input_dim={seq_input_dim}")
    t_total = time_mod.time()

    W_COLS = [f"w_{m}" for m in ALL_MODELS]
    seed_frames: dict[int, pd.DataFrame] = {}

    for seed in SEEDS:
        log(f"\n========== SEED {seed} ==========")
        t_seed = time_mod.time()
        rows = []
        for oi, tc in enumerate(CASE_SCOPE):
            if tc not in seq_cases:
                continue
            t0 = time_mod.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                oof_train, test_pred = s1.base_predictions_for_fold(
                    tc, seq_cases, seq_input_dim, ml_feat_dfs, device, seed)

            # --- build meta training set from OOF train preds ---
            common = set.intersection(*[set(oof_train[m].keys()) for m in ALL_MODELS])
            Xtr, Ptr, ytr = [], [], []
            for (c, r) in sorted(common):
                if (c, r) not in vb_map:
                    continue
                preds = np.array([oof_train[m][(c, r)] for m in ALL_MODELS], dtype=float)
                Xtr.append(make_feature(preds, runpos.get((c, r), 0.0), meta_map[c]))
                Ptr.append(preds); ytr.append(vb_map[(c, r)])
            if len(ytr) < 10:
                log(f"  tc={tc}: train rows too few ({len(ytr)}) — skip"); continue
            net, mu, sd = train_gate(np.array(Xtr), np.array(Ptr), np.array(ytr), device, seed)

            # --- predict held-out tc ---
            test_runs = [int(r) for r in seq_cases[tc]["runs"]
                         if all(int(r) in test_pred[m] for m in ALL_MODELS)]
            Xte, Pte = [], []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in ALL_MODELS], dtype=float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(preds)
            if not Xte:
                continue
            w_te, y_te = predict_gate(net, mu, sd, np.array(Xte), np.array(Pte), device)
            for i, r in enumerate(test_runs):
                rec = {"case": tc, "run": r,
                       "observed": (tc, r) not in NON_OBSERVED_RUNS,
                       "y_true": vb_map[(tc, r)], "y_final": float(y_te[i])}
                for j, m in enumerate(ALL_MODELS):
                    rec[f"{m}_pred"] = float(Pte[i][j])
                    rec[f"w_{m}"] = float(w_te[i][j])
                rows.append(rec)
            log(f"  [{oi+1}/{len(CASE_SCOPE)}] tc={tc:>2}  n_test={len(test_runs)}  [{time_mod.time()-t0:.0f}s]")
        seed_frames[seed] = pd.DataFrame(rows)
        log(f"  seed {seed} done [{time_mod.time()-t_seed:.0f}s]")

    # ── Aggregate (observed-VB macro RMSE) ──────────────────────────────────────
    def macro_rmse(df, col):
        rs = [float(np.sqrt(mean_squared_error(g["y_true"], g[col])))
              for _, g in df[df["observed"]].groupby("case") if len(g)]
        return float(np.mean(rs)) if rs else float("nan")

    seed_meta = [macro_rmse(seed_frames[s], "y_final") for s in SEEDS]
    seed_base = {m: [macro_rmse(seed_frames[s], f"{m}_pred") for s in SEEDS] for m in ALL_MODELS}
    seed_e0   = []
    for s in SEEDS:
        df = seed_frames[s].copy()
        df["E0_mean_pred"] = df[[f"{m}_pred" for m in ALL_MODELS]].mean(axis=1)
        seed_e0.append(macro_rmse(df, "E0_mean_pred"))

    def agg(v): return float(np.mean(v)), float(np.std(v))
    meta_mu, meta_sd = agg(seed_meta)
    log("\n=== SUMMARY: Observed-VB RMSE (5-seed mean ± std) ===")
    for m in ALL_MODELS:
        mu, sd = agg(seed_base[m]); log(f"  [base] {m:<14} {mu:.6f} ± {sd:.6f}")
    e0_mu, e0_sd = agg(seed_e0)
    log(f"  [ens]  E0_mean        {e0_mu:.6f} ± {e0_sd:.6f}")
    log(f"  [meta] Gating         {meta_mu:.6f} ± {meta_sd:.6f}  ⭐ (학습형 가중)")

    # ── Seed-averaged predictions ───────────────────────────────────────────────
    long = pd.concat(seed_frames.values(), ignore_index=True)
    num_cols = ["y_true", "y_final"] + [f"{m}_pred" for m in ALL_MODELS] + W_COLS
    avg = (long.groupby(["case", "run", "observed"], as_index=False)[num_cols]
           .mean().sort_values(["case", "run"]).reset_index(drop=True))
    avg.to_csv(out_dir / "metrics" / "predictions.csv", index=False)

    # ── Figure: weight stacked-area per case ────────────────────────────────────
    cases = sorted(avg["case"].unique())
    ncols = 5; nrows = int(np.ceil(len(cases) / ncols))
    colors = plt.cm.tab10(np.linspace(0, 1, len(ALL_MODELS)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for idx, c in enumerate(cases):
        ax = axes[idx // ncols][idx % ncols]
        d = avg[avg["case"] == c].sort_values("run")
        ax.stackplot(d["run"].to_numpy(int), *[d[f"w_{m}"] for m in ALL_MODELS],
                     labels=ALL_MODELS, colors=colors, alpha=0.85)
        ax.set_ylim(0, 1); ax.set_title(f"Case {c}", fontsize=10)
        ax.set_xlabel("run", fontsize=8); ax.set_ylabel("weight", fontsize=8)
        ax.tick_params(labelsize=7)
    for idx in range(len(cases), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(ALL_MODELS), fontsize=9, frameon=False)
    fig.suptitle("B5_S2 Gating Meta-Learner: per-run base weights (stacked, sum=1)", y=1.02, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "figures" / "weight_stacked_area.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "figures" / "weight_stacked_area.svg", bbox_inches="tight")
    plt.close(fig)

    # ── Figure: y_final VB trajectory per case ──────────────────────────────────
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for idx, c in enumerate(cases):
        ax = axes2[idx // ncols][idx % ncols]
        d = avg[avg["case"] == c].sort_values("run")
        runs = d["run"].to_numpy(int); obs = d["observed"].to_numpy(bool)
        yt = d["y_true"].to_numpy(float)
        ax.plot(runs, d["y_final"], "-", color="crimson", marker="o", markersize=3.5,
                linewidth=1.4, label="gating meta", zorder=4)
        ax.plot(runs[obs], yt[obs], "-", color="black", marker="o", markersize=4,
                linewidth=1.0, label="VB (observed)", zorder=5)
        if (~obs).any():
            ax.plot(runs[~obs], yt[~obs], "o", mfc="none", mec="gray", markersize=5,
                    linewidth=0, label="VB (interpolated)", zorder=5)
        ax.set_title(f"Case {c}", fontsize=10); ax.set_xlabel("run", fontsize=8)
        ax.set_ylabel("VB", fontsize=8); ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=6.5, loc="upper left")
    for idx in range(len(cases), nrows * ncols):
        axes2[idx // ncols][idx % ncols].axis("off")
    fig2.suptitle(f"B5_S2 Gating Meta-Learner — y_final RMSE={meta_mu:.6f}", fontsize=13)
    fig2.tight_layout(rect=[0, 0, 1, 0.97])
    fig2.savefig(out_dir / "figures" / "trajectory_gating_meta.png", dpi=140, bbox_inches="tight")
    fig2.savefig(out_dir / "figures" / "trajectory_gating_meta.svg", bbox_inches="tight")
    plt.close(fig2)

    # ── mean weight per base (overall) ──────────────────────────────────────────
    mean_w = {m: float(avg[f"w_{m}"].mean()) for m in ALL_MODELS}
    log("\nMean assigned weight per base (overall): "
        + "  ".join(f"{m}={mean_w[m]:.3f}" for m in ALL_MODELS))

    summary = {
        "experiment": "B5_S2_gating_meta_learner",
        "base_models": ALL_MODELS, "mask": MASK_ALL, "gate_cfg": GATE_CFG, "seeds": SEEDS,
        "meta_rmse": {"mean": meta_mu, "std": meta_sd, "seed_rmses": seed_meta},
        "base_rmse": {m: dict(zip(["mean", "std"], agg(seed_base[m]))) for m in ALL_MODELS},
        "e0_mean_rmse": {"mean": e0_mu, "std": e0_sd},
        "mean_weight_per_base": mean_w,
        "execution_dir": str(out_dir),
        "total_elapsed_s": time_mod.time() - t_total,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {time_mod.time()-t_total:.0f}s. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
