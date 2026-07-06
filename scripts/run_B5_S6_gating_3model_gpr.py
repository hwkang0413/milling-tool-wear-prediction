#!/usr/bin/env python3
"""B5_S6: GatingNet 3-model (FeatLSTM / XGBoost / GPR) + KL prior [0.6, 0.3, 0.1].

B5_S5 best arm=kl_1.0(5모델)의 후속 — base set을 FeatLSTM+XGBoost+GPR로 압축.
  - FeatLSTM, XGBoost : B5 base cache 재사용(disk)
  - GPR               : Matern(1.5)+White kernel, nested LOCV 신규 계산(fixed seed=0, ~7분)
  - Prior             : [FeatLSTM=0.6, XGBoost=0.3, GPR=0.1]
  - 단일 arm          : kl_1.0  (λ=1.0, B5_S5 best λ 그대로 유지)

통제변수: B5_S5와 동일 (base·sensor·GatingNet HPO·LOCV·loss=MSE).
참고선: B5_S5 kl_1.0 0.088492, E1_static 0.090741.

Output: experiments/executions/B5/S6/{timestamp}_gating_3model_gpr/
"""
from __future__ import annotations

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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_B6_S1_inverse_disagreement_sequence_weighted_ensemble as s1  # noqa: E402
from scripts._artifacts import plot_case_trajectories  # noqa: E402

CACHE_PATH = ROOT / "experiments/executions/B5/.cache/base_pred_cache.pkl"
GPR_SEED   = 0   # GPR는 결정적 — 고정 seed로 1회 계산 후 GatingNet 전 seed 공유

ALL_MODELS  = ["FeatLSTM", "XGBoost", "GPR"]
N_BASE      = len(ALL_MODELS)
PRIOR_VEC   = [0.6, 0.3, 0.1]   # FeatLSTM, XGBoost, GPR

CASE_SCOPE        = s1.CASE_SCOPE
SEEDS             = s1.SEEDS
NON_OBSERVED_RUNS = s1.NON_OBSERVED_RUNS
META_FEATURES     = s1.META_FEATURES
MASK_ALL          = s1.MASK_ALL

LAMBDA_KL = 1.0
GATE_CFG  = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)

REF = {"B5_S5_kl_1.0": 0.088492, "E1_static": 0.090741}


# ── GPR helpers ────────────────────────────────────────────────────────────────
def make_gpr() -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-2)
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=2, random_state=GPR_SEED)


def predict_gpr(train_df: pd.DataFrame, test_df: pd.DataFrame,
                feature_cols: list[str]) -> dict[int, float]:
    sc   = StandardScaler()
    Xtr  = sc.fit_transform(train_df[feature_cols].values)
    Xte  = sc.transform(test_df[feature_cols].values)
    ytr  = train_df["VB"].values
    m    = make_gpr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr, ytr)
        preds = np.clip(m.predict(Xte), 0.0, None)
    return {int(r): float(p) for r, p in zip(test_df["run"].to_numpy(int), preds)}


# ── Build 3-model nested-LOCV cache ──────────────────────────────────────────
def build_s6_cache(base_cache: dict, feat_df: pd.DataFrame,
                   feat_cols: list[str], log_fn) -> dict:
    """(seed, tc) → (oof_train, test_pred) for [FeatLSTM, XGBoost, GPR].

    FeatLSTM/XGBoost: 기존 B5 base cache 에서 추출.
    GPR:              nested LOCV 신규 계산(GPR_SEED=0, 1회).
    반환 cache는 모든 SEEDS에 동일한 GPR 예측을 공유한다.
    """
    # GPR nested LOCV: 15 outer fold × (14 inner + 1 final)
    log_fn("  [GPR] Computing nested LOCV predictions "
           f"(seed={GPR_SEED}, 15 outer × 14 inner + 15 final)...")
    gpr_oof:  dict[int, dict[tuple[int, int], float]] = {tc: {} for tc in CASE_SCOPE}
    gpr_test: dict[int, dict[int, float]]             = {tc: {} for tc in CASE_SCOPE}

    t0, total = time_mod.time(), len(CASE_SCOPE)
    for i, tc in enumerate(CASE_SCOPE, 1):
        train_pool = [c for c in CASE_SCOPE if c != tc]

        # inner LOCV — OOF predictions for the 14 train cases
        for ic in train_pool:
            inner_train = [c for c in train_pool if c != ic]
            tr_df = feat_df[feat_df["case_id"].isin(inner_train)]
            te_df = feat_df[feat_df["case_id"] == ic].sort_values("run")
            if tr_df.empty or te_df.empty:
                continue
            for r, p in predict_gpr(tr_df, te_df, feat_cols).items():
                gpr_oof[tc][(ic, r)] = p

        # final — predict held-out tc
        tr_df = feat_df[feat_df["case_id"].isin(train_pool)]
        te_df = feat_df[feat_df["case_id"] == tc].sort_values("run")
        if not tr_df.empty and not te_df.empty:
            gpr_test[tc] = predict_gpr(tr_df, te_df, feat_cols)

        elapsed = time_mod.time() - t0
        eta = elapsed / i * (total - i)
        log_fn(f"  [GPR] fold {i:2d}/{total}  tc={tc:2d}  "
               f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")

    # Assemble final cache for all seeds
    cache: dict = {}
    for seed in SEEDS:
        for tc in CASE_SCOPE:
            existing = base_cache.get((seed, tc))
            if existing is None:
                continue
            oof_old, test_old = existing
            oof_3: dict[str, dict] = {
                "FeatLSTM": oof_old["FeatLSTM"],
                "XGBoost":  oof_old["XGBoost"],
                "GPR":      gpr_oof[tc],
            }
            test_3: dict[str, dict] = {
                "FeatLSTM": test_old["FeatLSTM"],
                "XGBoost":  test_old["XGBoost"],
                "GPR":      gpr_test[tc],
            }
            cache[(seed, tc)] = (oof_3, test_3)
    return cache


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
    D = float(np.std(preds))
    return np.concatenate([preds, [D, runpos], meta]).astype(np.float64)


def train_gate(X: np.ndarray, P: np.ndarray, y: np.ndarray,
               prior: torch.Tensor, device, seed: int):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd

    net = GatingNet(X.shape[1], N_BASE, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                           weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])

    xt  = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt  = torch.tensor(P,  dtype=torch.float32, device=device)
    yt  = torch.tensor(y,  dtype=torch.float32, device=device)
    log_prior = torch.log(prior + 1e-8).unsqueeze(0).to(device)

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        w = net(xt)
        y_hat = (w * pt).sum(dim=1)
        mse = ((y_hat - yt) ** 2).mean()
        kl  = F.kl_div(log_prior.expand_as(w), w.clamp(min=1e-8), reduction="batchmean")
        loss = mse + LAMBDA_KL * kl
        loss.backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_gate(net, mu, sd, X, P, device):
    net.eval()
    with torch.no_grad():
        Xs = (X - mu) / sd
        w  = net(torch.tensor(Xs, dtype=torch.float32, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


# ── LOCV loop ─────────────────────────────────────────────────────────────────
def run_locv(s6_cache: dict, vb_map: dict, meta_map: dict,
             runpos: dict, prior: torch.Tensor, device) -> dict[int, pd.DataFrame]:
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in s6_cache:
                continue
            oof_train, test_pred = s6_cache[(seed, tc)]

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

            net, mu_x, sd_x = train_gate(np.array(Xtr), np.array(Ptr), np.array(ytr),
                                          prior, device, seed)

            test_runs = [r for r in test_pred[ALL_MODELS[0]]
                         if all(r in test_pred[m] for m in ALL_MODELS)]
            Xte, Pte = [], []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in ALL_MODELS], float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(preds)
            if not Xte:
                continue

            w_te, y_te = predict_gate(net, mu_x, sd_x,
                                       np.array(Xte), np.array(Pte), device)
            for i, r in enumerate(test_runs):
                rec = {"case": tc, "run": r,
                       "observed": (tc, r) not in NON_OBSERVED_RUNS,
                       "y_true": vb_map[(tc, r)], "y_final": float(y_te[i])}
                for j, m in enumerate(ALL_MODELS):
                    rec[f"w_{m}"] = float(w_te[i][j])
                rows.append(rec)
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames


def macro_rmse_df(df: pd.DataFrame) -> float:
    rs = [float(np.sqrt(mean_squared_error(g["y_true"], g["y_final"])))
          for _, g in df[df["observed"]].groupby("case") if len(g)]
    return float(np.mean(rs)) if rs else float("nan")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/B5/S6" / f"{ts}_gating_3model_gpr"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== B5_S6: GatingNet 3-model (FeatLSTM/XGBoost/GPR) + KL prior ===")
    log(f"ALL_MODELS={ALL_MODELS}")
    log(f"PRIOR={PRIOR_VEC}  λ_kl={LAMBDA_KL}")

    # ── Data ────────────────────────────────────────────────────────────────────
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + s1.SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = s1.preprocess(process_df)
    full_cache, first_run = s1.build_full_raw_cache(signal_df, proc_clean)

    # GPR feature dataframe (MASK_ALL=45, AC+vT+vS+aS, same as XGBoost)
    gpr_feat_df, gpr_feat_cols = s1.build_feat_df_for_mask(
        full_cache, first_run, proc_clean, s1.label_to_mask("AC+vT+vS+aS"))

    vb_map   = {(int(r.case), int(r.run)): float(r.VB)
                for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | GPR feature dim={len(gpr_feat_cols)}")

    # ── Load B5 base cache ──────────────────────────────────────────────────────
    t0 = time_mod.time()
    if not CACHE_PATH.exists():
        log("ERROR: B5 base cache not found. Run scripts/run_B5_precompute_base_cache.py first.")
        return
    log(f"\n[1/2] Loading B5 base cache...")
    with open(CACHE_PATH, "rb") as f:
        base_cache = pickle.load(f)
    log(f"  loaded {len(base_cache)} entries [{time_mod.time()-t0:.1f}s]")

    # ── Build 3-model cache (FeatLSTM+XGBoost from disk, GPR computed) ─────────
    log(f"\n[2/2] Building 3-model cache + running LOCV...")
    s6_cache = build_s6_cache(base_cache, gpr_feat_df, gpr_feat_cols, log)

    # ── GatingNet LOCV ──────────────────────────────────────────────────────────
    log(f"\n  GatingNet LOCV (5 seeds × 15 folds, λ_kl={LAMBDA_KL})...")
    t_gate  = time_mod.time()
    prior   = torch.tensor(PRIOR_VEC, dtype=torch.float32)
    seed_frames = run_locv(s6_cache, vb_map, meta_map, runpos, prior, device)

    seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
    mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
    log(f"  RMSE = {mu:.6f} ± {sd:.6f}  [GatingNet: {time_mod.time()-t_gate:.0f}s]")

    # ── Save predictions (seed-averaged) ───────────────────────────────────────
    long = pd.concat(seed_frames.values(), ignore_index=True)
    num_cols = ["y_true", "y_final"] + [f"w_{m}" for m in ALL_MODELS]
    pred_df = (long.groupby(["case", "run", "observed"], as_index=False)[num_cols]
               .mean().sort_values(["case", "run"]).reset_index(drop=True))
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    # ── Summary ─────────────────────────────────────────────────────────────────
    log("\n=== SUMMARY ===")
    log(f"  B5_S6 kl_1.0        {mu:.6f} ± {sd:.6f}  (3-model GPR prior=[0.6,0.3,0.1])")
    log(f"  B5_S5 kl_1.0        {REF['B5_S5_kl_1.0']:.6f}  (5-model FeatLSTM prior=0.5)")
    log(f"  E1_static            {REF['E1_static']:.6f}  (reference)")
    log(f"  Δ vs B5_S5 kl_1.0:  {mu - REF['B5_S5_kl_1.0']:+.6f}")
    log(f"  Δ vs E1_static:      {mu - REF['E1_static']:+.6f}")

    # ── Figures ─────────────────────────────────────────────────────────────────
    # Fig 1: weight distribution (bar)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    obs_df = pred_df[pred_df["observed"]]
    mean_ws = [obs_df[f"w_{m}"].mean() for m in ALL_MODELS]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    axes[0].bar(ALL_MODELS, mean_ws, color=colors, alpha=0.85)
    for i, (m, w, p) in enumerate(zip(ALL_MODELS, mean_ws, PRIOR_VEC)):
        axes[0].axhline(p, ls="--", color=colors[i], lw=1.0, alpha=0.5)
        axes[0].text(i, w + 0.005, f"{w:.3f}", ha="center", fontsize=10)
    axes[0].set_ylabel("Mean weight (observed runs)"); axes[0].set_ylim(0, 0.75)
    axes[0].set_title("B5_S6: Mean GatingNet weight vs prior")
    axes[0].grid(axis="y", alpha=0.3)

    # Fig 1b: per-run weight boxplot
    w_data = [obs_df[f"w_{m}"].dropna().values for m in ALL_MODELS]
    bp = axes[1].boxplot(w_data, tick_labels=ALL_MODELS, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    for i, p in enumerate(PRIOR_VEC):
        axes[1].axhline(p, ls="--", color=colors[i], lw=1.0, alpha=0.5, label=f"prior {ALL_MODELS[i]}={p}")
    axes[1].set_ylabel("per-run weight"); axes[1].set_title("Weight distribution (observed)")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(f"B5_S6: GatingNet 3-model (kl_1.0)  RMSE={mu:.6f}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_weight_distribution.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figures" / "01_weight_distribution.svg", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: trajectory (3×5 grid)
    long_for_traj = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
    long_for_traj["model"] = "kl_1.0"
    long_for_traj["seed"] = 0
    plot_case_trajectories(long_for_traj, out / "figures", title="B5_S6 kl_1.0 (3-model GPR)")

    # ── Log & JSON ──────────────────────────────────────────────────────────────
    (out / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    import json
    (out / "metrics" / "summary.json").write_text(json.dumps({
        "experiment": "B5_S6", "arm": "kl_1.0", "lambda_kl": LAMBDA_KL,
        "models": ALL_MODELS, "prior": PRIOR_VEC,
        "rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses,
        "ref_B5_S5_kl_1.0": REF["B5_S5_kl_1.0"], "ref_E1_static": REF["E1_static"],
    }, indent=2), encoding="utf-8")

    total_elapsed = time_mod.time() - t0
    log(f"\nDone in {total_elapsed:.0f}s → {out}")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
