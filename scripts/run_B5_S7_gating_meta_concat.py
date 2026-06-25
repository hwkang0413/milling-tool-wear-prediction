#!/usr/bin/env python3
"""B5_S7: GatingNet 3-model + meta-concat final head.

B5_S6(kl_1.0, 3모델)의 후속 — meta feature를 stacked prediction에도 직접 concat.

arm 2종:
  kl_1.0            : y_hat = Σ(w_i·p_i)               [B5_S6 기준선]
  kl_1.0_meta_concat: y_hat = linear([Σ(w_i·p_i), meta]) [신규]

meta=[DOC, feed, material]은 GatingNet 입력(weight 계산)에 이미 사용되나,
meta_concat arm에서는 최종 예측 단계에도 직접 concatenate 되어
meta 정보가 direct additive correction 역할을 추가로 수행한다.

Loss = MSE + λ_kl·KL(w ‖ prior)  (w에만 KL, meta_head 파라미터에는 미적용)
통제변수: B5_S6과 동일 (3모델, prior=[0.6,0.3,0.1], λ=1.0, LOCV).

GPR 캐시: experiments/executions/B5/.cache/gpr_nested_pred_cache.pkl
  (없으면 자동 계산 ~7분 후 저장 → 재실행 즉시 로드)

Output: experiments/executions/B5/S7/{timestamp}_gating_meta_concat/
"""
from __future__ import annotations

import json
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
from scripts._artifacts import plot_case_trajectories                    # noqa: E402

B5_CACHE_PATH  = ROOT / "experiments/executions/B5/.cache/base_pred_cache.pkl"
GPR_CACHE_PATH = ROOT / "experiments/executions/B5/.cache/gpr_nested_pred_cache.pkl"
GPR_SEED       = 0

ALL_MODELS  = ["FeatLSTM", "XGBoost", "GPR"]
N_BASE      = 3
PRIOR_VEC   = [0.6, 0.3, 0.1]   # FeatLSTM, XGBoost, GPR
META_DIM    = 3                  # DOC, feed, material

CASE_SCOPE        = s1.CASE_SCOPE
SEEDS             = s1.SEEDS
NON_OBSERVED_RUNS = s1.NON_OBSERVED_RUNS
META_FEATURES     = s1.META_FEATURES

LAMBDA_KL = 1.0
GATE_CFG  = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)

ARMS = ["kl_1.0", "kl_1.0_meta_concat"]

REF = {"B5_S5_kl_1.0": 0.088492, "B5_S6_kl_1.0": 0.090616, "E1_static": 0.090741}


# ── GPR helpers ────────────────────────────────────────────────────────────────
def make_gpr() -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-2)
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=2, random_state=GPR_SEED)


def predict_gpr(train_df: pd.DataFrame, test_df: pd.DataFrame,
                feat_cols: list[str]) -> dict[int, float]:
    sc  = StandardScaler()
    Xtr = sc.fit_transform(train_df[feat_cols].values)
    Xte = sc.transform(test_df[feat_cols].values)
    ytr = train_df["VB"].values
    m   = make_gpr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr, ytr)
        preds = np.clip(m.predict(Xte), 0.0, None)
    return {int(r): float(p) for r, p in zip(test_df["run"].to_numpy(int), preds)}


def build_or_load_gpr_cache(feat_df: pd.DataFrame, feat_cols: list[str],
                             log_fn) -> dict:
    """GPR nested LOCV 캐시. 존재하면 즉시 로드, 없으면 계산 후 저장."""
    if GPR_CACHE_PATH.exists():
        log_fn(f"  GPR cache hit → {GPR_CACHE_PATH}")
        with open(GPR_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    log_fn(f"  GPR cache miss — computing (15 outer × 14 inner + 15 final fits, "
           f"seed={GPR_SEED})...")
    t0    = time_mod.time()
    total = len(CASE_SCOPE)
    gpr_oof:  dict[int, dict[tuple[int, int], float]] = {tc: {} for tc in CASE_SCOPE}
    gpr_test: dict[int, dict[int, float]]             = {tc: {} for tc in CASE_SCOPE}

    for i, tc in enumerate(CASE_SCOPE, 1):
        train_pool = [c for c in CASE_SCOPE if c != tc]

        for ic in train_pool:
            inner_train = [c for c in train_pool if c != ic]
            tr = feat_df[feat_df["case_id"].isin(inner_train)]
            te = feat_df[feat_df["case_id"] == ic].sort_values("run")
            if tr.empty or te.empty:
                continue
            for r, p in predict_gpr(tr, te, feat_cols).items():
                gpr_oof[tc][(ic, r)] = p

        tr = feat_df[feat_df["case_id"].isin(train_pool)]
        te = feat_df[feat_df["case_id"] == tc].sort_values("run")
        if not tr.empty and not te.empty:
            gpr_test[tc] = predict_gpr(tr, te, feat_cols)

        elapsed = time_mod.time() - t0
        eta     = elapsed / i * (total - i)
        log_fn(f"  [GPR] fold {i:2d}/{total}  tc={tc:2d}  "
               f"{elapsed:.1f}s elapsed  ETA={eta:.1f}s")

    cache = {"oof": gpr_oof, "test": gpr_test}
    GPR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GPR_CACHE_PATH, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    log_fn(f"  GPR cache saved → {GPR_CACHE_PATH}  [{time_mod.time()-t0:.1f}s]")
    return cache


def build_s7_cache(base_cache: dict, gpr_cache: dict) -> dict:
    """3-model (seed, tc) cache: FeatLSTM/XGBoost from B5, GPR from gpr_cache."""
    gpr_oof, gpr_test = gpr_cache["oof"], gpr_cache["test"]
    cache: dict = {}
    for seed in SEEDS:
        for tc in CASE_SCOPE:
            existing = base_cache.get((seed, tc))
            if existing is None:
                continue
            oof_old, test_old = existing
            cache[(seed, tc)] = (
                {"FeatLSTM": oof_old["FeatLSTM"],
                 "XGBoost":  oof_old["XGBoost"],
                 "GPR":      gpr_oof[tc]},
                {"FeatLSTM": test_old["FeatLSTM"],
                 "XGBoost":  test_old["XGBoost"],
                 "GPR":      gpr_test[tc]},
            )
    return cache


# ── GatingNet (base) ─────────────────────────────────────────────────────────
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


# ── GatingNet with meta-concat head ──────────────────────────────────────────
class GatingNetMetaConcat(nn.Module):
    """GatingNet + final linear head that sees [weighted_sum, meta].

    y_hat = head([ Σ(w_i·p_i), meta_0, meta_1, meta_2 ])
    """
    def __init__(self, in_dim: int, n_base: int, meta_dim: int,
                 hidden: int, dropout: float) -> None:
        super().__init__()
        self.gating = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_base),
        )
        self.head = nn.Linear(1 + meta_dim, 1)

    def forward(self, feat: torch.Tensor, pred: torch.Tensor,
                meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w        = torch.softmax(self.gating(feat), dim=-1)          # [N, n_base]
        y_stack  = (w * pred).sum(dim=-1, keepdim=True)              # [N, 1]
        y_concat = torch.cat([y_stack, meta], dim=-1)                # [N, 1+meta_dim]
        y_hat    = self.head(y_concat).squeeze(-1)                   # [N]
        return w, y_hat


# ── Feature helpers ───────────────────────────────────────────────────────────
def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    D = float(np.std(preds))
    return np.concatenate([preds, [D, runpos], meta]).astype(np.float64)


# ── Training ──────────────────────────────────────────────────────────────────
def train_base(X, P, y, prior, device, seed):
    """Standard GatingNet: y_hat = weighted sum of base predictions."""
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd

    net  = GatingNet(X.shape[1], N_BASE, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    opt  = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                            weight_decay=GATE_CFG["weight_decay"])
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])
    xt   = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt   = torch.tensor(P,  dtype=torch.float32, device=device)
    yt   = torch.tensor(y,  dtype=torch.float32, device=device)
    lp   = torch.log(prior + 1e-8).unsqueeze(0).to(device)

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        w     = net(xt)
        y_hat = (w * pt).sum(dim=1)
        mse   = ((y_hat - yt) ** 2).mean()
        kl    = F.kl_div(lp.expand_as(w), w.clamp(min=1e-8), reduction="batchmean")
        (mse + LAMBDA_KL * kl).backward()
        opt.step(); sch.step()
    return net, mu, sd


def train_meta_concat(X, P, M, y, prior, device, seed):
    """GatingNet + meta-concat head: y_hat = linear([weighted_sum, meta])."""
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd

    net = GatingNetMetaConcat(X.shape[1], N_BASE, META_DIM,
                               GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                           weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])
    xt  = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt  = torch.tensor(P,  dtype=torch.float32, device=device)
    mt  = torch.tensor(M,  dtype=torch.float32, device=device)
    yt  = torch.tensor(y,  dtype=torch.float32, device=device)
    lp  = torch.log(prior + 1e-8).unsqueeze(0).to(device)

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        w, y_hat = net(xt, pt, mt)
        mse = ((y_hat - yt) ** 2).mean()
        kl  = F.kl_div(lp.expand_as(w), w.clamp(min=1e-8), reduction="batchmean")
        (mse + LAMBDA_KL * kl).backward()
        opt.step(); sch.step()
    return net, mu, sd


# ── Predict ──────────────────────────────────────────────────────────────────
def predict_base(net, mu, sd, X, P, device):
    net.eval()
    with torch.no_grad():
        w = net(torch.tensor((X-mu)/sd, dtype=torch.float32, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


def predict_meta_concat(net, mu, sd, X, P, M, device):
    net.eval()
    with torch.no_grad():
        xt = torch.tensor((X-mu)/sd, dtype=torch.float32, device=device)
        pt = torch.tensor(P, dtype=torch.float32, device=device)
        mt = torch.tensor(M, dtype=torch.float32, device=device)
        w, y_hat = net(xt, pt, mt)
    return w.cpu().numpy(), y_hat.cpu().numpy()


# ── LOCV ─────────────────────────────────────────────────────────────────────
def run_locv(arm: str, s7_cache: dict, vb_map: dict, meta_map: dict,
             runpos: dict, prior: torch.Tensor, device) -> dict[int, pd.DataFrame]:
    use_meta_concat = (arm == "kl_1.0_meta_concat")
    seed_frames: dict[int, pd.DataFrame] = {}

    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in s7_cache:
                continue
            oof_train, test_pred = s7_cache[(seed, tc)]

            common = set.intersection(*[set(oof_train[m].keys()) for m in ALL_MODELS])
            Xtr, Ptr, Mtr, ytr = [], [], [], []
            for (c, r) in sorted(common):
                if (c, r) not in vb_map:
                    continue
                meta = meta_map[c]
                preds = np.array([oof_train[m][(c, r)] for m in ALL_MODELS], float)
                Xtr.append(make_feature(preds, runpos.get((c, r), 0.0), meta))
                Ptr.append(preds)
                Mtr.append(meta.astype(float))
                ytr.append(vb_map[(c, r)])
            if len(ytr) < 10:
                continue

            if use_meta_concat:
                net, mu_x, sd_x = train_meta_concat(
                    np.array(Xtr), np.array(Ptr), np.array(Mtr), np.array(ytr),
                    prior, device, seed)
            else:
                net, mu_x, sd_x = train_base(
                    np.array(Xtr), np.array(Ptr), np.array(ytr),
                    prior, device, seed)

            test_runs = [r for r in test_pred[ALL_MODELS[0]]
                         if all(r in test_pred[m] for m in ALL_MODELS)]
            Xte, Pte, Mte = [], [], []
            for r in test_runs:
                meta  = meta_map[tc]
                preds = np.array([test_pred[m][r] for m in ALL_MODELS], float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta))
                Pte.append(preds)
                Mte.append(meta.astype(float))
            if not Xte:
                continue

            if use_meta_concat:
                w_te, y_te = predict_meta_concat(
                    net, mu_x, sd_x, np.array(Xte), np.array(Pte), np.array(Mte), device)
            else:
                w_te, y_te = predict_base(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)

            for i, r in enumerate(test_runs):
                rec = {"arm": arm, "case": tc, "run": r,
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


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/B5/S7" / f"{ts}_gating_meta_concat"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== B5_S7: GatingNet 3-model + meta-concat final head ===")
    log(f"ALL_MODELS={ALL_MODELS}")
    log(f"PRIOR={PRIOR_VEC}  λ_kl={LAMBDA_KL}")
    log(f"Arms: {ARMS}")

    # ── Data ────────────────────────────────────────────────────────────────────
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + s1.SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = s1.preprocess(process_df)
    full_cache, first_run = s1.build_full_raw_cache(signal_df, proc_clean)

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
    log(f"Device: {device} | GatingNet input_dim={N_BASE+1+1+META_DIM} | META_DIM={META_DIM}")

    # ── Load B5 base cache ──────────────────────────────────────────────────────
    t0 = time_mod.time()
    if not B5_CACHE_PATH.exists():
        log("ERROR: B5 base cache not found. Run scripts/run_B5_precompute_base_cache.py first.")
        return
    log(f"\n[1/3] Loading B5 base cache...")
    with open(B5_CACHE_PATH, "rb") as f:
        base_cache = pickle.load(f)
    log(f"  loaded {len(base_cache)} entries [{time_mod.time()-t0:.1f}s]")

    # ── GPR cache ──────────────────────────────────────────────────────────────
    log(f"\n[2/3] GPR nested LOCV cache...")
    gpr_cache = build_or_load_gpr_cache(gpr_feat_df, gpr_feat_cols, log)

    s7_cache = build_s7_cache(base_cache, gpr_cache)
    log(f"  3-model cache: {len(s7_cache)} entries")

    # ── Run arms ────────────────────────────────────────────────────────────────
    log(f"\n[3/3] Running GatingNet arms...")
    prior = torch.tensor(PRIOR_VEC, dtype=torch.float32)

    arm_results: dict[str, dict] = {}
    all_frames: list[pd.DataFrame] = []

    for arm in ARMS:
        log(f"\n{'='*10} ARM: {arm} {'='*10}")
        t_arm = time_mod.time()
        seed_frames = run_locv(arm, s7_cache, vb_map, meta_map, runpos, prior, device)

        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        arm_results[arm] = {"rmse_mean": mu, "rmse_std": sd, "seed_rmses": seed_rmses}
        log(f"  RMSE = {mu:.6f} ± {sd:.6f}  [{time_mod.time()-t_arm:.0f}s]")

        long = pd.concat(seed_frames.values(), ignore_index=True)
        num_cols = ["y_true", "y_final"] + [f"w_{m}" for m in ALL_MODELS]
        avg = (long.groupby(["arm", "case", "run", "observed"], as_index=False)[num_cols]
               .mean().sort_values(["arm", "case", "run"]).reset_index(drop=True))
        all_frames.append(avg)

    pred_df = pd.concat(all_frames, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    # ── Summary ─────────────────────────────────────────────────────────────────
    log("\n=== SUMMARY (observed-VB macro RMSE, 5-seed mean±std) ===")
    log(f"  {'arm':<22} {'RMSE':>10} {'+-std':>8} {'D vs S6':>10} {'D vs E1':>10}")
    log("-" * 66)
    for arm, r in arm_results.items():
        d_s6 = r["rmse_mean"] - REF["B5_S6_kl_1.0"]
        d_e1 = r["rmse_mean"] - REF["E1_static"]
        log(f"  {arm:<22} {r['rmse_mean']:>10.6f} {r['rmse_std']:>8.6f} "
            f"{d_s6:>+10.6f} {d_e1:>+10.6f}")
    log(f"  {'B5_S6 kl_1.0':<22} {REF['B5_S6_kl_1.0']:>10.6f} {'---':>8} "
        f"{'0.000000':>10} {REF['B5_S6_kl_1.0']-REF['E1_static']:>+10.6f}")
    log(f"  {'B5_S5 kl_1.0 (best)':<22} {REF['B5_S5_kl_1.0']:>10.6f} {'---':>8} "
        f"{REF['B5_S5_kl_1.0']-REF['B5_S6_kl_1.0']:>+10.6f} {REF['B5_S5_kl_1.0']-REF['E1_static']:>+10.6f}")
    log(f"  {'E1_static':<22} {REF['E1_static']:>10.6f} {'---':>8} "
        f"{REF['E1_static']-REF['B5_S6_kl_1.0']:>+10.6f} {'0.000000':>10}")

    # ── Figures ─────────────────────────────────────────────────────────────────
    # Fig 1: arm RMSE 비교 bar
    fig, ax = plt.subplots(figsize=(8, 4))
    names   = list(arm_results.keys())
    means   = [arm_results[n]["rmse_mean"] for n in names]
    stds    = [arm_results[n]["rmse_std"]  for n in names]
    bars    = ax.bar(names, means, yerr=stds, capsize=6, alpha=0.85,
                     color=["#1f77b4", "#ff7f0e"])
    for bar, mu in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, mu + 0.0005,
                f"{mu:.6f}", ha="center", fontsize=9)
    ax.axhline(REF["B5_S6_kl_1.0"], ls="--", color="gray", lw=1.3,
               label=f"B5_S6 kl_1.0 {REF['B5_S6_kl_1.0']:.6f}")
    ax.axhline(REF["E1_static"], ls=":", color="green", lw=1.3,
               label=f"E1_static {REF['E1_static']:.6f}")
    ax.set_ylabel("Observed-VB macro RMSE"); ax.set_ylim(0.082, 0.096)
    ax.set_title("B5_S7: kl_1.0 vs kl_1.0_meta_concat (3-model GPR)")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_arm_rmse_compare.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figures" / "01_arm_rmse_compare.svg", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: per-case RMSE scatter (arm별)
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    colors = ["#1f77b4", "#ff7f0e"]
    for ai, arm in enumerate(ARMS):
        d_arm = pred_df[(pred_df["arm"] == arm) & pred_df["observed"]]
        case_rmses = {c: float(np.sqrt(mean_squared_error(g["y_true"], g["y_final"])))
                      for c, g in d_arm.groupby("case")}
        cases = sorted(case_rmses)
        ax2.plot(cases, [case_rmses[c] for c in cases],
                 marker="o", lw=1.5, color=colors[ai], label=arm, alpha=0.85)
    ax2.set_xlabel("Case"); ax2.set_ylabel("Per-case RMSE")
    ax2.set_title("B5_S7: Per-case RMSE — kl_1.0 vs kl_1.0_meta_concat")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(out / "figures" / "02_per_case_rmse.png", dpi=150, bbox_inches="tight")
    fig2.savefig(out / "figures" / "02_per_case_rmse.svg", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: trajectory for meta_concat arm
    best_arm = min(arm_results, key=lambda n: arm_results[n]["rmse_mean"])
    d_best   = pred_df[pred_df["arm"] == best_arm]
    long_traj = d_best.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"}).copy()
    long_traj["model"] = best_arm
    long_traj["seed"]  = 0
    plot_case_trajectories(long_traj, out / "figures",
                           title=f"B5_S7 {best_arm} (3-model GPR + meta_concat)")

    # ── Log & JSON ──────────────────────────────────────────────────────────────
    (out / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    (out / "metrics" / "summary.json").write_text(json.dumps({
        "experiment": "B5_S7", "lambda_kl": LAMBDA_KL,
        "models": ALL_MODELS, "prior": PRIOR_VEC,
        "arms": arm_results,
        "ref_B5_S6_kl_1.0": REF["B5_S6_kl_1.0"], "ref_E1_static": REF["E1_static"],
    }, indent=2), encoding="utf-8")

    total_elapsed = time_mod.time() - t0
    log(f"\nDone in {total_elapsed:.0f}s → {out}")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
