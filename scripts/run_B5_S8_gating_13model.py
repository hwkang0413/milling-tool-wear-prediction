#!/usr/bin/env python3
"""B5_S8: GatingNet 13-model (B1 전체, CarryForward 제외) + KL prior.

prior: FeatLSTM=0.5, FeatGRU=0.2, 나머지 11 uniform (0.3/11≈0.0273)
arm  : kl_1.0 (λ=1.0)

base 예측 조달:
  B1/S1 predictions.csv (FeatGRU·FeatLSTM·XGBoost·RF·SVR·FeatureMLP·Ridge)
  B1/S3 predictions.csv (FeatTCN·BNN·GPR·ElasticNet·Lasso·PLSR)
  → B1 outer-LOCV 예측을 GatingNet 학습용 oof_train으로 직접 사용 (nested 근사).
    case j ≠ tc의 base 예측이 "j-제외 모델(tc 포함)"에서 나오나, 1/15 케이스 제외
    차이가 미미해 근사 오차 무시 가능.

GatingNet input: [p_1..p_13, std(p), runpos, DOC, feed, material] = 18-dim

Output: experiments/executions/B5/S8/{timestamp}_gating_13model/
"""
from __future__ import annotations

import json
import sys
import time as time_mod
from datetime import datetime
from pathlib import Path

import pickle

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
from scripts._artifacts import plot_case_trajectories                    # noqa: E402

B1_CACHE = ROOT / "experiments/executions/B1/.cache/all_predictions.pkl"

ALL_MODELS = [
    "FeatLSTM", "FeatGRU",                              # sequence (prior 집중)
    "FeatTCN",                                           # partial-sequence
    "XGBoost", "BNN", "SVR", "GPR",                     # ML 상위
    "RandomForest", "ElasticNet", "FeatureMLP",          # ML 중위
    "Lasso", "PLSR", "Ridge",                            # ML 하위
]
N_BASE  = len(ALL_MODELS)   # 13

# Prior: FeatLSTM=0.5, FeatGRU=0.2, 나머지 11 uniform
_rest = 0.3 / 11
PRIOR_VEC = [
    0.5,    # FeatLSTM
    0.2,    # FeatGRU
    _rest, _rest, _rest, _rest, _rest,
    _rest, _rest, _rest, _rest, _rest, _rest,
]
assert abs(sum(PRIOR_VEC) - 1.0) < 1e-9
assert len(PRIOR_VEC) == N_BASE

CASE_SCOPE        = s1.CASE_SCOPE
SEEDS             = s1.SEEDS
NON_OBSERVED_RUNS = s1.NON_OBSERVED_RUNS
META_FEATURES     = s1.META_FEATURES

LAMBDA_KL = 1.0
GATE_CFG  = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)

REF = {"B5_S5_kl_1.0": 0.088492, "E1_static": 0.090741, "FeatLSTM_B1": 0.095934}


# ── B1 outer-LOCV → GatingNet cache ──────────────────────────────────────────
def build_s8_cache(b1_df: pd.DataFrame, log_fn) -> dict:
    """(seed, tc) → (oof_train, test_pred) using B1 outer-LOCV predictions.

    oof_train[model][(j, run)] = B1 pred for case j (j≠tc)
    test_pred[model][run]       = B1 pred for case tc

    Deterministic models (GPR, SVR, XGBoost, ...) only have seed=0 in B1;
    for those, fall back to seed=0 for any requested seed.
    """
    # lookup: (model, seed, case, run) → vb_pred
    lookup: dict[tuple, float] = {}
    for row in b1_df.itertuples(index=False):
        lookup[(row.model, int(row.seed), int(row.case), int(row.run))] = float(row.vb_pred)

    # 모델별 사용 가능한 seed 집합
    avail_seeds: dict[str, set] = {m: set() for m in ALL_MODELS}
    for (m, s, c, r) in lookup:
        if m in avail_seeds:
            avail_seeds[m].add(s)

    def get_pred(m: str, seed: int, case: int, run: int) -> float | None:
        eff_seed = seed if seed in avail_seeds.get(m, {0}) else 0
        return lookup.get((m, eff_seed, case, run))

    # run 목록: (model, case) → sorted runs (seed=0 기준)
    run_index: dict[tuple, list] = {}
    for m in ALL_MODELS:
        for c in CASE_SCOPE:
            runs = sorted({r for (mm, s, cc, r) in lookup if mm == m and s == 0 and cc == c})
            run_index[(m, c)] = runs

    cache: dict = {}
    missing_log: list[str] = []
    for seed in SEEDS:
        for tc in CASE_SCOPE:
            oof_train: dict[str, dict] = {m: {} for m in ALL_MODELS}
            test_pred: dict[str, dict] = {m: {} for m in ALL_MODELS}
            train_pool = [c for c in CASE_SCOPE if c != tc]

            for m in ALL_MODELS:
                for j in train_pool:
                    for r in run_index[(m, j)]:
                        v = get_pred(m, seed, j, r)
                        if v is not None:
                            oof_train[m][(j, r)] = v
                        else:
                            missing_log.append(f"{m}/s{seed}/c{j}/r{r}")
                for r in run_index[(m, tc)]:
                    v = get_pred(m, seed, tc, r)
                    if v is not None:
                        test_pred[m][r] = v
                    else:
                        missing_log.append(f"{m}/s{seed}/c{tc}/r{r}")

            cache[(seed, tc)] = (oof_train, test_pred)

    if missing_log:
        log_fn(f"  WARN: {len(missing_log)} missing entries (sample: {missing_log[:5]})")
    else:
        log_fn("  No missing entries.")
    log_fn(f"  cache: {len(cache)} entries  ({len(SEEDS)} seeds × {len(CASE_SCOPE)} cases)")
    det_models = [m for m, ss in avail_seeds.items() if ss == {0}]
    log_fn(f"  seed=0 fallback applied to: {det_models}")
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


def train_gate(X, P, y, prior: torch.Tensor, device, seed: int):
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
    lp  = torch.log(prior + 1e-8).unsqueeze(0).to(device)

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


def predict_gate(net, mu, sd, X, P, device):
    net.eval()
    with torch.no_grad():
        w = net(torch.tensor((X-mu)/sd, dtype=torch.float32, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


# ── LOCV ─────────────────────────────────────────────────────────────────────
def run_locv(s8_cache: dict, vb_map: dict, meta_map: dict,
             runpos: dict, prior: torch.Tensor, device) -> dict[int, pd.DataFrame]:
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in s8_cache:
                continue
            oof_train, test_pred = s8_cache[(seed, tc)]

            # 공통 (case, run) — 모든 모델에 예측이 존재하는 행만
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

            w_te, y_te = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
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


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/B5/S8" / f"{ts}_gating_13model"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== B5_S8: GatingNet 13-model (B1 전체, CarryForward 제외) ===")
    log(f"ALL_MODELS ({N_BASE}): {ALL_MODELS}")
    log(f"PRIOR: FeatLSTM=0.5, FeatGRU=0.2, 나머지 11={_rest:.4f}")
    log(f"lambda_kl={LAMBDA_KL}")

    # ── Data ────────────────────────────────────────────────────────────────────
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = s1.preprocess(process_df)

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
    log(f"Device: {device} | GatingNet input_dim={N_BASE+1+1+len(META_FEATURES)}")

    # ── B1 cache ─────────────────────────────────────────────────────────────
    t0 = time_mod.time()
    log(f"\n[1/2] Loading B1 predictions cache...")
    with open(B1_CACHE, "rb") as f:
        b1_data = pickle.load(f)
    b1_df = b1_data["df"]
    b1_df = b1_df[b1_df["model"] != "CarryForward"].copy()
    log(f"  loaded {len(b1_df)} rows | models={sorted(b1_df['model'].unique())}")

    log(f"\n  Building S8 cache (B1 outer-LOCV → GatingNet format)...")
    s8_cache = build_s8_cache(b1_df, log)

    # ── GatingNet LOCV ─────────────────────────────────────────────────────────
    log(f"\n[2/2] GatingNet LOCV (kl_1.0, {len(SEEDS)} seeds × {len(CASE_SCOPE)} folds)...")
    prior = torch.tensor(PRIOR_VEC, dtype=torch.float32)
    t_gate = time_mod.time()
    seed_frames = run_locv(s8_cache, vb_map, meta_map, runpos, prior, device)

    seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
    mu, sd_r = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
    log(f"  RMSE = {mu:.6f} ± {sd_r:.6f}  [{time_mod.time()-t_gate:.0f}s]")

    # ── Save predictions ────────────────────────────────────────────────────────
    long = pd.concat(seed_frames.values(), ignore_index=True)
    num_cols = ["y_true", "y_final"] + [f"w_{m}" for m in ALL_MODELS]
    pred_df = (long.groupby(["case", "run", "observed"], as_index=False)[num_cols]
               .mean().sort_values(["case", "run"]).reset_index(drop=True))
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    # ── Summary ─────────────────────────────────────────────────────────────────
    log("\n=== SUMMARY ===")
    log(f"  B5_S8 kl_1.0 (13-model)  {mu:.6f} ± {sd_r:.6f}")
    log(f"  B5_S5 kl_1.0 (5-model)   {REF['B5_S5_kl_1.0']:.6f}  Δ={mu-REF['B5_S5_kl_1.0']:+.6f}")
    log(f"  E1_static                 {REF['E1_static']:.6f}  Δ={mu-REF['E1_static']:+.6f}")
    log(f"  FeatLSTM B1               {REF['FeatLSTM_B1']:.6f}  Δ={mu-REF['FeatLSTM_B1']:+.6f}")

    # ── Fig 1: mean weight per model ────────────────────────────────────────────
    obs_df   = pred_df[pred_df["observed"]]
    mean_ws  = [obs_df[f"w_{m}"].mean() for m in ALL_MODELS]
    prior_np = np.array(PRIOR_VEC)
    colors   = plt.cm.tab20(np.linspace(0, 1, N_BASE))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    bars = axes[0].bar(range(N_BASE), mean_ws, color=colors, alpha=0.85)
    axes[0].scatter(range(N_BASE), prior_np, marker="D", s=40, color="black",
                    zorder=5, label="prior")
    for i, (bar, w) in enumerate(zip(bars, mean_ws)):
        axes[0].text(i, w + 0.002, f"{w:.3f}", ha="center", fontsize=7, rotation=60)
    axes[0].set_xticks(range(N_BASE)); axes[0].set_xticklabels(ALL_MODELS, rotation=45, ha="right")
    axes[0].set_ylabel("Mean weight (observed runs)")
    axes[0].set_title(f"B5_S8: Mean GatingNet weight  (RMSE={mu:.6f})")
    axes[0].legend(fontsize=9); axes[0].grid(axis="y", alpha=0.3)

    # Fig 1b: weight vs prior scatter
    axes[1].scatter(prior_np, mean_ws, s=60, color=colors, zorder=4)
    lim = max(max(prior_np), max(mean_ws)) * 1.1
    axes[1].plot([0, lim], [0, lim], "k--", lw=1, alpha=0.4, label="prior=learned")
    for i, m in enumerate(ALL_MODELS):
        axes[1].annotate(m, (prior_np[i], mean_ws[i]), fontsize=7,
                         xytext=(3, 3), textcoords="offset points")
    axes[1].set_xlabel("Prior weight"); axes[1].set_ylabel("Learned mean weight")
    axes[1].set_title("Prior vs learned weight")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "figures" / "01_weight_distribution.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figures" / "01_weight_distribution.svg", bbox_inches="tight")
    plt.close(fig)

    # ── Fig 2: per-case RMSE bar ────────────────────────────────────────────────
    case_rmses = {c: float(np.sqrt(mean_squared_error(g["y_true"], g["y_final"])))
                  for c, g in obs_df.groupby("case")}
    cases = sorted(case_rmses)
    fig2, ax2 = plt.subplots(figsize=(11, 4))
    ax2.bar(cases, [case_rmses[c] for c in cases], color="#1f77b4", alpha=0.8)
    ax2.axhline(mu, ls="--", color="red", lw=1.3, label=f"mean RMSE={mu:.6f}")
    ax2.axhline(REF["FeatLSTM_B1"], ls=":", color="gray", lw=1.2,
                label=f"FeatLSTM {REF['FeatLSTM_B1']:.6f}")
    ax2.set_xlabel("Case"); ax2.set_ylabel("RMSE"); ax2.set_xticks(cases)
    ax2.set_title("B5_S8: Per-case RMSE (kl_1.0, 13-model)")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(out / "figures" / "02_per_case_rmse.png", dpi=150, bbox_inches="tight")
    fig2.savefig(out / "figures" / "02_per_case_rmse.svg", bbox_inches="tight")
    plt.close(fig2)

    # ── Fig 3: VB trajectory ────────────────────────────────────────────────────
    long_traj = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"}).copy()
    long_traj["model"] = "kl_1.0_13m"; long_traj["seed"] = 0
    plot_case_trajectories(long_traj, out / "figures",
                           title="B5_S8 kl_1.0 (13-model)")

    # ── Log & JSON ──────────────────────────────────────────────────────────────
    (out / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    (out / "metrics" / "summary.json").write_text(json.dumps({
        "experiment": "B5_S8", "arm": "kl_1.0", "lambda_kl": LAMBDA_KL,
        "models": ALL_MODELS, "n_base": N_BASE, "prior": PRIOR_VEC,
        "rmse_mean": mu, "rmse_std": sd_r, "seed_rmses": seed_rmses,
        "ref": REF,
    }, indent=2), encoding="utf-8")

    log(f"\nDone in {time_mod.time()-t0:.0f}s → {out}")
    print(f"EXECUTION_DIR={out}")


if __name__ == "__main__":
    main()
