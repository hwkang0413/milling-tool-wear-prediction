#!/usr/bin/env python3
"""I16_S6: Repr-excluded 13-model Prior-KL GatingNet ensemble.

Uses existing predictions only:
  - FeatLSTM/FeatGRU/FeatTCN from I15_S5 (IMMD+MonoReg, 3-stat+C7R8)
  - 10 ML/DL-tab models from I5_S2 (same selected arms as I16_S5)

Excludes ReprGRU/ReprLSTM/WDCNN per the 2026-07-08 Repr* pool policy. Base models are
not re-trained; only the I16 GatingNet combiner is fit from existing LOCV predictions.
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
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402
import _i16_pool_cache_3stat_v2 as pool3  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE,
    META_FEATURES,
    NON_OBSERVED_RUNS,
    preprocess,
)

SEEDS = [0, 1, 2, 3, 4]
LAMBDA_KL = 1.0
GATE_CFG = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)
PRIOR_ARMS = {
    "prior_D_supersharp": 0.005,
    "prior_E_sharper": 0.007,
    "prior_A_sharp": 0.01,
    "prior_B_medium": 0.02,
    "prior_C_flat": 0.05,
}
I11_RMSE = 0.083059
I16_S5_RMSE = 0.083029

SEQ_MODEL_COL = pool3.SEQ_MODEL_COL
I5_MODEL_COL = pool3.I5_MODEL_COL
ALL_MODELS = list(SEQ_MODEL_COL) + list(I5_MODEL_COL)
N_BASE = len(ALL_MODELS)
FAMILY_RMSE = {m: pool3.FAMILY_RMSE[m] for m in ALL_MODELS}


class GatingNet(nn.Module):
    def __init__(self, in_dim: int, n_base: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_base),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)


def load_nonrepr_pool_df() -> pd.DataFrame:
    frames = []

    i15 = pd.read_csv(ROOT / pool3.I15_S5_PATH)
    for family, col in SEQ_MODEL_COL.items():
        sub = i15[i15["model"] == col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    i5 = pd.read_csv(ROOT / pool3.I5_S2_PATH)
    for family, col in I5_MODEL_COL.items():
        sub = i5[i5["model"] == col].copy()
        sub["model"] = family
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])

    return pd.concat(frames, ignore_index=True)


def compute_prior(tau: float) -> np.ndarray:
    rmse = np.array([FAMILY_RMSE[m] for m in ALL_MODELS], dtype=float)
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    disagreement = float(np.std(preds))
    return np.concatenate([preds, [disagreement, runpos], meta]).astype(np.float64)


def train_gate(
    X: np.ndarray,
    P: np.ndarray,
    y: np.ndarray,
    prior: torch.Tensor,
    device: torch.device,
    seed: int,
) -> tuple[GatingNet, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = X.mean(0)
    sd = X.std(0) + 1e-8
    xs = (X - mu) / sd

    net = GatingNet(X.shape[1], N_BASE, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"], weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])
    xt = torch.tensor(xs, dtype=torch.float32, device=device)
    pt = torch.tensor(P, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    lp = torch.log(prior + 1e-8).unsqueeze(0).to(device)

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        w = net(xt)
        y_hat = (w * pt).sum(dim=1)
        mse = ((y_hat - yt) ** 2).mean()
        kl = F.kl_div(lp.expand_as(w), w.clamp(min=1e-8), reduction="batchmean")
        (mse + LAMBDA_KL * kl).backward()
        opt.step()
        sch.step()
    return net, mu, sd


def predict_gate(
    net: GatingNet,
    mu: np.ndarray,
    sd: np.ndarray,
    X: np.ndarray,
    P: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    with torch.no_grad():
        w = net(torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


def build_cache(pool_df: pd.DataFrame) -> dict[tuple[int, int], tuple[dict, dict]]:
    lookup: dict[tuple[str, int, int, int], float] = {}
    for row in pool_df.itertuples(index=False):
        lookup[(row.model, int(row.seed), int(row.case), int(row.run))] = float(row.vb_pred)

    run_index: dict[tuple[str, int], list[int]] = {}
    for model in ALL_MODELS:
        for case_id in CASE_SCOPE:
            runs = sorted({r for (m, s, c, r) in lookup if m == model and s == 0 and c == case_id})
            run_index[(model, case_id)] = runs

    cache = {}
    for seed in SEEDS:
        for test_case in CASE_SCOPE:
            oof_train: dict[str, dict[tuple[int, int], float]] = {m: {} for m in ALL_MODELS}
            test_pred: dict[str, dict[int, float]] = {m: {} for m in ALL_MODELS}
            train_cases = [c for c in CASE_SCOPE if c != test_case]
            for model in ALL_MODELS:
                for case_id in train_cases:
                    for run in run_index[(model, case_id)]:
                        pred = lookup.get((model, seed, case_id, run))
                        if pred is not None:
                            oof_train[model][(case_id, run)] = pred
                for run in run_index[(model, test_case)]:
                    pred = lookup.get((model, seed, test_case, run))
                    if pred is not None:
                        test_pred[model][run] = pred
            cache[(seed, test_case)] = (oof_train, test_pred)
    return cache


def run_locv(
    cache: dict,
    vb_map: dict[tuple[int, int], float],
    meta_map: dict[int, np.ndarray],
    runpos: dict[tuple[int, int], float],
    prior: torch.Tensor,
    device: torch.device,
) -> tuple[dict[int, pd.DataFrame], list[dict]]:
    seed_frames: dict[int, pd.DataFrame] = {}
    weight_rows = []
    for seed in SEEDS:
        rows = []
        for test_case in CASE_SCOPE:
            oof_train, test_pred = cache[(seed, test_case)]
            common = set.intersection(*[set(oof_train[m].keys()) for m in ALL_MODELS])
            Xtr, Ptr, ytr = [], [], []
            for case_id, run in sorted(common):
                if (case_id, run) not in vb_map:
                    continue
                preds = np.array([oof_train[m][(case_id, run)] for m in ALL_MODELS], dtype=float)
                Xtr.append(make_feature(preds, runpos.get((case_id, run), 0.0), meta_map[case_id]))
                Ptr.append(preds)
                ytr.append(vb_map[(case_id, run)])
            if len(ytr) < 10:
                continue

            net, mu_x, sd_x = train_gate(
                np.array(Xtr),
                np.array(Ptr),
                np.array(ytr),
                prior,
                device,
                seed,
            )

            test_runs = [r for r in test_pred[ALL_MODELS[0]] if all(r in test_pred[m] for m in ALL_MODELS)]
            Xte, Pte = [], []
            for run in test_runs:
                preds = np.array([test_pred[m][run] for m in ALL_MODELS], dtype=float)
                Xte.append(make_feature(preds, runpos.get((test_case, run), 0.0), meta_map[test_case]))
                Pte.append(preds)
            if not Xte:
                continue

            w_te, y_te = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            for i, run in enumerate(test_runs):
                row = {
                    "seed": seed,
                    "case": test_case,
                    "run": run,
                    "observed": (test_case, run) not in NON_OBSERVED_RUNS,
                    "y_true": vb_map[(test_case, run)],
                    "y_final": float(y_te[i]),
                }
                rows.append(row)
                weight_rows.append(
                    {
                        "seed": seed,
                        "case": test_case,
                        "run": run,
                        **{f"w_{m}": float(w_te[i, j]) for j, m in enumerate(ALL_MODELS)},
                    }
                )
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames, weight_rows


def macro_rmse_df(df: pd.DataFrame) -> float:
    rmses = [
        float(np.sqrt(mean_squared_error(g["y_true"], g["y_final"])))
        for _, g in df[df["observed"]].groupby("case")
        if len(g)
    ]
    return float(np.mean(rmses)) if rmses else float("nan")


def plot_arm_comparison(results: dict, out_dir: Path) -> None:
    arms = list(results)
    values = [results[a]["rmse_mean"] for a in arms]
    errs = [results[a]["rmse_std"] for a in arms]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(range(len(arms)), values, yerr=errs, capsize=4, color="#3b75af", alpha=0.9)
    ax.axhline(I11_RMSE, color="#d55e00", ls="--", lw=1.2, label=f"I11 {I11_RMSE:.6f}")
    ax.axhline(I16_S5_RMSE, color="#009e73", ls="-.", lw=1.2, label=f"I16_S5 16-model {I16_S5_RMSE:.6f}")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([results[a]["tau"] for a in arms])
    ax.set_xlabel("prior tau")
    ax.set_ylabel("LOCV macro RMSE [mm]")
    ax.set_title("I16_S6 Repr-excluded 13-model GatingNet")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    for i, v in enumerate(values):
        ax.text(i, v + 0.0007, f"{v:.6f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"arm_comparison.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S6" / f"{ts}_nonrepr_pool_gating_3stat"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I16_S6: Repr-excluded 13-model Prior-KL GatingNet ensemble ===")
    log(f"ALL_MODELS ({N_BASE}): {ALL_MODELS}")
    log(f"Excluded Repr* models from I16_S5: {list(pool3.UNCHANGED_SOURCES)}")
    log(f"FAMILY_RMSE: {FAMILY_RMSE}")

    pool_df = load_nonrepr_pool_df()
    log(f"Pool loaded: {len(pool_df)} rows, models={sorted(pool_df['model'].unique())}")
    pool_df.to_csv(out / "metrics" / "base_pool_predictions.csv", index=False)
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {
        int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
        for r in proc_clean.itertuples(index=False)
    }
    runpos: dict[tuple[int, int], float] = {}
    for case_id in CASE_SCOPE:
        runs = sorted(int(r) for (c, r) in vb_map if c == case_id)
        for i, run in enumerate(runs):
            runpos[(case_id, run)] = i / (len(runs) - 1) if len(runs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | GatingNet input_dim={N_BASE + 1 + 1 + len(META_FEATURES)}")

    results = {}
    all_pred_rows = []
    all_weight_rows = []
    t_total = time_mod.time()
    for arm_name, tau in PRIOR_ARMS.items():
        prior_np = compute_prior(tau)
        log(f"\n[{arm_name}] tau={tau}  prior={dict(zip(ALL_MODELS, prior_np.round(3)))}")
        t0 = time_mod.time()
        seed_frames, weight_rows = run_locv(
            cache,
            vb_map,
            meta_map,
            runpos,
            torch.tensor(prior_np, dtype=torch.float32),
            device,
        )
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu = float(np.mean(seed_rmses))
        sd = float(np.std(seed_rmses))
        log(f"  RMSE = {mu:.6f} ± {sd:.6f}  Δ_I11={mu - I11_RMSE:+.6f}  Δ_I16_S5={mu - I16_S5_RMSE:+.6f}  [{time_mod.time() - t0:.0f}s]")
        results[arm_name] = {
            "tau": tau,
            "prior": prior_np.tolist(),
            "rmse_mean": mu,
            "rmse_std": sd,
            "seed_rmses": seed_rmses,
            "delta_i11": mu - I11_RMSE,
            "delta_i16_s5": mu - I16_S5_RMSE,
        }
        long = pd.concat(seed_frames.values(), ignore_index=True)
        long["model"] = arm_name
        long = long.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
        all_pred_rows.append(long[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
        for row in weight_rows:
            row["arm"] = arm_name
        all_weight_rows.extend(weight_rows)

    pred_df = pd.concat(all_pred_rows, ignore_index=True)
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)
    pd.DataFrame(all_weight_rows).to_csv(out / "metrics" / "gate_weights.csv", index=False)

    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log("\n=== SUMMARY ===")
    for arm, result in results.items():
        star = " <- best" if arm == best_arm else ""
        log(
            f"  {arm:16s} tau={result['tau']:.3f}  RMSE={result['rmse_mean']:.6f}±{result['rmse_std']:.6f}  "
            f"Δ_I11={result['delta_i11']:+.6f}  Δ_I16_S5={result['delta_i16_s5']:+.6f}{star}"
        )
    log(f"\n  I11                      = {I11_RMSE:.6f}")
    log(f"  I16_S5 16-model reference = {I16_S5_RMSE:.6f}")

    plot_case_trajectories(pred_df, out / "figures", title="I16_S6: Repr-excluded 13-model GatingNet")
    plot_arm_comparison(results, out / "figures")

    summary = {
        "experiment": "I16_S6_nonrepr_pool_gating_3stat",
        "models": ALL_MODELS,
        "n_base": N_BASE,
        "excluded_models": list(pool3.UNCHANGED_SOURCES),
        "lambda_kl": LAMBDA_KL,
        "family_rmse": FAMILY_RMSE,
        "results": results,
        "best_arm": best_arm,
        "i11_ref": I11_RMSE,
        "i16_s5_ref": I16_S5_RMSE,
        "elapsed_s": time_mod.time() - t_total,
        "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
