#!/usr/bin/env python3
"""I16_S11: RS3-only stacking direct VB regression.

Uses only the leakage-free RS base models from I14_S5:
FeatLSTM, FeatGRU, FeatTCN.

This is the same meta-learner idea as I16_S10, but with the pool restricted to
three run-sequential models. The stacker directly predicts VB and does not use
weights, KL regularization, or a performance prior.
"""
from __future__ import annotations

import json
import sys
import time as time_mod
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402
import _i16_pool_cache_leakagefree_3stat as pool  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE,
    NON_OBSERVED_RUNS,
    META_FEATURES,
    preprocess,
)
from run_I16_S1_full_pool_gating import GATE_CFG, SEEDS, I11_RMSE  # noqa: E402

RS_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN"]

I16_S9_RMSE = 0.0887654190541751
FEATLSTM_RMSE = 0.08671766235289353
FEATGRU_RMSE = 0.08886307589818972
FEATTCN_RMSE = 0.1011102053423227


class StackNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_feature(preds: np.ndarray, runpos: float, meta: np.ndarray) -> np.ndarray:
    disagreement = float(np.std(preds))
    return np.concatenate([preds, [disagreement, runpos], meta]).astype(np.float64)


def train_stack(X: np.ndarray, y: np.ndarray, device: torch.device, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    xs = (X - mu) / sd

    net = StackNet(X.shape[1], GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"], weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])
    xt = torch.tensor(xs, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        pred = net(xt)
        loss = ((pred - yt) ** 2).mean()
        loss.backward()
        opt.step()
        sch.step()
    return net, mu, sd


def predict_stack(net: StackNet, mu: np.ndarray, sd: np.ndarray, X: np.ndarray, device: torch.device) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        xs = (X - mu) / sd
        return net(torch.tensor(xs, dtype=torch.float32, device=device)).cpu().numpy()


def build_cache(pool_df: pd.DataFrame, models: list[str]) -> dict[tuple[int, int], tuple[dict, dict]]:
    lookup = {
        (str(r.model), int(r.seed), int(r.case), int(r.run)): float(r.vb_pred)
        for r in pool_df.itertuples(index=False)
    }
    run_index: dict[tuple[str, int], list[int]] = {}
    for model in models:
        for case in CASE_SCOPE:
            runs = sorted({run for (m, seed, c, run) in lookup if m == model and seed == 0 and c == case})
            run_index[(model, case)] = runs

    cache = {}
    for seed in SEEDS:
        for tc in CASE_SCOPE:
            oof_train = {m: {} for m in models}
            test_pred = {m: {} for m in models}
            for model in models:
                for case in CASE_SCOPE:
                    target = test_pred if case == tc else oof_train
                    for run in run_index[(model, case)]:
                        value = lookup.get((model, seed, case, run))
                        if value is not None:
                            if case == tc:
                                target[model][run] = value
                            else:
                                target[model][(case, run)] = value
            cache[(seed, tc)] = (oof_train, test_pred)
    return cache


def macro_rmse_df(df: pd.DataFrame) -> float:
    case_rmses = [
        float(np.sqrt(mean_squared_error(g["y_true"], g["y_final"])))
        for _, g in df[df["observed"]].groupby("case")
        if len(g)
    ]
    return float(np.mean(case_rmses)) if case_rmses else float("nan")


def run_locv_stack(cache, vb_map, meta_map, runpos, device: torch.device) -> dict[int, pd.DataFrame]:
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            oof_train, test_pred = cache[(seed, tc)]
            common = set.intersection(*[set(oof_train[m].keys()) for m in RS_MODELS])
            Xtr, ytr = [], []
            for case_run in sorted(common):
                c, r = case_run
                if (c, r) not in vb_map:
                    continue
                preds = np.array([oof_train[m][case_run] for m in RS_MODELS], dtype=float)
                Xtr.append(make_feature(preds, runpos.get((c, r), 0.0), meta_map[c]))
                ytr.append(vb_map[(c, r)])
            if len(ytr) < 10:
                continue

            net, mu, sd = train_stack(np.array(Xtr), np.array(ytr), device, seed)

            test_runs = [r for r in test_pred[RS_MODELS[0]] if all(r in test_pred[m] for m in RS_MODELS)]
            Xte = []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in RS_MODELS], dtype=float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
            if not Xte:
                continue
            y_te = predict_stack(net, mu, sd, np.array(Xte), device)
            for i, r in enumerate(test_runs):
                rows.append(
                    {
                        "seed": seed,
                        "case": tc,
                        "run": r,
                        "y_true": vb_map[(tc, r)],
                        "y_final": float(y_te[i]),
                        "observed": (tc, r) not in NON_OBSERVED_RUNS,
                    }
                )
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/class_I/I16/S11" / f"{ts}_stacking_rs3_direct_vb_regression"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I16_S11: RS3-only stacking direct VB regression ===")
    log(f"RS_MODELS: {RS_MODELS}")
    log(f"GATE_CFG reused from I16: {GATE_CFG}")

    pool_df = pool.load_pool_df()
    pool_df = pool_df[pool_df["model"].isin(RS_MODELS)].copy()
    cache = build_cache(pool_df, RS_MODELS)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {
        int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
        for r in proc_clean.itertuples(index=False)
    }
    runpos: dict[tuple[int, int], float] = {}
    for case in CASE_SCOPE:
        runs = sorted(int(r) for (c, r) in vb_map if c == case)
        for i, run in enumerate(runs):
            runpos[(case, run)] = i / (len(runs) - 1) if len(runs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    t0 = time_mod.time()
    seed_frames = run_locv_stack(cache, vb_map, meta_map, runpos, device)
    seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
    rmse_mean = float(np.mean(seed_rmses))
    rmse_std = float(np.std(seed_rmses))
    elapsed = time_mod.time() - t0
    log(f"RMSE = {rmse_mean:.6f} ± {rmse_std:.6f}  [{elapsed:.1f}s]")

    pred_df = pd.concat(seed_frames.values(), ignore_index=True)
    pred_df["model"] = "stacking_rs3_direct"
    pred_df = pred_df.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
    pred_df = pred_df[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]]
    pred_df.to_csv(out / "metrics/predictions.csv", index=False)
    plot_case_trajectories(pred_df, out / "figures", title="I16_S11: RS3 Stacking (direct VB regression)")

    summary = {
        "experiment": "I16_S11_stacking_rs3_direct_vb_regression",
        "models": RS_MODELS,
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
        "seed_rmses": seed_rmses,
        "refs": {
            "i16_s9_nested_prior": I16_S9_RMSE,
            "featlstm_trainonly": FEATLSTM_RMSE,
            "featgru_trainonly": FEATGRU_RMSE,
            "feattcn_trainonly": FEATTCN_RMSE,
            "i11": I11_RMSE,
        },
        "deltas": {
            "vs_i16_s9": rmse_mean - I16_S9_RMSE,
            "vs_featlstm": rmse_mean - FEATLSTM_RMSE,
            "vs_featgru": rmse_mean - FEATGRU_RMSE,
            "vs_feattcn": rmse_mean - FEATTCN_RMSE,
            "vs_i11": rmse_mean - I11_RMSE,
        },
        "elapsed_s": elapsed,
        "execution_dir": str(out),
    }
    (out / "logs/summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "logs/run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log("\n=== SUMMARY ===")
    log(f"  RS3 stacking direct = {rmse_mean:.6f} ± {rmse_std:.6f}")
    log(f"  I16_S9 official     = {I16_S9_RMSE:.6f}  Δ={rmse_mean - I16_S9_RMSE:+.6f}")
    log(f"  FeatLSTM            = {FEATLSTM_RMSE:.6f}  Δ={rmse_mean - FEATLSTM_RMSE:+.6f}")
    log(f"  FeatGRU             = {FEATGRU_RMSE:.6f}  Δ={rmse_mean - FEATGRU_RMSE:+.6f}")
    log(f"  FeatTCN             = {FEATTCN_RMSE:.6f}  Δ={rmse_mean - FEATTCN_RMSE:+.6f}")
    log(f"Results in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
