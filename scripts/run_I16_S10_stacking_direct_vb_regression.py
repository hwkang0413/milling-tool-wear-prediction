#!/usr/bin/env python3
"""I16_S10: Stacking(직접 VB 회귀) — weight-and-combine 대신 meta-learner가 VB를 직접 출력.

I16_S1~S9는 전부 "GatingNet이 13개 base 모델 가중치 w(softmax)를 출력 -> y_hat=
sum(w_i*pred_i)" 구조였다. 이 가중치 구조는 (1) KL(w||prior) 정규화가 필요해지고,
(2) 그 prior(FAMILY_RMSE)가 self-contribution 누수를 갖는다는 문제가 S9에서 확인됨.

이번 실험은 그 구조 자체를 바꾼다: meta-learner(StackNet)가 가중치가 아니라 **VB
예측값을 직접 출력**하는 표준 stacking 회귀로 교체한다. 가중치 벡터가 없으므로
prior도 KL 정규화도 필요 없다 — S9에서 발견된 leakage 메커니즘 자체가 원천적으로
사라진다.

    StackNet(in_dim -> hidden -> hidden -> 1), loss = MSE(y_hat, y_true)만 사용
    (KL 항 없음, prior 없음, tau sweep 없음).

입력 feature는 I16_S7과 동일(13개 base 예측 + std(D) + runpos + meta 3종, 18-dim)—
비교 가능성을 위해 gating 구조 외 나머지는 전부 고정. Pool도 S7과 동일(13-model,
leakage-free, RS는 I14_S5 train-only). GATE_CFG(hidden/epochs/lr/wd/dropout)·5-seed도
동일 재사용.

비교 대상: I16_S7(weighted, fixed prior, 0.085027) / I16_S9(weighted, nested prior,
0.088765) / 개별 최고 base 모델(FeatLSTM train-only, 0.086718) / I11(0.083059).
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
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
from run_I16_S1_full_pool_gating import (  # noqa: E402
    GATE_CFG, SEEDS, I11_RMSE, make_feature, build_cache, macro_rmse_df,
)

I16_S7_RMSE = 0.085027   # weighted, fixed prior(prior_A_sharp, tau=0.01)
I16_S9_RMSE = 0.088765   # weighted, nested leave-one-case-out prior(tau=0.005, best)
FEATLSTM_TRAINONLY_RMSE = 0.086718   # 개별 최고 base 모델(I14_S5, train-only)


class StackNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_stack(X, y, device, seed: int):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd

    net = StackNet(X.shape[1], GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"], weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])
    xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)

    net.train()
    for _ in range(GATE_CFG["epochs"]):
        opt.zero_grad()
        y_hat = net(xt)
        mse = ((y_hat - yt) ** 2).mean()
        mse.backward()
        opt.step(); sch.step()
    return net, mu, sd


def predict_stack(net, mu, sd, X, device):
    net.eval()
    with torch.no_grad():
        y_hat = net(torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)).cpu().numpy()
    return y_hat


def run_locv_stack(cache, vb_map, meta_map, runpos, device) -> dict[int, pd.DataFrame]:
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in cache:
                continue
            oof_train, test_pred = cache[(seed, tc)]
            common = set.intersection(*[set(oof_train[m].keys()) for m in pool.ALL_MODELS])
            Xtr, ytr = [], []
            for (c, r) in sorted(common):
                if (c, r) not in vb_map:
                    continue
                preds = np.array([oof_train[m][(c, r)] for m in pool.ALL_MODELS], float)
                Xtr.append(make_feature(preds, runpos.get((c, r), 0.0), meta_map[c]))
                ytr.append(vb_map[(c, r)])
            if len(ytr) < 10:
                continue

            net, mu_x, sd_x = train_stack(np.array(Xtr), np.array(ytr), device, seed)

            test_runs = [r for r in test_pred[pool.ALL_MODELS[0]] if all(r in test_pred[m] for m in pool.ALL_MODELS)]
            Xte = []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in pool.ALL_MODELS], float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
            if not Xte:
                continue

            y_te = predict_stack(net, mu_x, sd_x, np.array(Xte), device)
            for i, r in enumerate(test_runs):
                rows.append({"seed": seed, "case": tc, "run": r, "y_true": vb_map[(tc, r)],
                            "y_final": float(y_te[i]), "observed": (tc, r) not in NON_OBSERVED_RUNS})
        seed_frames[seed] = pd.DataFrame(rows)
    return seed_frames


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S10" / f"{ts}_stacking_direct_vb_regression"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S10: Stacking (direct VB regression, no weights/prior/KL) ===")
    log(f"ALL_MODELS ({pool.N_BASE}): {pool.ALL_MODELS}")
    log(f"GATE_CFG: {GATE_CFG}")

    pool_df = pool.load_pool_df()
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs_runs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs_runs):
            runpos[(c, r)] = i / (len(rs_runs) - 1) if len(rs_runs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    t0 = time_mod.time()
    seed_frames = run_locv_stack(cache, vb_map, meta_map, runpos, device)
    seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
    mu, sd_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
    log(f"RMSE = {mu:.6f} ± {sd_:.6f}  [{time_mod.time()-t0:.0f}s]")

    pred_df = pd.concat(seed_frames.values(), ignore_index=True)
    pred_df["model"] = "stacking_direct"
    pred_df = pred_df.rename(columns={"y_true": "vb_true", "y_final": "vb_pred"})
    pred_df = pred_df[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]]
    pred_df.to_csv(out / "metrics" / "predictions.csv", index=False)

    log("\n=== SUMMARY ===")
    log(f"  I16_S10(stacking, direct VB)         = {mu:.6f} ± {sd_:.6f}")
    log(f"  I16_S7(weighted, fixed prior)         = {I16_S7_RMSE:.6f}")
    log(f"  I16_S9(weighted, nested prior)        = {I16_S9_RMSE:.6f}")
    log(f"  FeatLSTM(train-only, 개별 최고 base)   = {FEATLSTM_TRAINONLY_RMSE:.6f}")
    log(f"  I11(전체 공식 best)                    = {I11_RMSE:.6f}")
    log(f"  Δ(S10 - S7)  = {mu-I16_S7_RMSE:+.6f}")
    log(f"  Δ(S10 - S9)  = {mu-I16_S9_RMSE:+.6f}")
    log(f"  Δ(S10 - FeatLSTM train-only) = {mu-FEATLSTM_TRAINONLY_RMSE:+.6f}")

    plot_case_trajectories(pred_df, out / "figures", title="I16_S10: Stacking (direct VB regression)")

    summary = {
        "experiment": "I16_S10_stacking_direct_vb_regression",
        "rmse_mean": mu, "rmse_std": sd_, "seed_rmses": seed_rmses,
        "i16_s7_ref": I16_S7_RMSE, "i16_s9_ref": I16_S9_RMSE,
        "featlstm_trainonly_ref": FEATLSTM_TRAINONLY_RMSE, "i11_ref": I11_RMSE,
        "elapsed_s": time_mod.time() - t0, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
