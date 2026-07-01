#!/usr/bin/env python3
"""I16_S1: Full-Pool Prior-KL GatingNet Ensemble — 16개 모델(CarryForward 제외),
초기 가중치(prior)는 각 모델의 all-time best 성능으로 결정.

prior_i = softmax(-RMSE_i / tau)  — tau로 집중도 조절
  prior_A(tau=0.01, sharp)  / prior_B(tau=0.02, medium) / prior_C(tau=0.05, flat)

선례: B5_S8(13-model, prior=[LSTM 0.5, GRU 0.2, 나머지 11 uniform])은 실제 RMSE
0.09279로 NEGATIVE(3-model KL 0.0885보다 악화, "풀 확장 역효과+가중치 자유도 과잉"으로
진단됨, project_oracle_routing_bottleneck 참고). 이번 시도는 (1) 훨씬 개선된 base 모델
(I5/I8/I14/I15 반영), (2) 수식화된 다단계 prior로 차별화하지만 재실패 가능성을 전제.

아키텍처는 B5_S8/I6/I11과 동일(GatingNet MLP + KL(w||prior), λ_KL=1.0 고정).
oof_train/test_pred는 각 모델의 표준 15-case LOCV predictions.csv를 그대로 사용하는
nested 근사(B5_S8과 동일 방식 — 이 프로젝트에서 이미 검증/합의된 근사, case별 1/15 오차
무시 가능).

Case1-특정 예외 없음(feedback_no_test_informed_locv_exceptions 준수) — prior는 전체
15-case 집계 RMSE로 한 번만 계산, 모든 fold에 동일 적용.

성공기준: I11(0.083059) 대비 Δ<-0.003.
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

from run_I5_S1_noise_aug_all_b1 import CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess  # noqa: E402
from _i16_pool_cache import load_pool_df, ALL_MODELS, N_BASE, FAMILY_RMSE  # noqa: E402
from _artifacts import plot_case_trajectories  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
LAMBDA_KL = 1.0
GATE_CFG = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)
I11_RMSE = 0.083059  # 현 전체 공식 best (2026-07-01 정정 이후에도 유효)
ORACLE_16 = 0.060474  # 완벽 라우팅 상한(사전 계산, plot_all_models_best_overlay.py 기반)

PRIOR_ARMS = {"prior_D_supersharp": 0.005, "prior_E_sharper": 0.007,
              "prior_A_sharp": 0.01, "prior_B_medium": 0.02, "prior_C_flat": 0.05}


def compute_prior(tau: float) -> np.ndarray:
    rmse = np.array([FAMILY_RMSE[m] for m in ALL_MODELS])
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


# ── GatingNet (B5_S8/I6/I11과 동일 구조) ────────────────────────────────────────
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
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"], weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])
    xt = torch.tensor(Xs, dtype=torch.float32, device=device)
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
        opt.step(); sch.step()
    return net, mu, sd


def predict_gate(net, mu, sd, X, P, device):
    net.eval()
    with torch.no_grad():
        w = net(torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


def build_cache(pool_df: pd.DataFrame) -> dict:
    lookup: dict[tuple, float] = {}
    for row in pool_df.itertuples(index=False):
        lookup[(row.model, int(row.seed), int(row.case), int(row.run))] = float(row.vb_pred)

    run_index: dict[tuple, list] = {}
    for m in ALL_MODELS:
        for c in CASE_SCOPE:
            runs = sorted({r for (mm, s, cc, r) in lookup if mm == m and s == 0 and cc == c})
            run_index[(m, c)] = runs

    cache: dict = {}
    for seed in SEEDS:
        for tc in CASE_SCOPE:
            oof_train: dict[str, dict] = {m: {} for m in ALL_MODELS}
            test_pred: dict[str, dict] = {m: {} for m in ALL_MODELS}
            train_pool = [c for c in CASE_SCOPE if c != tc]
            for m in ALL_MODELS:
                for j in train_pool:
                    for r in run_index[(m, j)]:
                        v = lookup.get((m, seed, j, r))
                        if v is not None:
                            oof_train[m][(j, r)] = v
                for r in run_index[(m, tc)]:
                    v = lookup.get((m, seed, tc, r))
                    if v is not None:
                        test_pred[m][r] = v
            cache[(seed, tc)] = (oof_train, test_pred)
    return cache


def run_locv(cache, vb_map, meta_map, runpos, prior: torch.Tensor, device) -> dict[int, pd.DataFrame]:
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        rows = []
        for tc in CASE_SCOPE:
            if (seed, tc) not in cache:
                continue
            oof_train, test_pred = cache[(seed, tc)]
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

            net, mu_x, sd_x = train_gate(np.array(Xtr), np.array(Ptr), np.array(ytr), prior, device, seed)

            test_runs = [r for r in test_pred[ALL_MODELS[0]] if all(r in test_pred[m] for m in ALL_MODELS)]
            Xte, Pte = [], []
            for r in test_runs:
                preds = np.array([test_pred[m][r] for m in ALL_MODELS], float)
                Xte.append(make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(preds)
            if not Xte:
                continue

            w_te, y_te = predict_gate(net, mu_x, sd_x, np.array(Xte), np.array(Pte), device)
            for i, r in enumerate(test_runs):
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
    out = ROOT / "experiments" / "executions" / "class_I" / "I16" / "S1" / f"{ts}_full_pool_gating"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S1: Full-Pool Prior-KL GatingNet Ensemble (16 models) ===")
    log(f"ALL_MODELS ({N_BASE}): {ALL_MODELS}")
    log(f"lambda_kl={LAMBDA_KL}  I11(current best)={I11_RMSE}  oracle_16={ORACLE_16}")

    pool_df = load_pool_df()
    log(f"Pool loaded: {len(pool_df)} rows, models={sorted(pool_df['model'].unique())}")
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
    log(f"Device: {device} | GatingNet input_dim={N_BASE + 1 + 1 + len(META_FEATURES)}")

    results = {}
    all_pred_rows = []
    t_total = time_mod.time()
    for arm_name, tau in PRIOR_ARMS.items():
        prior_np = compute_prior(tau)
        log(f"\n[{arm_name}] tau={tau}  prior={dict(zip(ALL_MODELS, prior_np.round(3)))}")
        prior = torch.tensor(prior_np, dtype=torch.float32)
        t0 = time_mod.time()
        seed_frames = run_locv(cache, vb_map, meta_map, runpos, prior, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        delta_i11 = mu - I11_RMSE
        log(f"  RMSE = {mu:.6f} ± {sd:.6f}  (Δ_I11={delta_i11:+.6f})  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"tau": tau, "prior": prior_np.tolist(), "rmse_mean": mu,
                             "rmse_std": sd, "seed_rmses": seed_rmses, "delta_i11": delta_i11}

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
        log(f"  {arm:16s} tau={r['tau']:.3f}  RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f}  "
            f"Δ_I11={r['delta_i11']:+.6f}{star}")
    log(f"\n  I11(현 best)     = {I11_RMSE:.6f}")
    log(f"  oracle-16(상한)   = {ORACLE_16:.6f}")
    log(f"  B5_S8(13모델 선례) = 0.092790  (NEGATIVE 참고)")

    plot_case_trajectories(pred_df, out / "figures", title="I16_S1: Full-Pool GatingNet (prior arms)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    arms = list(results.keys())
    means = [results[a]["rmse_mean"] for a in arms]
    stds = [results[a]["rmse_std"] for a in arms]
    ax.bar(arms, means, yerr=stds, capsize=4, color="#4c72b0", alpha=0.85)
    ax.axhline(I11_RMSE, color="red", ls="--", lw=1.3, label=f"I11 (current best) {I11_RMSE:.6f}")
    ax.axhline(ORACLE_16, color="green", ls=":", lw=1.3, label=f"oracle-16 {ORACLE_16:.6f}")
    ax.set_ylabel("RMSE"); ax.set_title("I16_S1: prior arm comparison")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "arm_comparison.png", dpi=140, bbox_inches="tight")
    fig.savefig(out / "figures" / "arm_comparison.svg", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "experiment": "I16_S1_full_pool_gating",
        "models": ALL_MODELS, "n_base": N_BASE, "lambda_kl": LAMBDA_KL,
        "results": results, "best_arm": best_arm,
        "i11_ref": I11_RMSE, "oracle_16": ORACLE_16, "b5_s8_ref": 0.092790,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
