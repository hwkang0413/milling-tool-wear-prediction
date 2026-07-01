#!/usr/bin/env python3
"""
I12_S3: Routing Signal Enrichment for I11 Pool

I11_S1 best pool (FeatLSTM_I8HPO + FeatGRU_I8HPO + GPR_a10)을 유지하되
GatingNet 입력에 모델 간 disagreement 신호를 추가해 routing 품질을 개선.

I12_S2(oracle-best pool)는 base 모델 약화로 NEGATIVE(0.0916) → routing gap 확대 확인.
현 pool의 routing gap(oracle 0.0716 → actual 0.0831 = 0.011)을 줄이는 것이 목표.

기존 GATE_IN_DIM=8: [p_LSTM, p_GRU, p_GPR, std(p), runpos, DOC, feed, material]
추가 feature 2종:
  - spread  = max(p) - min(p)  : 모델 간 예측 최대-최소 차이 (disagreement 크기)
  - gpr_rel = p_GPR - mean(p)  : GPR이 평균보다 얼마나 낮은지 → Case 1 routing 신호

GATE_IN_DIM = 10 (8 + 2)

Prior arms (I11 동일):
  prior_A: [LSTM=0.50, GRU=0.30, GPR=0.20]
  prior_B: [LSTM=0.50, GRU=0.20, GPR=0.30]
  prior_C: [LSTM=0.60, GRU=0.25, GPR=0.15]
  prior_D: [LSTM=0.30, GRU=0.25, GPR=0.45]  ← GPR↑ 추가 arm (Case 1 routing 목적)

참고선:
  I11_S1 S3_Both_I8/prior_A (현 best) : 0.083059 ± 0.002506
  I6_S1 prior_A                        : 0.084386 ± 0.000774
  I11 pool oracle                      : 0.071649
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

# ── 상수 (I6/I11 정책 준수) ───────────────────────────────────────────────────
CASE_SCOPE = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SEEDS      = [0, 1, 2, 3, 4]
META_FEATURES = ["DOC", "feed", "material"]
NON_OBSERVED_RUNS = {
    (1, 2), (1, 3), (1, 5), (1, 16), (2, 6), (8, 4), (11, 7), (11, 14), (11, 17),
    (12, 4), (12, 10), (13, 1), (13, 2), (14, 1), (14, 5), (15, 1),
    (16, 1), (16, 2), (16, 4),
}
EXCLUDED_RUNS = {(2, 1), (12, 1)}

# ── I11 best pool (S3_Both_I8) ────────────────────────────────────────────────
ALL_MODELS = ["FeatLSTM", "FeatGRU", "GPR"]   # 순서 고정 (prior index, I11과 동일)
N_BASE = len(ALL_MODELS)   # 3

# 추가 routing feature 수 (spread, gpr_rel)
N_EXTRA = 2
GATE_IN_DIM = N_BASE + 1 + 1 + len(META_FEATURES) + N_EXTRA   # 10

LAMBDA_KL = 1.0
PRIOR_ARMS = {
    "prior_A": [0.50, 0.30, 0.20],   # I11 best (기준선)
    "prior_B": [0.50, 0.20, 0.30],   # GPR↑
    "prior_C": [0.60, 0.25, 0.15],   # LSTM↑
    "prior_D": [0.30, 0.25, 0.45],   # GPR 강화 (Case 1 routing 목적)
}
GATE_CFG = dict(hidden=64, epochs=300, lr=1e-3, weight_decay=1e-4, dropout=0.1)

# ── 예측 소스 (I11 동일) ─────────────────────────────────────────────────────
I5_PREDS = (ROOT / "experiments/executions/I5/S1"
            / "2026-06-26_105338_noise_all_b1/metrics/predictions.csv")
I8_PREDS = (ROOT / "experiments/executions/I8/S4"
            / "2026-06-30_121525_best_confirm/metrics/predictions.csv")
# I11 S3_Both_I8: FeatLSTM → I8, FeatGRU → I8, GPR → I5(a10)
I5_ARMS = {"GPR": "NoiseAug_a10"}   # I5에서 가져올 모델

# ── 참고선 ────────────────────────────────────────────────────────────────────
I11_BEST = 0.083059
I6_BEST  = 0.084386


# ─────────────────────────────────────────────────────────────────────────────
# GatingNet (GATE_IN_DIM=10)
# ─────────────────────────────────────────────────────────────────────────────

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
    spread  = float(preds.max() - preds.min())
    gpr_rel = float(preds[2] - preds.mean())     # preds[2] = p_GPR (ALL_MODELS 순서)
    return np.concatenate(
        [preds, [float(np.std(preds)), runpos], meta, [spread, gpr_rel]]
    ).astype(np.float64)


def init_prior_bias(net: GatingNet, prior: list[float]) -> None:
    with torch.no_grad():
        lp = np.log(np.array(prior, dtype=np.float32) + 1e-8)
        net.net[-1].bias.copy_(torch.tensor(lp - lp.mean()))


def train_gate(X: np.ndarray, P: np.ndarray, y: np.ndarray,
               prior_vec: list[float], device: torch.device, seed: int):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = ((X - mu) / sd).astype(np.float32)

    net = GatingNet(GATE_IN_DIM, N_BASE, GATE_CFG["hidden"], GATE_CFG["dropout"]).to(device)
    init_prior_bias(net, prior_vec)
    opt = torch.optim.Adam(net.parameters(), lr=GATE_CFG["lr"],
                           weight_decay=GATE_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GATE_CFG["epochs"])

    xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    pt = torch.tensor(P,  dtype=torch.float32, device=device)
    yt = torch.tensor(y,  dtype=torch.float32, device=device)
    log_prior = torch.log(torch.tensor(prior_vec, dtype=torch.float32, device=device) + 1e-8)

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


def predict_gate(net: GatingNet, mu: np.ndarray, sd: np.ndarray,
                 X: np.ndarray, P: np.ndarray, device: torch.device):
    net.eval()
    with torch.no_grad():
        Xs = ((X - mu) / sd).astype(np.float32)
        w  = net(torch.tensor(Xs, device=device)).cpu().numpy()
    return w, (w * P).sum(axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# 데이터 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def build_aux(proc_clean: pd.DataFrame):
    vb_map: dict[tuple, float] = {
        (int(r.case), int(r.run)): float(r.VB)
        for r in proc_clean.itertuples(index=False)
    }
    meta_map: dict[int, np.ndarray] = {}
    for r in proc_clean.itertuples(index=False):
        c = int(r.case)
        if c not in meta_map:
            meta_map[c] = np.array(
                [float(getattr(r, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
    runpos: dict[tuple, float] = {}
    for c in CASE_SCOPE:
        rs = sorted(r for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0
    return vb_map, meta_map, runpos


def build_lookup(i5_raw: pd.DataFrame, i8_raw: pd.DataFrame) -> dict:
    """(seed, model_name, case, run) → vb_pred  (I11 S3_Both_I8 구성)"""
    lookup: dict = {}
    # FeatLSTM, FeatGRU → I8 HPO-best
    for model_name in ["FeatLSTM", "FeatGRU"]:
        sub = i8_raw[i8_raw["model"] == model_name]
        for row in sub.itertuples(index=False):
            lookup[(int(row.seed), model_name, int(row.case), int(row.run))] = float(row.vb_pred)
    # GPR → I5 NoiseAug_a10
    sub = i5_raw[(i5_raw["model_name"] == "GPR") & (i5_raw["arm_label"] == "NoiseAug_a10")]
    for row in sub.itertuples(index=False):
        lookup[(int(row.seed), "GPR", int(row.case), int(row.run))] = float(row.vb_pred)
    return lookup


# ─────────────────────────────────────────────────────────────────────────────
# LOCV + GatingNet 실행
# ─────────────────────────────────────────────────────────────────────────────

def run_arm(lookup: dict, vb_map: dict, meta_map: dict, runpos: dict,
            prior_vec: list[float], device: torch.device,
            arm_name: str, log_fn) -> tuple[float, float, list[float], list[dict]]:
    all_rows: list[dict] = []
    seed_rmses: list[float] = []

    for seed in SEEDS:
        case_rmses: list[float] = []

        for tc in CASE_SCOPE:
            train_cases = [c for c in CASE_SCOPE if c != tc]

            Xtr, Ptr, ytr = [], [], []
            for c in train_cases:
                runs = sorted(r for (cc, r) in vb_map if cc == c)
                for r in runs:
                    p_vec = [lookup.get((seed, m, c, r)) for m in ALL_MODELS]
                    if any(p is None for p in p_vec):
                        continue
                    p_arr = np.array(p_vec, dtype=np.float32)
                    Xtr.append(make_feature(p_arr, runpos.get((c, r), 0.0), meta_map[c]))
                    Ptr.append(p_arr)
                    ytr.append(vb_map[(c, r)])

            if len(ytr) < 10:
                continue

            net, mu_x, sd_x = train_gate(
                np.array(Xtr, dtype=np.float64),
                np.array(Ptr, dtype=np.float32),
                np.array(ytr, dtype=np.float32),
                prior_vec, device, seed)

            test_runs = sorted(r for (cc, r) in vb_map if cc == tc)
            Xte, Pte, valid_runs = [], [], []
            for r in test_runs:
                p_vec = [lookup.get((seed, m, tc, r)) for m in ALL_MODELS]
                if any(p is None for p in p_vec):
                    continue
                p_arr = np.array(p_vec, dtype=np.float32)
                Xte.append(make_feature(p_arr, runpos.get((tc, r), 0.0), meta_map[tc]))
                Pte.append(p_arr)
                valid_runs.append(r)

            if not Xte:
                continue

            _, y_te = predict_gate(net, mu_x, sd_x,
                                   np.array(Xte, dtype=np.float64),
                                   np.array(Pte, dtype=np.float32), device)

            valid_runs_arr = np.array(valid_runs)
            vb_true_arr    = np.array([vb_map[(tc, r)] for r in valid_runs], dtype=np.float32)

            collect(all_rows, arm_name, seed, tc,
                    valid_runs_arr, vb_true_arr, y_te.astype(np.float32),
                    NON_OBSERVED_RUNS)

            obs_mask = np.array([(tc, r) not in NON_OBSERVED_RUNS for r in valid_runs])
            if obs_mask.any():
                err = y_te[obs_mask] - vb_true_arr[obs_mask]
                case_rmses.append(float(np.sqrt((err ** 2).mean())))

        seed_rmse = float(np.mean(case_rmses)) if case_rmses else float("nan")
        seed_rmses.append(seed_rmse)
        log_fn(f"    seed={seed}  RMSE={seed_rmse:.6f}")

    m = float(np.mean(seed_rmses))
    s = float(np.std(seed_rmses))
    return m, s, seed_rmses, all_rows


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "I12" / "S3" / f"{ts}_routing_signal_enrichment"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I12_S3: Routing Signal Enrichment (I11 pool + disagreement features) ===")
    log(f"Pool      : {ALL_MODELS}  (I11 S3_Both_I8 구성)")
    log(f"Features  : GATE_IN_DIM={GATE_IN_DIM}  (기존 8 + spread + gpr_rel)")
    log(f"Prior arms: {list(PRIOR_ARMS.keys())}")
    log(f"I11_S1 best (ref): {I11_BEST}  |  I6_S1 (ref): {I6_BEST}")

    # ── 데이터 로드 ────────────────────────────────────────────────────────
    log("\n[1/3] Loading predictions & aux data...")
    i5_raw = pd.read_csv(I5_PREDS)
    i5_raw["model_name"] = i5_raw["model"].str.split("::").str[0]
    i5_raw["arm_label"]  = i5_raw["model"].str.split("::").str[1]
    i8_raw = pd.read_csv(I8_PREDS)

    for m in ["FeatLSTM", "FeatGRU"]:
        n = len(i8_raw[i8_raw["model"] == m])
        log(f"  I8 {m} → {n} rows")
    n = len(i5_raw[(i5_raw["model_name"] == "GPR") & (i5_raw["arm_label"] == "NoiseAug_a10")])
    log(f"  I5 GPR::NoiseAug_a10 → {n} rows")

    proc_df    = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    proc_clean = preprocess(proc_df[proc_df["case"].isin(CASE_SCOPE)].copy())
    vb_map, meta_map, runpos = build_aux(proc_clean)
    log(f"  vb_map: {len(vb_map)} entries")

    lookup = build_lookup(i5_raw, i8_raw)
    log(f"  Lookup entries: {len(lookup)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  Device: {device}")

    # ── Prior arms 실행 ────────────────────────────────────────────────────
    log("\n[2/3] Running prior arms...")
    t0 = time_mod.time()
    results: dict[str, dict] = {}
    all_pred_rows: list[dict] = []

    for arm_name, prior_vec in PRIOR_ARMS.items():
        log(f"\n  [{arm_name}]  prior={prior_vec}")
        m, s, seed_rmses, rows = run_arm(
            lookup, vb_map, meta_map, runpos, prior_vec, device, arm_name, log)
        results[arm_name] = {
            "prior": prior_vec, "rmse_mean": m, "rmse_std": s, "seed_rmses": seed_rmses,
        }
        all_pred_rows.extend(rows)
        log(f"  → RMSE={m:.6f} ±{s:.6f}  Δ_I11={m-I11_BEST:+.6f}  Δ_I6={m-I6_BEST:+.6f}")

    elapsed = time_mod.time() - t0

    # ── 요약 ──────────────────────────────────────────────────────────────
    log(f"\n[3/3] Summary (elapsed={elapsed:.0f}s)")
    log(f"\n  {'key':<12} {'RMSE':>10} {'±std':>8} {'Δ_I11':>10} {'Δ_I6':>10}")
    log("-" * 56)
    log(f"  {'I11 (ref)':<12}  {I11_BEST:.6f}  {'±0.002506':>8}  {'0.000000':>10}  {I11_BEST-I6_BEST:+.6f}")
    log(f"  {'I6 (ref)':<12}  {I6_BEST:.6f}  {'±0.000774':>8}  {I6_BEST-I11_BEST:+.6f}  {'0.000000':>10}")
    log("")
    for key, r in sorted(results.items(), key=lambda x: x[1]["rmse_mean"]):
        log(f"  {key:<12}  {r['rmse_mean']:.6f}  ±{r['rmse_std']:.6f}  {r['rmse_mean']-I11_BEST:+.6f}  {r['rmse_mean']-I6_BEST:+.6f}")

    best_key  = min(results, key=lambda k: results[k]["rmse_mean"])
    best_rmse = results[best_key]["rmse_mean"]
    log(f"\n→ Best: {best_key}  RMSE={best_rmse:.6f}  Δ_I11={best_rmse-I11_BEST:+.6f}")

    # ── 산출물 저장 ────────────────────────────────────────────────────────
    df_all = save_predictions(all_pred_rows, out / "metrics")

    locv_df = locv_metrics_from_predictions(df_all)
    locv_df.to_csv(out / "metrics" / "locv_metrics.csv", index=False)

    plot_case_trajectories(
        df_all,
        out / "figures",
        title="I12_S3: Routing Signal Enrichment (spread + gpr_rel features)",
        models=list(PRIOR_ARMS.keys()),
    )

    summary = {
        "experiment": "I12_S3_routing_signal_enrichment",
        "pool": ALL_MODELS,
        "gate_in_dim": GATE_IN_DIM,
        "extra_features": ["spread=max(p)-min(p)", "gpr_rel=p_GPR-mean(p)"],
        "prior_arms": PRIOR_ARMS,
        "i11_best_ref": I11_BEST,
        "i6_best_ref":  I6_BEST,
        "results": {k: {
            "rmse_mean": v["rmse_mean"], "rmse_std": v["rmse_std"],
            "delta_i11": v["rmse_mean"] - I11_BEST,
            "delta_i6":  v["rmse_mean"] - I6_BEST,
        } for k, v in results.items()},
        "best_key": best_key,
        "best_rmse": best_rmse,
        "elapsed_s": elapsed,
        "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)
    print(f"BEST_RMSE={best_rmse:.6f}", flush=True)
    print(f"BEST_KEY={best_key}", flush=True)
    print(f"DELTA_I11={best_rmse - I11_BEST:+.6f}", flush=True)


if __name__ == "__main__":
    main()
