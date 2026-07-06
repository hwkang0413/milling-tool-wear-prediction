#!/usr/bin/env python3
"""I6_S1: GPR / BNN predictive-uncertainty trajectories.

GPR과 BNN은 점추정뿐 아니라 예측 불확실도 σ를 산출한다(현재 파이프라인은 μ만 사용).
이 실험은 두 모델의 per-run σ를 복원해 case별 VB trajectory에 μ±2σ 밴드로 시각화한다.

  GPR : GaussianProcessRegressor.predict(return_std=True) → posterior σ
        (epistemic = Matern, aleatoric = WhiteKernel)
  BNN : MC-dropout MLP, T=30 stochastic forward passes의 표본 std

평가 프로토콜은 B1_S3와 동일(LOCV-15, observed-VB, 4센서 Delta+Meta 19-dim, Full).
두 모델 모두 seed=0 단일 모델의 predictive uncertainty를 그린다(GPR은 결정론적).

보너스: calibration — 관측 VB가 [μ-2σ, μ+2σ] 안에 드는 비율(95% 명목 대비).

Output: experiments/executions/I6/S1/{timestamp}_uncertainty_trajectories/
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_B1_S1_comparison_feature_based import (  # noqa: E402
    CASE_SCOPE, MASK, META_FEATURES, NON_OBSERVED_RUNS, SENSORS,
    build_delta_meta, build_raw_cache, cases_to_df, obs_mask, preprocess,
)
from run_B1_S3_extended_models import BNNMlp, BNN_CFG, make_sklearn  # noqa: E402

INPUT_DIM = bin(MASK).count("1") * 4 + len(META_FEATURES)
SEED      = 0
Z         = 2.0   # ±2σ ≈ 95%


# ─── GPR: μ, σ (posterior) ────────────────────────────────────────────────────
def gpr_locv(feat_df, cols):
    out = {}
    for tc in CASE_SCOPE:
        test_df  = feat_df[feat_df.case_id == tc].sort_values("run")
        train_df = feat_df[feat_df.case_id != tc]
        if test_df.empty or train_df.empty:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(train_df[cols].values)
        Xte = sc.transform(test_df[cols].values)
        ytr = train_df["VB"].values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make_sklearn("GPR", SEED); m.fit(Xtr, ytr)
            mu, sigma = m.predict(Xte, return_std=True)
        out[tc] = {
            "runs": test_df["run"].to_numpy(int),
            "vb":   test_df["VB"].to_numpy(float),
            "mu":   np.clip(np.asarray(mu).ravel(), 0.0, None),
            "sigma": np.asarray(sigma).ravel(),
        }
    return out


# ─── BNN: μ, σ (MC-dropout T=30 표본) ─────────────────────────────────────────
def bnn_locv(feat_df, cols, device):
    out = {}
    for tc in CASE_SCOPE:
        test_df  = feat_df[feat_df.case_id == tc].sort_values("run")
        train_df = feat_df[feat_df.case_id != tc]
        if test_df.empty or train_df.empty:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(train_df[cols].values)
        Xte = sc.transform(test_df[cols].values)
        ytr = train_df["VB"].values

        torch.manual_seed(SEED); np.random.seed(SEED)
        ymu, ysd = float(ytr.mean()), max(float(ytr.std()), 1e-8)
        xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
        yt = torch.tensor((ytr - ymu) / ysd, dtype=torch.float32, device=device)
        model = BNNMlp(Xtr.shape[1], BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])
        model.train()
        for _ in range(BNN_CFG["epochs"]):
            opt.zero_grad()
            loss = ((model(xt) - yt) ** 2).mean()
            loss.backward(); opt.step()
        # dropout 켠 채 T회 표본 → mean/std 모두 보존
        model.train()
        xe = torch.tensor(Xte, dtype=torch.float32, device=device)
        with torch.no_grad():
            samp = torch.stack([model(xe) for _ in range(BNN_CFG["mc"])], 0)  # (T,N)
        samp = samp.cpu().numpy() * ysd + ymu
        out[tc] = {
            "runs": test_df["run"].to_numpy(int),
            "vb":   test_df["VB"].to_numpy(float),
            "mu":   np.clip(samp.mean(0), 0.0, None),
            "sigma": samp.std(0),
        }
    return out


def coverage(res: dict) -> tuple[float, float]:
    """관측 VB가 [μ-Zσ, μ+Zσ] 안에 드는 비율 + 평균 σ(observed)."""
    inside, total, sig = 0, 0, []
    for tc, d in res.items():
        obs = obs_mask(tc, d["runs"])
        lo, hi = d["mu"] - Z * d["sigma"], d["mu"] + Z * d["sigma"]
        inside += int(np.sum((d["vb"][obs] >= lo[obs]) & (d["vb"][obs] <= hi[obs])))
        total  += int(obs.sum())
        sig.extend(d["sigma"][obs].tolist())
    return (inside / total if total else float("nan")), float(np.mean(sig)) if sig else float("nan")


def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/I6/S1" / f"{ts}_uncertainty_trajectories"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []
    def log(m):
        line = f"[{datetime.now():%H:%M:%S}] {m}"; print(line, flush=True); log_lines.append(line)

    log("=== I6_S1: GPR / BNN predictive-uncertainty trajectories ===")
    log(f"GPR=posterior σ(return_std), BNN=MC-dropout T={BNN_CFG['mc']} 표본 std | seed={SEED}, band=±{Z}σ")

    # ── Data (B1_S3 파이프라인) ───────────────────────────────────────────────
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc = preprocess(process_df)
    raw_cache, first_run = build_raw_cache(signal_df, proc)
    all_cases = build_delta_meta(raw_cache, first_run, proc)
    feat_df   = cases_to_df(all_cases)
    cols      = [f"f{k}" for k in range(INPUT_DIM)]
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | input_dim={INPUT_DIM} | cases={feat_df.case_id.nunique()}")

    t0 = time_mod.time()
    log("\nGPR LOCV (return_std)..."); gpr = gpr_locv(feat_df, cols)
    log("BNN LOCV (MC-dropout)...");   bnn = bnn_locv(feat_df, cols, device)

    cov_g, sg = coverage(gpr); cov_b, sb = coverage(bnn)
    log(f"\n  GPR  mean σ(obs)={sg:.4f}  |  ±2σ coverage={cov_g*100:.1f}% (nominal 95%)")
    log(f"  BNN  mean σ(obs)={sb:.4f}  |  ±2σ coverage={cov_b*100:.1f}% (nominal 95%)")

    # ── predictions_with_uncertainty.csv ──────────────────────────────────────
    rows = []
    for name, res in (("GPR", gpr), ("BNN", bnn)):
        for tc, d in res.items():
            for r, t, mu, sg_ in zip(d["runs"], d["vb"], d["mu"], d["sigma"]):
                rows.append({"model": name, "seed": SEED, "case": int(tc), "run": int(r),
                             "vb_true": float(t), "vb_pred": float(mu), "sigma": float(sg_),
                             "observed": (int(tc), int(r)) not in NON_OBSERVED_RUNS})
    pd.DataFrame(rows).to_csv(out / "metrics" / "predictions_with_uncertainty.csv", index=False)

    # ── Trajectory grid (μ±2σ band) ───────────────────────────────────────────
    cases = sorted(gpr.keys())
    ncol = 4; nrow = int(np.ceil((len(cases) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), squeeze=False)
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        dg, db = gpr[c], bnn[c]
        runs = dg["runs"]; obs = obs_mask(c, runs)
        # true VB
        ax.plot(runs, dg["vb"], "k-", lw=1.3, zorder=5, label="VB true")
        ax.scatter(runs[obs], dg["vb"][obs], c="k", s=16, zorder=6)
        ax.scatter(runs[~obs], dg["vb"][~obs], facecolors="none", edgecolors="gray",
                   s=22, zorder=6, label="Interpolated VB")
        # GPR band
        ax.fill_between(runs, dg["mu"] - Z*dg["sigma"], dg["mu"] + Z*dg["sigma"],
                        color="#1f77b4", alpha=0.18, zorder=1)
        ax.plot(runs, dg["mu"], color="#1f77b4", lw=1.4, zorder=3, label="GPR μ ±2σ")
        # BNN band
        ax.fill_between(runs, db["mu"] - Z*db["sigma"], db["mu"] + Z*db["sigma"],
                        color="#d62728", alpha=0.16, zorder=1)
        ax.plot(runs, db["mu"], color="#d62728", lw=1.4, ls="--", zorder=3, label="BNN μ ±2σ")
        ax.set_title(f"Case {c}", fontsize=10)
        ax.set_xlabel("run"); ax.set_ylabel("VB"); ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
    # legend + coverage panel
    lax = axes[len(cases) // ncol][len(cases) % ncol]
    lax.axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    lax.legend(h, l, loc="upper center", fontsize=10, frameon=True)
    lax.text(0.5, 0.42,
             f"±2σ coverage (obs)\n GPR: {cov_g*100:.1f}%   mean σ={sg:.3f}\n"
             f" BNN: {cov_b*100:.1f}%   mean σ={sb:.3f}\n (nominal 95%)",
             ha="center", va="top", fontsize=10, family="monospace",
             transform=lax.transAxes)
    for j in range(len(cases) + 1, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("I6_S1: GPR vs BNN predictive uncertainty (μ ± 2σ) — LOCV-15", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / "figures" / "uncertainty_trajectories.png", dpi=145, bbox_inches="tight")
    fig.savefig(out / "figures" / "uncertainty_trajectories.svg", bbox_inches="tight")
    plt.close(fig)

    (out / "metrics" / "summary.json").write_text(json.dumps({
        "experiment": "I6_S1_uncertainty_trajectories",
        "seed": SEED, "band_z": Z,
        "gpr": {"mean_sigma_obs": sg, "coverage_2sigma": cov_g},
        "bnn": {"mean_sigma_obs": sb, "coverage_2sigma": cov_b, "mc": BNN_CFG["mc"]},
        "input_dim": INPUT_DIM,
    }, indent=2), encoding="utf-8")
    (out / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {time_mod.time()-t0:.0f}s → {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
