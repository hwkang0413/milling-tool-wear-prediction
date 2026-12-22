#!/usr/bin/env python3
"""I3_S7: WDCNN encoder 기본 성능 — run-independent vs WDCNN→GRU sequence.

TCN 대신 WDCNN(Wide first-kernel Deep CNN)을 per-run signal encoder로 사용.
**forecast pretext·noise-aug 모두 보류** — encoder 자체의 기본 표현력만 측정.

2 arms (단일변수 = encoder 아키텍처, 그 외 I3 파이프라인 전부 재사용):
  WDCNN_indep : signal → WDCNN → (latent⊕meta) → MLP head → VB   (run-independent, sequence 없음)
  WDCNN_GRU   : signal → WDCNN → run-level GRU → VB               (ReprGRU의 encoder만 교체, from-scratch)

데이터/recipe: I3_S1 assemble·channel_stats·build_signal_cache, I3_S2 finetune_regression 재사용.
LOCV-15, 5-seed, observed-VB-only RMSE. 4센서 AC+vT+vS+aS, meta(DOC/feed/material) 포함, Full segment.

기준선: ReprGRU(TCN) 0.099082 · ReprGRU scratch 0.123211 · FeatGRU 0.103496 ·
        FeatLSTM 0.095934 · B1_S4 SignalCNN 0.184502
Output: experiments/executions/I3/S7/{timestamp}_wdcnn_basic/
"""
from __future__ import annotations

import argparse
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

from scripts._artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from scripts.run_I3_S1_repr_gru_tcn import (  # noqa: E402  (data infra reuse)
    CASE_SCOPE, META_FEATURES, N_CHANNELS, NON_OBSERVED_RUNS, RNN_CFG,
    SENSORS_4, assemble, build_signal_cache, channel_stats, preprocess,
)
from scripts.run_I3_S2_repr_gru_forecast_pretrain import finetune_regression  # noqa: E402
from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU  # noqa: E402
from milling_experiment_framework.models.dl.wdcnn_encoder import WDCNNEncoder  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
ARMS = ["WDCNN_indep", "WDCNN_GRU"]
WDCNN_CFG = dict(latent_dim=19, first_kernel=64, first_stride=16,
                 channels=(16, 32, 64, 64, 64), kernel_size=3, dropout=0.1, pooling="avg_max")
ANCHOR = {
    "ReprGRU(TCN)": 0.099082, "ReprGRU_scratch": 0.123211,
    "FeatGRU": 0.103496, "FeatLSTM": 0.095934, "SignalCNN(B1_S4)": 0.184502,
}


# ── run-independent regressor (WDCNN encoder + MLP head, no sequence) ─────────
class WDCNNRegressor(nn.Module):
    def __init__(self, encoder: WDCNNEncoder, meta_dim: int, head_hidden: int = 32) -> None:
        super().__init__()
        self.encoder = encoder
        self.meta_dim = int(meta_dim)
        self.head = nn.Sequential(
            nn.Linear(int(encoder.latent_dim) + self.meta_dim, head_hidden),
            nn.ReLU(), nn.Linear(head_hidden, 1),
        )

    def forward(self, run_x, run_lengths, meta=None):
        z = self.encoder(run_x, run_lengths)          # [R, latent]
        if self.meta_dim > 0:
            z = torch.cat([z, meta], dim=-1)
        return self.head(z).squeeze(-1)               # [R]


def build_encoder() -> WDCNNEncoder:
    return WDCNNEncoder(input_channels=N_CHANNELS, **WDCNN_CFG)


# ── training ──────────────────────────────────────────────────────────────────
def train_indep(model, x_tr, rlen_tr, meta_tr, vb_tr, device):
    ymu = float(vb_tr.mean()); ysd = max(float(vb_tr.std()), 1e-8)
    y = torch.tensor((vb_tr - ymu) / ysd, dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    model.train()
    for _ in range(RNN_CFG["epochs"]):
        opt.zero_grad()
        pred = model(x_tr, rlen_tr, meta_tr)          # [R]
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sched.step()
    return ymu, ysd


def fit_predict(cases, train_ids, tc, arm, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    mean, std = channel_stats(cases, train_ids)
    x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, _ = assemble(cases, train_ids, mean, std, device)

    if arm == "WDCNN_GRU":
        enc = build_encoder()
        model = ReprGRU(enc, hidden_size=RNN_CFG["hidden_size"], num_layers=RNN_CFG["num_layers"],
                        dropout=RNN_CFG["dropout"], head_hidden=RNN_CFG["head_hidden"],
                        cell_type="gru", meta_dim=len(META_FEATURES)).to(device)
        ymu, ysd = finetune_regression(model, x_tr, rlen_tr, slen_tr, meta_tr, vb_tr,
                                       device, enc_lr_scale=1.0)
        model.eval()
        x_te, rlen_te, slen_te, meta_te, _, _ = assemble(cases, [tc], mean, std, device)
        with torch.no_grad():
            pred = model(x_te, rlen_te, slen_te, meta_te).squeeze(0).cpu().numpy()
        return pred[: cases[tc]["n_runs"]] * ysd + ymu

    # WDCNN_indep
    enc = build_encoder()
    model = WDCNNRegressor(enc, meta_dim=len(META_FEATURES),
                           head_hidden=RNN_CFG["head_hidden"]).to(device)
    ymu, ysd = train_indep(model, x_tr, rlen_tr, meta_tr, vb_tr, device)
    model.eval()
    x_te, rlen_te, _, meta_te, _, _ = assemble(cases, [tc], mean, std, device)
    with torch.no_grad():
        pred = model(x_te, rlen_te, meta_te).cpu().numpy()
    return pred * ysd + ymu


def run_locv_seed(cases, arm, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict(cases, train_ids, tc, arm, device, seed)
        runs = cases[tc]["runs"]; vb = cases[tc]["vb"]
        collect(collector, arm, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def plot_results(results, metric_df, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    names = ARMS + list(ANCHOR)
    means = [results[m]["mean"] for m in ARMS] + [ANCHOR[a] for a in ANCHOR]
    stds = [results[m]["std"] for m in ARMS] + [0.0] * len(ANCHOR)
    x = np.arange(len(names))
    colors = ["#1f77b4", "#27AE60"] + ["#cccccc"] * len(ANCHOR)
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.9, edgecolor="black")
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.002, f"{m:.4f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Observed-VB RMSE (LOCV-15, 5-seed)")
    ax.set_title("I3_S7: WDCNN basic — run-independent vs WDCNN→GRU")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "wdcnn_basic.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / "wdcnn_basic.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=None)
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    if args.smoke:
        RNN_CFG["epochs"] = args.epochs or 5
        max_len = args.max_len or 1500
        scope = [1, 4, 8, 9]
    else:
        if args.epochs:
            RNN_CFG["epochs"] = args.epochs
        max_len = args.max_len
        scope = CASE_SCOPE

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag = "wdcnn_basic" + ("_smoke" if args.smoke else "")
    out_dir = ROOT / "experiments" / "executions" / "I3" / "S7" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I3_S7: WDCNN basic — run-independent vs WDCNN→GRU ===")
    log(f"Arms={ARMS}, Seeds={seeds}, epochs={RNN_CFG['epochs']}, max_len={max_len}")
    log(f"WDCNN_CFG={WDCNN_CFG}")
    for k, v in ANCHOR.items():
        log(f"  anchor {k:<18}: {v:.6f}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(scope)].copy()
    signal_df = signal_df[signal_df["case"].isin(scope)].copy()
    proc_clean = preprocess(process_df)
    cases = build_signal_cache(signal_df, proc_clean, max_len=max_len)
    log(f"Clean runs={len(proc_clean)}  cached cases={len(cases)}  "
        f"runs={sum(c['n_runs'] for c in cases.values())}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    results: dict[str, dict] = {}
    pred_rows: list[dict] = []
    t_total = time_mod.time()
    for arm in ARMS:
        t0 = time_mod.time()
        seed_rmses = [run_locv_seed(cases, arm, device, s, pred_rows) for s in seeds]
        results[arm] = {"mean": float(np.mean(seed_rmses)), "std": float(np.std(seed_rmses)),
                        "seed_rmses": seed_rmses, "n_seed": len(seeds)}
        log(f"  {arm:<14} mean={results[arm]['mean']:.6f}  std={results[arm]['std']:.6f}  "
            f"[{time_mod.time()-t0:.0f}s]")

    pd.DataFrame([{"arm": m, **{k: results[m][k] for k in ("mean", "std", "n_seed")}}
                  for m in ARMS]).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_results(results, metric_df, out_dir / "figures")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I3_S7: WDCNN basic Case-wise VB Trajectory")

    log("\n=== SUMMARY (observed-VB RMSE / R² / MAE) ===")
    for m in ARMS:
        mr = metric_df[metric_df["model"] == m].iloc[0]
        log(f"  {m:<14} RMSE={mr.rmse_mean:.6f}±{mr.rmse_std:.6f}  R2={mr.r2_mean:+.4f}  MAE={mr.mae_mean:.6f}")
    seq, indep = results["WDCNN_GRU"]["mean"], results["WDCNN_indep"]["mean"]
    log(f"  Δ(GRU - indep) = {seq - indep:+.6f}  ({'sequence 도움' if seq < indep else 'sequence 무이득/악화'})")
    log(f"  vs ReprGRU(TCN scratch)={ANCHOR['ReprGRU_scratch']:.6f}  "
        f"ReprGRU(TCN best)={ANCHOR['ReprGRU(TCN)']:.6f}  SignalCNN={ANCHOR['SignalCNN(B1_S4)']:.6f}")

    summary = {
        "experiment": "I3_S7_wdcnn_basic", "smoke": args.smoke,
        "arms": ARMS, "seeds": seeds, "epochs": RNN_CFG["epochs"], "max_len": max_len,
        "wdcnn_cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in WDCNN_CFG.items()},
        "rnn_cfg": RNN_CFG, "results": results,
        "locv_metrics": metric_df.to_dict("records"), "anchors": ANCHOR,
        "delta_gru_minus_indep": seq - indep,
        "execution_dir": str(out_dir), "total_elapsed_s": time_mod.time() - t_total,
    }
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {time_mod.time()-t_total:.0f}s → {out_dir}")


if __name__ == "__main__":
    main()
