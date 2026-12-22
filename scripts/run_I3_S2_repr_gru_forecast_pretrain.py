#!/usr/bin/env python3
"""I3_S2: Forecast-pretrained TCN -> finetune ReprGRU.

Two-stage variant of I3_S1. Stage 1 (self-supervised, label-free): the TCN encoder
backbone is pretrained on a coarse-future *forecasting* pretext over the raw signal
— predict the mean signal over a future window, biasing toward slow wear-related
dynamics. Stage 2: the warm encoder is finetuned end-to-end with the run-sequence
GRU on observed-VB regression (identical recipe to I3_S1).

Single-variable design: both arms share *everything* (input, TCN/GRU config,
finetune recipe); the only difference is encoder init.
  ReprGRU_scratch     : random encoder init   (reproduces I3_S1 ReprGRU)
  ReprGRU_pretrained  : forecast-pretrained encoder init

LOCV-safe: pretraining uses ONLY the fold's train-case signals (inductive; no
held-out signal), re-pretrained per fold. Labels never used in stage 1.

I class — A1·A2·A8·MSE 고정. 비교기준 anchor FeatGRU/LSTM(B1_S1) + I3_S1 scratch.
Output: experiments/executions/I3/S2/{timestamp}_repr_gru_forecast_pretrain/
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
    ANCHOR, CASE_SCOPE, META_FEATURES, N_CHANNELS, NON_OBSERVED_RUNS, RNN_CFG,
    SENSORS_4, TCN_CFG, assemble, build_signal_cache, channel_stats, preprocess,
)
from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNEncoder, TCNForecaster  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
PRETRAIN_CFG = dict(window=300, horizon=300, epochs=50, lr=1e-3, weight_decay=1e-4, grad_clip=1.0)
USE_META = True   # primary ReprGRU(+meta); pretraining studied on the FeatGRU-homologous variant

ARMS = ["ReprGRU_scratch", "ReprGRU_pretrained"]
ARM_PRETRAIN = {"ReprGRU_scratch": False, "ReprGRU_pretrained": True}


def build_model(device, cell="gru"):
    enc = TCNEncoder(input_channels=N_CHANNELS, **TCN_CFG)
    model = ReprGRU(
        enc, hidden_size=RNN_CFG["hidden_size"], num_layers=RNN_CFG["num_layers"],
        dropout=RNN_CFG["dropout"], head_hidden=RNN_CFG["head_hidden"],
        cell_type=cell, meta_dim=len(META_FEATURES) if USE_META else 0,
    ).to(device)
    return enc, model


def pretrain_encoder(encoder, x_tr, rlen_tr, device, epochs, grad_clip):
    """Stage 1: self-supervised coarse-future forecasting on train-case signals only."""
    fc = TCNForecaster(encoder, window=PRETRAIN_CFG["window"],
                       horizon=PRETRAIN_CFG["horizon"]).to(device)
    opt = torch.optim.Adam(fc.parameters(), lr=PRETRAIN_CFG["lr"],
                           weight_decay=PRETRAIN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    fc.train()
    last = float("nan")
    for _ in range(epochs):
        opt.zero_grad()
        loss = fc.pretrain_loss(x_tr, rlen_tr)
        loss.backward()
        nn.utils.clip_grad_norm_(fc.parameters(), grad_clip)
        opt.step()
        sched.step()
        last = float(loss.detach())
    return last  # head discarded; encoder.tcn now warm (shared params)


def finetune_regression(model, x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, device, enc_lr_scale):
    """Stage 2: identical recipe across arms (MSE, cosine, grad-clip)."""
    ymu = float(vb_tr.mean()); ysd = max(float(vb_tr.std()), 1e-8)
    smax = int(slen_tr.max())
    y_pad = np.full((len(slen_tr), smax), np.nan, dtype=np.float32)
    pos = 0
    for b, n in enumerate(slen_tr.tolist()):
        y_pad[b, :n] = (vb_tr[pos:pos + n] - ymu) / ysd
        pos += n
    y_pad_t = torch.from_numpy(y_pad).to(device)
    mask_tr = ~torch.isnan(y_pad_t)
    meta_arg = meta_tr if USE_META else None

    enc_ids = {id(p) for p in model.encoder.parameters()}
    enc_params = [p for p in model.parameters() if id(p) in enc_ids]
    other_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.Adam(
        [{"params": enc_params, "lr": RNN_CFG["lr"] * enc_lr_scale},
         {"params": other_params, "lr": RNN_CFG["lr"]}],
        weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])

    model.train()
    for _ in range(RNN_CFG["epochs"]):
        opt.zero_grad()
        pred = model(x_tr, rlen_tr, slen_tr, meta_arg)
        loss = ((pred[mask_tr] - y_pad_t[mask_tr]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step()
        sched.step()
    return ymu, ysd


def fit_predict(cases, train_ids, test_id, pretrain, device, seed, enc_lr_scale, pre_epochs):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    mean, std = channel_stats(cases, train_ids)
    x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, _ = assemble(cases, train_ids, mean, std, device)

    encoder, model = build_model(device)
    if pretrain:
        pretrain_encoder(encoder, x_tr, rlen_tr, device, pre_epochs, PRETRAIN_CFG["grad_clip"])
    ymu, ysd = finetune_regression(model, x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, device, enc_lr_scale)

    model.eval()
    x_te, rlen_te, slen_te, meta_te, _, _ = assemble(cases, [test_id], mean, std, device)
    meta_arg = meta_te if USE_META else None
    with torch.no_grad():
        pred = model(x_te, rlen_te, slen_te, meta_arg).squeeze(0).cpu().numpy()
    return pred[: cases[test_id]["n_runs"]] * ysd + ymu


def run_locv_seed(cases, arm, device, seed, collector, enc_lr_scale, pre_epochs):
    pretrain = ARM_PRETRAIN[arm]
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict(cases, train_ids, tc, pretrain, device, seed, enc_lr_scale, pre_epochs)
        runs = cases[tc]["runs"]; vb = cases[tc]["vb"]
        collect(collector, arm, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def plot_results(results, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    names = ARMS + list(ANCHOR)
    means = [results[m]["mean"] for m in ARMS] + [ANCHOR[a] for a in ANCHOR]
    stds = [results[m]["std"] for m in ARMS] + [0.0] * len(ANCHOR)
    x = np.arange(len(names))
    colors = ["#999999", "#1f77b4", "#cccccc", "#cccccc"][:len(names)]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.9)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.002,
                f"{m:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("I3_S2: Forecast-pretrained vs scratch ReprGRU")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "forecast_pretrain.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / "forecast_pretrain.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="finetune epochs override")
    ap.add_argument("--pretrain-epochs", type=int, default=None)
    ap.add_argument("--enc-lr-scale", type=float, default=1.0,
                    help="encoder LR multiplier in finetune (1.0=identical recipe; <1 to explore freeze)")
    ap.add_argument("--max-len", type=int, default=None)
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    if args.smoke:
        RNN_CFG["epochs"] = args.epochs or 5
        pre_epochs = args.pretrain_epochs or 5
        max_len = args.max_len or 1500
    else:
        if args.epochs:
            RNN_CFG["epochs"] = args.epochs
        pre_epochs = args.pretrain_epochs or PRETRAIN_CFG["epochs"]
        max_len = args.max_len

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag = "repr_gru_forecast_pretrain" + ("_smoke" if args.smoke else "")
    out_dir = ROOT / "experiments" / "executions" / "I3" / "S2" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I3_S2: Forecast-pretrained TCN -> finetune ReprGRU ===")
    log(f"Arms={ARMS}, Seeds={seeds}, finetune_epochs={RNN_CFG['epochs']}, "
        f"pretrain_epochs={pre_epochs}, enc_lr_scale={args.enc_lr_scale}, "
        f"pretext=coarse-forecast(w={PRETRAIN_CFG['window']},h={PRETRAIN_CFG['horizon']}), "
        f"max_len={max_len}, Segment=Full")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS_4)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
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
        seed_rmses = [run_locv_seed(cases, arm, device, s, pred_rows, args.enc_lr_scale, pre_epochs)
                      for s in seeds]
        mean_, std_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[arm] = {"mean": mean_, "std": std_, "seed_rmses": seed_rmses, "n_seed": len(seeds)}
        log(f"  {arm:<20} mean={mean_:.6f}  std={std_:.6f}  n_seed={len(seeds)}  [{time_mod.time()-t0:.0f}s]")

    pd.DataFrame([{"arm": m, **{k: results[m][k] for k in ("mean", "std", "n_seed")}}
                  for m in ARMS]).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
    pd.DataFrame([{"arm": m, "seed_idx": i, "rmse": v}
                  for m in ARMS for i, v in enumerate(results[m]["seed_rmses"])]
                 ).to_csv(out_dir / "metrics" / "seed_detail.csv", index=False)

    plot_results(results, out_dir / "figures")
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I3_S2: Forecast-pretrain Case-wise VB Trajectory")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    log(f"Saved predictions.csv ({len(pred_df)} rows) + locv_metrics.csv + vb_trajectories.{{png,svg}}")

    sc, pt = results["ReprGRU_scratch"]["mean"], results["ReprGRU_pretrained"]["mean"]
    log("\n=== SUMMARY (observed-VB RMSE / R² / MAE) ===")
    for m in ARMS:
        mr = metric_df[metric_df["model"] == m].iloc[0]
        log(f"  {m:<20} RMSE={mr.rmse_mean:.6f}±{mr.rmse_std:.6f}  R2={mr.r2_mean:.4f}  MAE={mr.mae_mean:.6f}")
    log(f"  Δ(pretrained - scratch) = {pt - sc:+.6f}  ({'개선' if pt < sc else '악화/무이득'})")
    log(f"  anchors: FeatGRU={ANCHOR['FeatGRU']:.6f}  FeatLSTM={ANCHOR['FeatLSTM']:.6f} (B1_S1)")

    summary = {
        "experiment": "I3_S2_repr_gru_forecast_pretrain", "smoke": args.smoke,
        "arms": ARMS, "seeds": seeds, "finetune_epochs": RNN_CFG["epochs"],
        "pretrain_epochs": pre_epochs, "enc_lr_scale": args.enc_lr_scale,
        "pretrain_cfg": PRETRAIN_CFG, "use_meta": USE_META, "max_len": max_len,
        "tcn_cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in TCN_CFG.items()},
        "rnn_cfg": RNN_CFG, "results": results, "locv_metrics": metric_df.to_dict("records"),
        "delta_pretrained_minus_scratch": pt - sc, "anchors": ANCHOR,
        "execution_dir": str(out_dir), "total_elapsed_s": time_mod.time() - t_total,
    }
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {time_mod.time()-t_total:.0f}s → {out_dir}")


if __name__ == "__main__":
    main()
