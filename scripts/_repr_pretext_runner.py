"""Shared LOCV runner for ReprGRU pretext-pretraining branches (I3 S3/S4/S5).

Generalizes I3_S2: identical two-arm design (scratch vs pretrained, same finetune
recipe) and artifacts, but the Stage-1 pretext is injected as a ``pretrain_fn``.
Each branch script supplies its own ``pretrain_fn(encoder, x, rlen, slen, device,
epochs)`` that warms the shared TCN encoder, then calls :func:`run_experiment`.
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
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from scripts.run_I3_S1_repr_gru_tcn import (  # noqa: E402
    ANCHOR, CASE_SCOPE, NON_OBSERVED_RUNS, RNN_CFG, SENSORS_4,
    assemble, build_signal_cache, channel_stats, preprocess,
)
from scripts.run_I3_S2_repr_gru_forecast_pretrain import (  # noqa: E402
    USE_META, build_model, finetune_regression,
)

SEEDS = [0, 1, 2, 3, 4]
SCRATCH_ARM = "ReprGRU_scratch"
PRETRAINED_ARM = "ReprGRU_pretrained"
PRETRAIN_OPT = dict(lr=1e-3, weight_decay=1e-4, grad_clip=1.0)


def train_pretext(head, epochs, loss_fn):
    """Full-batch Stage-1 loop shared by all pretext branches (Adam + cosine + clip)."""
    opt = torch.optim.Adam(head.parameters(), lr=PRETRAIN_OPT["lr"],
                           weight_decay=PRETRAIN_OPT["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))
    head.train()
    for _ in range(int(epochs)):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), PRETRAIN_OPT["grad_clip"])
        opt.step()
        sched.step()


def fit_predict(cases, train_ids, test_id, pretrain_fn, device, seed, pre_epochs, enc_lr_scale, cell="gru"):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    mean, std = channel_stats(cases, train_ids)
    x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, _ = assemble(cases, train_ids, mean, std, device)

    encoder, model = build_model(device, cell)
    if pretrain_fn is not None:
        pretrain_fn(encoder, x_tr, rlen_tr, slen_tr, device, pre_epochs)
    ymu, ysd = finetune_regression(model, x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, device, enc_lr_scale)

    model.eval()
    x_te, rlen_te, slen_te, meta_te, _, _ = assemble(cases, [test_id], mean, std, device)
    meta_arg = meta_te if USE_META else None
    with torch.no_grad():
        pred = model(x_te, rlen_te, slen_te, meta_arg).squeeze(0).cpu().numpy()
    return pred[: cases[test_id]["n_runs"]] * ysd + ymu


def run_locv_seed(cases, pretrain_fn, arm, device, seed, collector, pre_epochs, enc_lr_scale, cell="gru"):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict(cases, train_ids, tc, pretrain_fn, device, seed, pre_epochs, enc_lr_scale, cell)
        runs = cases[tc]["runs"]; vb = cases[tc]["vb"]
        collect(collector, arm, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def _plot(results, arms, title, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    names = arms + list(ANCHOR)
    means = [results[m]["mean"] for m in arms] + [ANCHOR[a] for a in ANCHOR]
    stds = [results[m]["std"] for m in arms] + [0.0] * len(ANCHOR)
    x = np.arange(len(names))
    colors = (["#999999", "#1f77b4"][: len(arms)]) + ["#cccccc"] * len(ANCHOR)
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.9)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.002,
                f"{m:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel("Observed-VB RMSE"); ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "pretext_compare.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / "pretext_compare.svg", bbox_inches="tight")
    plt.close(fig)


def run_experiment(exp_id, tag, title, pretext_label, pretrain_fn, default_pre_epochs, cell="gru"):
    """Drive one pretext branch end-to-end (CLI, both arms, artifacts, summary)."""
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="finetune epochs override")
    ap.add_argument("--pretrain-epochs", type=int, default=None)
    ap.add_argument("--enc-lr-scale", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--only-pretrained", action="store_true",
                    help="skip the scratch arm (compare against established scratch≈0.124)")
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    if args.smoke:
        RNN_CFG["epochs"] = args.epochs or 5
        pre_epochs = args.pretrain_epochs or 5
        max_len = args.max_len or 1500
    else:
        if args.epochs:
            RNN_CFG["epochs"] = args.epochs
        pre_epochs = args.pretrain_epochs or default_pre_epochs
        max_len = args.max_len

    cell_tag = "ReprLSTM" if str(cell).lower() == "lstm" else "ReprGRU"
    scratch_arm, pretrained_arm = f"{cell_tag}_scratch", f"{cell_tag}_pretrained"
    arms = [pretrained_arm] if args.only_pretrained else [scratch_arm, pretrained_arm]
    arm_fn = {scratch_arm: None, pretrained_arm: pretrain_fn}

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I3" / exp_id / f"{ts}_{tag}{'_smoke' if args.smoke else ''}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log(f"=== I3_{exp_id}: {title} ===")
    log(f"pretext={pretext_label}, arms={arms}, seeds={seeds}, finetune_epochs={RNN_CFG['epochs']}, "
        f"pretrain_epochs={pre_epochs}, enc_lr_scale={args.enc_lr_scale}, max_len={max_len}, Segment=Full")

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
    for arm in arms:
        t0 = time_mod.time()
        seed_rmses = [run_locv_seed(cases, arm_fn[arm], arm, device, s, pred_rows, pre_epochs, args.enc_lr_scale, cell)
                      for s in seeds]
        results[arm] = {"mean": float(np.mean(seed_rmses)), "std": float(np.std(seed_rmses)),
                        "seed_rmses": seed_rmses, "n_seed": len(seeds)}
        log(f"  {arm:<20} mean={results[arm]['mean']:.6f}  std={results[arm]['std']:.6f}  "
            f"n_seed={len(seeds)}  [{time_mod.time()-t0:.0f}s]")

    pd.DataFrame([{"arm": m, **{k: results[m][k] for k in ("mean", "std", "n_seed")}}
                  for m in arms]).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
    pd.DataFrame([{"arm": m, "seed_idx": i, "rmse": v}
                  for m in arms for i, v in enumerate(results[m]["seed_rmses"])]
                 ).to_csv(out_dir / "metrics" / "seed_detail.csv", index=False)

    _plot(results, arms, f"I3_{exp_id}: {pretext_label} pretrain vs scratch", out_dir / "figures")
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title=f"I3_{exp_id}: {pretext_label} Case-wise VB Trajectory")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    log(f"Saved predictions.csv ({len(pred_df)} rows) + locv_metrics.csv + vb_trajectories.{{png,svg}}")
    for _, mr in metric_df.iterrows():
        log(f"  [{mr['model']:<20}] RMSE={mr.rmse_mean:.6f} R2={mr.r2_mean:.4f} MAE={mr.mae_mean:.6f}")

    pt = results[pretrained_arm]["mean"]
    sc = results.get(scratch_arm, {}).get("mean")
    log("\n=== SUMMARY (observed-VB RMSE) ===")
    for m in arms:
        log(f"  {m:<20} {results[m]['mean']:.6f} ± {results[m]['std']:.6f}")
    if sc is not None:
        log(f"  Δ(pretrained - scratch) = {pt - sc:+.6f}  ({'개선' if pt < sc else '악화/무이득'})")
    log(f"  anchors: FeatGRU={ANCHOR['FeatGRU']:.6f}  FeatLSTM={ANCHOR['FeatLSTM']:.6f} (B1_S1)")

    summary = {
        "experiment": f"I3_{exp_id}_{tag}", "pretext": pretext_label, "smoke": args.smoke,
        "arms": arms, "seeds": seeds, "finetune_epochs": RNN_CFG["epochs"],
        "pretrain_epochs": pre_epochs, "enc_lr_scale": args.enc_lr_scale, "max_len": max_len,
        "results": results, "delta_pretrained_minus_scratch": (pt - sc) if sc is not None else None,
        "locv_metrics": metric_df.to_dict("records"),
        "anchors": ANCHOR, "execution_dir": str(out_dir), "total_elapsed_s": time_mod.time() - t_total,
    }
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {time_mod.time()-t_total:.0f}s → {out_dir}")
    return out_dir
