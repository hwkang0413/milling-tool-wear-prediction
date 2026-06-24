#!/usr/bin/env python3
"""I3_S1: Learned Representation: TCN-GRU (ReprGRU).

Run-sequence GRU over *learned* per-run representations. A TCN encoder maps each
run's raw multi-sensor signal to a per-run latent; the latents form the run
representation sequence consumed by the same GRU/head as FeatGRU (B1). Only the
representation differs (TCN-learned vs hand-crafted Delta+Meta), isolating the
"learned vs hand-crafted representation" question.

I class — A3~A7 탐색 허용(A1·A2·A8·MSE 고정). 비교 기준은 B1 FeatGRU/FeatLSTM.
Input = Full run signal(=B1 segment=Full, A7), 4센서 AC+vT+vS+aS(A3).

Variants:
  ReprGRU       : TCN -> GRU,  latent ⊕ meta(DOC,feed,material)   ← primary (FeatGRU 동형)
  ReprGRU_pure  : TCN -> GRU,  latent only (no meta)              ← ablation
  ReprLSTM      : TCN -> LSTM, latent ⊕ meta                       ← cell 대조

평가: LOCV 15 cases, observed-VB-only RMSE, 5-seed mean±std (MSE loss).
Output: experiments/executions/I3/S1/{timestamp}_repr_gru_tcn/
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
from scripts.run_H4_S5_feature_gru_hpo import parse_signal, THRESH  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNEncoder  # noqa: E402
from milling_experiment_framework.models.dl.repr_gru_regressor import ReprGRU  # noqa: E402

# ─── Constants (B1 정책 정렬) ──────────────────────────────────────────────────
CASE_SCOPE    = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SENSORS_4     = ["smcAC", "vib_table", "vib_spindle", "AE_spindle"]   # A3: AC+vT+vS+aS
EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
    (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4),
}
META_FEATURES = ["DOC", "feed", "material"]
SEEDS         = [0, 1, 2, 3, 4]
N_CHANNELS    = len(SENSORS_4)

# B1 FeatGRU/LSTM anchors (정책준수 4센서/MSE/19-dim, S1 15-case) — 비교 기준
ANCHOR = {"FeatGRU": 0.103496, "FeatLSTM": 0.095934}

RNN_CFG = dict(hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
               lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0)
TCN_CFG = dict(channels=(16, 16, 32), kernel_size=7, dropout=0.1, latent_dim=19,
               pooling="avg_max")

MODELS = ["ReprGRU", "ReprGRU_pure", "ReprLSTM"]
MODEL_SPEC = {  # cell, use_meta
    "ReprGRU":      ("gru",  True),
    "ReprGRU_pure": ("gru",  False),
    "ReprLSTM":     ("lstm", True),
}


# ─── Preprocess (B1 정책: run1 VB=0, case-wise 보간, EXCLUDED 제거) ─────────────
def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


# ─── Raw run-signal cache (Full segment, 4 sensors) ────────────────────────────
def build_signal_cache(signal_df: pd.DataFrame, proc_clean: pd.DataFrame,
                       max_len: int | None = None) -> dict[int, dict]:
    """cases[cid] = {signals:list[[C,T]], runs, vb, meta:[n,3], n_runs}."""
    rows: dict[int, list[dict]] = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        cid, rid = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == cid) & (signal_df["run"] == rid)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrs = [parse_signal(sr[s]) for s in SENSORS_4]
        if any(np.abs(a).max() > THRESH for a in arrs):
            continue
        base = min(len(a) for a in arrs)
        if max_len is not None:
            base = min(base, max_len)
        sig = np.stack([a[:base] for a in arrs]).astype(np.float32)   # [C, base]
        meta = np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES], dtype=np.float32)
        rows[cid].append({"run": rid, "sig": sig, "vb": float(row.VB), "meta": meta})

    cases: dict[int, dict] = {}
    for cid, rs in rows.items():
        if not rs:
            continue
        rs = sorted(rs, key=lambda d: d["run"])
        cases[cid] = {
            "signals": [d["sig"] for d in rs],
            "runs": np.array([d["run"] for d in rs], dtype=int),
            "vb": np.array([d["vb"] for d in rs], dtype=np.float32),
            "meta": np.stack([d["meta"] for d in rs]).astype(np.float32),
            "n_runs": len(rs),
        }
    return cases


def channel_stats(cases: dict[int, dict], case_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    cat = np.concatenate([s for cid in case_ids for s in cases[cid]["signals"]], axis=1)  # [C, sum_T]
    mean = cat.mean(axis=1).astype(np.float32)
    std = cat.std(axis=1).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def assemble(cases: dict[int, dict], case_ids: list[int],
             mean: np.ndarray, std: np.ndarray, device: torch.device):
    """Flatten runs of the given cases into padded encoder inputs."""
    sigs, run_lengths, seq_lengths, metas, vbs, order = [], [], [], [], [], []
    for cid in case_ids:
        info = cases[cid]
        seq_lengths.append(info["n_runs"])
        for i in range(info["n_runs"]):
            s = (info["signals"][i] - mean[:, None]) / std[:, None]
            sigs.append(s.astype(np.float32))
            run_lengths.append(s.shape[1])
            metas.append(info["meta"][i])
            vbs.append(info["vb"][i])
            order.append((cid, int(info["runs"][i])))
    tmax = max(run_lengths)
    x = np.zeros((len(sigs), N_CHANNELS, tmax), dtype=np.float32)
    for i, s in enumerate(sigs):
        x[i, :, : s.shape[1]] = s
    return (
        torch.from_numpy(x).to(device),
        torch.tensor(run_lengths),
        torch.tensor(seq_lengths),
        torch.from_numpy(np.stack(metas)).to(device),
        np.array(vbs, dtype=np.float32),
        order,
    )


# ─── Fit / predict one LOCV fold ───────────────────────────────────────────────
def fit_predict(cases, train_ids, test_id, cell, use_meta, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    mean, std = channel_stats(cases, train_ids)
    x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, _ = assemble(cases, train_ids, mean, std, device)

    ymu = float(vb_tr.mean()); ysd = max(float(vb_tr.std()), 1e-8)
    # build padded target [B, Smax] aligned with ReprGRU output ordering
    smax = int(slen_tr.max())
    y_pad = np.full((len(train_ids), smax), np.nan, dtype=np.float32)
    pos = 0
    for b, n in enumerate(slen_tr.tolist()):
        y_pad[b, :n] = (vb_tr[pos:pos + n] - ymu) / ysd
        pos += n
    y_pad_t = torch.from_numpy(y_pad).to(device)
    mask_tr = ~torch.isnan(y_pad_t)
    meta_arg_tr = meta_tr if use_meta else None

    encoder = TCNEncoder(input_channels=N_CHANNELS, **TCN_CFG)
    model = ReprGRU(encoder, hidden_size=RNN_CFG["hidden_size"], num_layers=RNN_CFG["num_layers"],
                    dropout=RNN_CFG["dropout"], head_hidden=RNN_CFG["head_hidden"],
                    cell_type=cell, meta_dim=len(META_FEATURES) if use_meta else 0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])

    model.train()
    for _ in range(RNN_CFG["epochs"]):
        opt.zero_grad()
        pred = model(x_tr, rlen_tr, slen_tr, meta_arg_tr)
        loss = ((pred[mask_tr] - y_pad_t[mask_tr]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step()
        sched.step()

    model.eval()
    x_te, rlen_te, slen_te, meta_te, vb_te, order_te = assemble(cases, [test_id], mean, std, device)
    meta_arg_te = meta_te if use_meta else None
    with torch.no_grad():
        pred = model(x_te, rlen_te, slen_te, meta_arg_te).squeeze(0).cpu().numpy()
    n = cases[test_id]["n_runs"]
    return pred[:n] * ysd + ymu


def run_locv_seed(cases, cell, use_meta, model_name, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict(cases, train_ids, tc, cell, use_meta, device, seed)
        runs = cases[tc]["runs"]; vb = cases[tc]["vb"]
        collect(collector, model_name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
        rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def plot_results(results, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    names = MODELS + list(ANCHOR)
    means = [results[m]["mean"] for m in MODELS] + [ANCHOR[a] for a in ANCHOR]
    stds = [results[m]["std"] for m in MODELS] + [0.0] * len(ANCHOR)
    x = np.arange(len(names))
    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#999999", "#cccccc"][:len(names)]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.9)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.002,
                f"{m:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("I3_S1: Learned Representation (TCN-GRU) vs FeatGRU/LSTM anchors")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "repr_gru_tcn.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / "repr_gru_tcn.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 seed, few epochs, short signal")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=None, help="truncate signal length")
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    if args.smoke:
        RNN_CFG["epochs"] = args.epochs or 5
        max_len = args.max_len or 1500
    else:
        if args.epochs:
            RNN_CFG["epochs"] = args.epochs
        max_len = args.max_len

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag = "repr_gru_tcn" + ("_smoke" if args.smoke else "")
    out_dir = ROOT / "experiments" / "executions" / "I3" / "S1" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I3_S1: Learned Representation: TCN-GRU (ReprGRU) ===")
    log(f"Sensors={'+'.join(['AC','vT','vS','aS'])} (A3), Models={MODELS}, Seeds={seeds}, "
        f"epochs={RNN_CFG['epochs']}, max_len={max_len}, Segment=Full")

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

    for model_name in MODELS:
        cell, use_meta = MODEL_SPEC[model_name]
        t0 = time_mod.time()
        seed_rmses = [run_locv_seed(cases, cell, use_meta, model_name, device, s, pred_rows)
                      for s in seeds]
        mean_, std_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[model_name] = {"mean": mean_, "std": std_, "seed_rmses": seed_rmses,
                               "n_seed": len(seeds)}
        log(f"  {model_name:<14} mean={mean_:.6f}  std={std_:.6f}  "
            f"n_seed={len(seeds)}  [{time_mod.time()-t0:.0f}s]")

    pd.DataFrame([{"model": m, **{k: results[m][k] for k in ("mean", "std", "n_seed")}}
                  for m in MODELS]).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
    pd.DataFrame([{"model": m, "seed_idx": i, "rmse": v}
                  for m in MODELS for i, v in enumerate(results[m]["seed_rmses"])]
                 ).to_csv(out_dir / "metrics" / "seed_detail.csv", index=False)

    plot_results(results, out_dir / "figures")
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I3_S1: ReprGRU Case-wise VB-prediction Trajectory")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    log(f"Saved predictions.csv ({len(pred_df)} rows) + locv_metrics.csv + vb_trajectories.{{png,svg}}")

    log("\n=== SUMMARY (observed-VB RMSE / R² / MAE) ===")
    for m in MODELS:
        mr = metric_df[metric_df["model"] == m].iloc[0]
        log(f"  {m:<14} RMSE={mr.rmse_mean:.6f}±{mr.rmse_std:.6f}  R2={mr.r2_mean:.4f}  MAE={mr.mae_mean:.6f}")
    log(f"  anchors: FeatGRU={ANCHOR['FeatGRU']:.6f}  FeatLSTM={ANCHOR['FeatLSTM']:.6f} (B1_S1)")
    best = min(results, key=lambda m: results[m]["mean"])
    log(f"  Best ReprGRU variant: {best} = {results[best]['mean']:.6f}")

    summary = {
        "experiment": "I3_S1_repr_gru_tcn", "smoke": args.smoke,
        "sensors": SENSORS_4, "segment": "Full", "models": MODELS, "seeds": seeds,
        "epochs": RNN_CFG["epochs"], "max_len": max_len,
        "tcn_cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in TCN_CFG.items()},
        "rnn_cfg": RNN_CFG, "results": results, "locv_metrics": metric_df.to_dict("records"),
        "anchors": ANCHOR,
        "best_model": best, "execution_dir": str(out_dir),
        "total_elapsed_s": time_mod.time() - t_total,
    }
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {time_mod.time()-t_total:.0f}s → {out_dir}")


if __name__ == "__main__":
    main()
