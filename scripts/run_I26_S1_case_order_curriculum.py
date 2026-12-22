#!/usr/bin/env python3
"""I26_S1: Case-order Curriculum — sibling/process-condition-similarity-weighted training.

Curriculum-learning variant over the *order training cases contribute to gradient
updates*, orthogonal to I5's noise-magnitude curriculum. Idea (user, 2026-07-09): for a
given held-out test case, cases sharing the same process condition (DOC/feed/material —
its "sibling", per project_locv_sibling_condition_caveat) should be weighted into the
loss *last* (i.e. their contribution ramps in late in training), and cases with
progressively less-similar conditions should ramp in progressively earlier. The model
learns the "generic" (dissimilar-condition) cases throughout, and is fine-tuned toward
the test-like condition only in the closing epochs.

Similarity metric: DOC and feed each take only 2 distinct values in this dataset and
material is binary, so plain Hamming distance over the 3 process-condition fields is a
natural, parameter-free similarity:
    dist(train_case, test_case) = 1{DOC!=} + 1{feed!=} + 1{material!=} in {0,1,2,3}
Confirmed empirically: of the 15 active cases (case6 excluded per A2), 14 have an exact
dist=0 sibling (1-9, 2-12, 3-11, 4-10, 5-16, 6-15, 7-13, 8-14); case15's sibling is case6,
which is out of scope, so case15 has none (matches the known caveat).

A9 note (train-time leakage-free constraint, 2026-07-09): this uses the held-out case's
process condition (DOC/feed/material) to shape the training procedure for that fold. This
is the *same category* of use already ruled A9-compliant for `hmadg-meta-domain-
generalization` (I25) — DOC/feed/material are known experimental-design values fixed
*before* machining starts (same status as the A6 meta features fed as model input at
test time), not measured signal or the VB label. No raw signal/feature or VB from the
held-out case is ever touched. Structurally different from IMMD's forward-pass-on-test-
features violation (I13/I15_S5).

Mechanism: per fold, bucket the OTHER active cases by Hamming distance to the held-out
case (0/1/2/3), then apply a per-bucket loss weight that ramps 0->1 from a bucket-specific
start fraction of training up to 1.0 at the final epoch (dist=3, "most different", always
gets weight=1.0 -- it's the generic signal available throughout). No noise augmentation
in this experiment (single-variable isolation; noise is I5's axis).

Arms (6):
  - Baseline               : uniform weight=1 for all cases (no curriculum) -- sanity
                             anchor, must reproduce B1_S12/I5_S2::Baseline exactly.
  - CaseCurriculum_mild    : start_frac {dist2:0.15, dist1:0.30, dist0:0.50}
  - CaseCurriculum_default : start_frac {dist2:0.20, dist1:0.40, dist0:0.70}
  - CaseCurriculum_strong  : start_frac {dist2:0.30, dist1:0.60, dist0:0.90}
  - AntiCaseCurriculum     : direction control -- roles reversed (dist0/sibling gets
                             weight=1 throughout, dist3 is what ramps in late). Mirrors
                             I5_S4's finding that the *reverse* schedule direction won
                             for the Run-Sequential models; worth re-testing here.
  - StagedHardExclusion    : discrete version of the literal request -- dist in {0,1}
                             cases are hard-excluded (weight=0) for the first half of
                             training, then flipped to weight=1 -- vs. the smooth ramp
                             used by the other arms.

Scope: the 5 per-epoch-training models only (FeatGRU/FeatLSTM/FeatTCN/FeatureMLP/BNN) --
same restriction as I5_S4 (ML models are fit once per seed, no epoch axis to schedule
case-weights over). Data pipeline, model classes and hyperparameters (configs/models/
*.yaml) reused verbatim from run_I5_S2_noise_aug_all_b1_3stat.py.

출력: experiments/executions/class_I/I26/S1/<ts>_case_order_curriculum/
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories,
    locv_metrics_from_predictions, locv_metrics_excluding_case1,
)
from _configs import load_model_config  # noqa: E402
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS, SEEDS, INPUT_DIM,
    preprocess, obs_mask, build_raw_cases, raw_to_delta_meta, FeatMLP, BNNMlp,
    DeltaMetaRNN, FeatTCN, _fit_scaler_clean, _pad_seq_batch,
)

# ─── Hyperparameters — loaded from configs/models/*.yaml (2026-07-06 policy) ─────────
_lstm_cfg = load_model_config("featlstm")
RNN_CFG = dict(hidden_size=_lstm_cfg["architecture"]["hidden_size"],
               num_layers=_lstm_cfg["architecture"]["num_layers"],
               dropout=_lstm_cfg["architecture"]["dropout"],
               head_hidden=_lstm_cfg["architecture"]["head_hidden"],
               lr=_lstm_cfg["training"]["lr"],
               weight_decay=_lstm_cfg["training"]["weight_decay"],
               epochs=_lstm_cfg["training"]["epochs"],
               grad_clip=_lstm_cfg["training"]["grad_clip"])   # shared by FeatGRU/FeatLSTM/FeatTCN

_tcn_cfg = load_model_config("feattcn")
TCN_CFG = dict(channels=tuple(_tcn_cfg["architecture"]["channels"]),
               kernel_size=_tcn_cfg["architecture"]["kernel_size"],
               dropout=_tcn_cfg["architecture"]["dropout"])

_mlp_cfg = load_model_config("featuremlp")
MLP_EPOCHS = _mlp_cfg["training"]["epochs"]
MLP_LR = _mlp_cfg["training"]["lr"]

_bnn_cfg = load_model_config("bnn")
BNN_CFG = dict(hidden=tuple(_bnn_cfg["architecture"]["hidden"]),
               p=_bnn_cfg["architecture"]["dropout"],
               epochs=_bnn_cfg["training"]["epochs"],
               lr=_bnn_cfg["training"]["lr"],
               wd=_bnn_cfg["training"]["weight_decay"],
               mc=_bnn_cfg["training"]["mc_samples"])

MODELS = ["FeatGRU", "FeatLSTM", "FeatTCN", "FeatureMLP", "BNN"]   # per-epoch-training subset only

# ─── Similarity / schedule ────────────────────────────────────────────────────────────
FORWARD_START_FRAC = {3: 0.0, 2: 0.20, 1: 0.40, 0: 0.70}   # CaseCurriculum_default
MILD_START_FRAC    = {3: 0.0, 2: 0.15, 1: 0.30, 0: 0.50}
STRONG_START_FRAC  = {3: 0.0, 2: 0.30, 1: 0.60, 0: 0.90}
ANTI_START_FRAC    = {3: 0.70, 2: 0.40, 1: 0.20, 0: 0.0}   # roles reversed

RAMP_ARMS = {
    "CaseCurriculum_mild": MILD_START_FRAC,
    "CaseCurriculum_default": FORWARD_START_FRAC,
    "CaseCurriculum_strong": STRONG_START_FRAC,
    "AntiCaseCurriculum": ANTI_START_FRAC,
}
ARM_NAMES = ["Baseline"] + list(RAMP_ARMS) + ["StagedHardExclusion"]


def compute_case_distances(train_cases: dict[int, dict], test_case: dict) -> dict[int, int]:
    """Hamming distance over (DOC, feed, material) — 0=sibling(exact match) .. 3=all differ."""
    doc_t, feed_t, mat_t = test_case["meta"][0]
    dist: dict[int, int] = {}
    for c, info in train_cases.items():
        doc_c, feed_c, mat_c = info["meta"][0]
        d = (int(not np.isclose(doc_c, doc_t)) + int(not np.isclose(feed_c, feed_t))
             + int(not np.isclose(mat_c, mat_t)))
        dist[c] = d
    return dist


def _ramp(epoch: int, total: int, start_frac: float) -> float:
    if total <= 1:
        return 1.0
    t = epoch / (total - 1)
    if t <= start_frac:
        return 0.0
    if start_frac >= 1.0:
        return 0.0
    return (t - start_frac) / (1.0 - start_frac)


def make_case_weight_fn(arm_name: str, dist_map: dict[int, int]) -> Callable[[int, int, int], float]:
    """arm/dist_map -> f(epoch, total_epochs, case_id) -> loss weight in [0,1]."""
    if arm_name == "Baseline":
        return lambda epoch, total, cid: 1.0
    if arm_name == "StagedHardExclusion":
        def _staged(epoch: int, total: int, cid: int, _dm=dist_map) -> float:
            if _dm[cid] in (0, 1):
                t = epoch / max(total - 1, 1)
                return 0.0 if t < 0.5 else 1.0
            return 1.0
        return _staged
    frac_map = RAMP_ARMS[arm_name]

    def _ramped(epoch: int, total: int, cid: int, _dm=dist_map, _fm=frac_map) -> float:
        return _ramp(epoch, total, _fm[_dm[cid]])
    return _ramped


# ─── DL-Tab: weighted per-epoch loss, run-independent (X/y fixed, no noise) ──────────
def fit_predict_mlp_curriculum(
    train_cases: dict[int, dict], test_case: dict,
    weight_fn: Callable[[int, int, int], float], device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)

    X_np, y_np, case_of_row = [], [], []
    for c in train_ids:
        info = train_cases[c]
        X_np.append(raw_to_delta_meta(info["raw"], info["meta"]))
        y_np.append(info["vb"])
        case_of_row.append(np.full(len(info["vb"]), c, dtype=int))
    X_t = torch.tensor(scaler.transform(np.vstack(X_np).astype(np.float32)), dtype=torch.float32).to(device)
    y_t = torch.tensor(np.concatenate(y_np).astype(np.float32), dtype=torch.float32).to(device)
    case_of_row = np.concatenate(case_of_row)

    model = FeatMLP(INPUT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        w_by_case = {c: weight_fn(epoch, epochs, c) for c in train_ids}
        w_row = torch.tensor([w_by_case[c] for c in case_of_row], dtype=torch.float32, device=device)
        opt.zero_grad()
        diff2 = (model(X_t) - y_t) ** 2
        loss = (w_row * diff2).sum() / w_row.sum().clamp_min(1e-8)
        loss.backward()
        opt.step(); sch.step()

    model.eval()
    t0 = time_mod.perf_counter()
    with torch.no_grad():
        pred = np.clip(model(X_te).cpu().numpy(), 0.0, None)
    infer_ms.append((time_mod.perf_counter() - t0) * 1000.0)
    return pred


def fit_predict_bnn_curriculum(
    train_cases: dict[int, dict], test_case: dict,
    weight_fn: Callable[[int, int, int], float], device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    X_np, y_np, case_of_row = [], [], []
    for c in train_ids:
        info = train_cases[c]
        X_np.append(raw_to_delta_meta(info["raw"], info["meta"]))
        y_np.append(info["vb"])
        case_of_row.append(np.full(len(info["vb"]), c, dtype=int))
    X_t = torch.tensor(scaler.transform(np.vstack(X_np).astype(np.float32)), dtype=torch.float32).to(device)
    y_t = torch.tensor((np.concatenate(y_np).astype(np.float32) - ymu) / ysd, dtype=torch.float32).to(device)
    case_of_row = np.concatenate(case_of_row)

    model = BNNMlp(INPUT_DIM, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])

    model.train()
    for epoch in range(epochs):
        w_by_case = {c: weight_fn(epoch, epochs, c) for c in train_ids}
        w_row = torch.tensor([w_by_case[c] for c in case_of_row], dtype=torch.float32, device=device)
        opt.zero_grad()
        diff2 = (model(X_t) - y_t) ** 2
        loss = (w_row * diff2).sum() / w_row.sum().clamp_min(1e-8)
        loss.backward()
        opt.step()

    model.train()   # MC dropout: keep dropout active at inference
    t0 = time_mod.perf_counter()
    with torch.no_grad():
        preds = torch.stack([model(X_te) for _ in range(BNN_CFG["mc"])], 0).mean(0)
    infer_ms.append((time_mod.perf_counter() - t0) * 1000.0)
    return np.clip(preds.cpu().numpy() * ysd + ymu, 0.0, None)


# ─── DL-Seq: weighted per-epoch loss, case-level sequence (batch fixed, no noise) ────
def fit_predict_rnn_curriculum(
    train_cases: dict[int, dict], test_case: dict, cell_type: str,
    weight_fn: Callable[[int, int, int], float], device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    x, lengths = _pad_seq_batch(seqs, device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model = DeltaMetaRNN(INPUT_DIM, cell_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        w_case = torch.tensor([weight_fn(epoch, epochs, c) for c in train_ids],
                              dtype=torch.float32, device=device)
        w_bt = w_case.unsqueeze(1).expand(-1, y.shape[1])
        opt.zero_grad()
        pred = model(x, lengths)
        diff2 = (pred[mask] - y[mask]) ** 2   # mask BEFORE subtracting -- NaN padding must never enter the op
        wm = w_bt[mask]
        loss = (wm * diff2).sum() / wm.sum().clamp_min(1e-8)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    t0 = time_mod.perf_counter()
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    infer_ms.append((time_mod.perf_counter() - t0) * 1000.0)
    return np.clip(pred, 0.0, None)


def fit_predict_tcn_curriculum(
    train_cases: dict[int, dict], test_case: dict,
    weight_fn: Callable[[int, int, int], float], device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model = FeatTCN(INPUT_DIM, **TCN_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        w_case = torch.tensor([weight_fn(epoch, epochs, c) for c in train_ids],
                              dtype=torch.float32, device=device)
        w_bt = w_case.unsqueeze(1).expand(-1, y.shape[1])
        opt.zero_grad()
        pred = model(x)
        diff2 = (pred[mask] - y[mask]) ** 2   # mask BEFORE subtracting -- NaN padding must never enter the op
        wm = w_bt[mask]
        loss = (wm * diff2).sum() / wm.sum().clamp_min(1e-8)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    t0 = time_mod.perf_counter()
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    infer_ms.append((time_mod.perf_counter() - t0) * 1000.0)
    return np.clip(pred, 0.0, None)


# ─── LOCV runner ──────────────────────────────────────────────────────────────────────
def run_locv_model(
    cases: dict[int, dict], model_name: str, arm_name: str, seed: int,
    collector: list[dict], device: torch.device,
    epochs_rnn: int, epochs_mlp: int, epochs_bnn: int,
    case_scope: list[int], infer_ms: list[float],
) -> float:
    rmses: list[float] = []
    collect_key = f"{model_name}::{arm_name}"

    for tc in case_scope:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in case_scope if c != tc and c in cases}
        test_case = cases[tc]
        dist_map = compute_case_distances(train, test_case)
        weight_fn = make_case_weight_fn(arm_name, dist_map)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_name == "FeatureMLP":
                pred = fit_predict_mlp_curriculum(train, test_case, weight_fn, device, seed, epochs_mlp, infer_ms)
            elif model_name == "BNN":
                pred = fit_predict_bnn_curriculum(train, test_case, weight_fn, device, seed, epochs_bnn, infer_ms)
            elif model_name in ("FeatGRU", "FeatLSTM"):
                pred = fit_predict_rnn_curriculum(train, test_case, model_name, weight_fn, device, seed, epochs_rnn, infer_ms)
            elif model_name == "FeatTCN":
                pred = fit_predict_tcn_curriculum(train, test_case, weight_fn, device, seed, epochs_rnn, infer_ms)
            else:
                raise ValueError(model_name)

        runs = test_case["runs"]
        collect(collector, collect_key, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def plot_case_weight_schedules(rep_test_case: int, cases: dict[int, dict],
                               epochs_by_model: dict[str, int], out_dir: Path) -> None:
    """대표 fold(test=rep_test_case)의 dist-bucket별 weight(epoch) 곡선, arm별/모델군별."""
    train = {c: info for c, info in cases.items() if c != rep_test_case}
    dist_map = compute_case_distances(train, cases[rep_test_case])
    buckets = sorted(set(dist_map.values()))
    colors = {3: "#6b7280", 2: "#2563eb", 1: "#0891b2", 0: "#dc2626"}

    arms_to_plot = list(RAMP_ARMS) + ["StagedHardExclusion"]
    fig, axes = plt.subplots(1, len(arms_to_plot), figsize=(4 * len(arms_to_plot), 3.2), squeeze=False)
    total = next(iter(epochs_by_model.values()))
    for i, arm in enumerate(arms_to_plot):
        ax = axes[0][i]
        weight_fn = make_case_weight_fn(arm, dist_map)
        for b in buckets:
            rep_case = next(c for c, d in dist_map.items() if d == b)
            x = np.arange(total)
            yv = [weight_fn(e, total, rep_case) for e in x]
            ax.plot(x, yv, lw=1.6, color=colors[b], label=f"dist={b}")
        ax.set_title(arm, fontsize=9)
        ax.set_xlabel("epoch"); ax.set_ylabel("case loss weight")
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"I26_S1 — Case-weight Schedules by Arm (fold: test case {rep_test_case})", y=1.02, fontsize=12)
    fig.tight_layout(rect=[0, 0.1, 1, 0.98])
    fig.savefig(out_dir / "case_weight_schedules.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "case_weight_schedules.svg", bbox_inches="tight")
    plt.close(fig)


# ─── Main ───────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="I26_S1: Case-order Curriculum — sibling-similarity-weighted training")
    ap.add_argument("--smoke", action="store_true",
                    help="quick smoke: seeds=[0], epochs_rnn=3/mlp=3/bnn=5, cases=[1,2,3,4]")
    args = ap.parse_args()

    seeds      = [0] if args.smoke else SEEDS
    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    e_rnn      = 3   if args.smoke else RNN_CFG["epochs"]
    e_mlp      = 3   if args.smoke else MLP_EPOCHS
    e_bnn      = 5   if args.smoke else BNN_CFG["epochs"]
    tag        = "smoke_case_order_curriculum" if args.smoke else "case_order_curriculum"

    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I26" / "S1" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I26_S1: Case-order Curriculum (sibling/process-condition similarity) ===")
    log(f"smoke={args.smoke} | seeds={seeds} | cases={case_scope}")
    log(f"epochs: RNN/TCN={e_rnn}, MLP={e_mlp}, BNN={e_bnn}")
    log(f"models ({len(MODELS)}): {MODELS}")
    log(f"arms ({len(ARM_NAMES)}): {ARM_NAMES}")

    log("Loading data...")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run", "smcAC", "smcDC", "vib_table", "vib_spindle",
                                      "AE_table", "AE_spindle"])
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    signal_df  = signal_df[signal_df["case"].isin(case_scope)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    cases = build_raw_cases(signal_df, proc_clean)
    log(f"Cases built: {len(cases)} | run counts: { {c: cases[c]['n_runs'] for c in cases} }")
    if not args.smoke:
        rep_dist = compute_case_distances({c: v for c, v in cases.items() if c != 1}, cases[1])
        log(f"dist buckets for test case=1 (sanity): {rep_dist}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}, INPUT_DIM={INPUT_DIM}")

    pred_rows: list[dict] = []
    infer_ms: list[float] = []
    model_arm_results: dict[str, dict[str, float]] = {}
    t0 = time_mod.time()

    for model_name in MODELS:
        model_arm_results[model_name] = {}
        log(f"\n{'='*60}")
        log(f"Model: {model_name}")
        t_model = time_mod.time()
        for arm_name in ARM_NAMES:
            seed_rmses: list[float] = []
            for seed in seeds:
                rmse = run_locv_model(
                    cases, model_name, arm_name, seed, pred_rows,
                    device, e_rnn, e_mlp, e_bnn, case_scope, infer_ms,
                )
                seed_rmses.append(rmse)
                log(f"  {arm_name:<24} seed={seed}  RMSE={rmse:.6f}")
            mu = float(np.mean(seed_rmses)); std = float(np.std(seed_rmses))
            model_arm_results[model_name][arm_name] = mu
            log(f"  → {arm_name:<22} mean RMSE={mu:.6f} ±{std:.6f}")
        log(f"  [{model_name} done in {time_mod.time()-t_model:.0f}s]")

    # ─── Artifacts ────────────────────────────────────────────────────────────────────
    pred_df   = save_predictions(pred_rows, out_dir / "metrics")
    metrics   = locv_metrics_from_predictions(pred_df)
    metrics_x1 = locv_metrics_excluding_case1(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    metrics_x1.to_csv(out_dir / "metrics" / "locv_metrics_excl_case1.csv", index=False)

    plot_case_trajectories(
        pred_df, out_dir / "figures",
        title="I26_S1 Case-order Curriculum — FeatGRU/FeatLSTM/FeatTCN/FeatureMLP/BNN",
        models=[f"{m}::{a}" for m in MODELS for a in ARM_NAMES],
    )
    if not args.smoke:
        epochs_by_model = {"FeatGRU": e_rnn, "FeatLSTM": e_rnn, "FeatTCN": e_rnn,
                           "FeatureMLP": e_mlp, "BNN": e_bnn}
        plot_case_weight_schedules(1, cases, epochs_by_model, out_dir / "figures")

    log("\n=== LOCV metrics (observed-VB-only, case-mean->seed mean±std) ===")
    met = metrics.set_index("model")
    for m in MODELS:
        for arm in ARM_NAMES:
            key = f"{m}::{arm}"
            if key in met.index:
                r = met.loc[key]
                log(f"  {key:<40} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f} "
                    f"R2={r['r2_mean']:.4f} MAE={r['mae_mean']:.6f}")

    log("\n=== ARM×MODEL summary (mean RMSE across seeds) ===")
    log(f"{'Model':<12}" + "".join(f"  {a:<22}" for a in ARM_NAMES))
    for model_name in MODELS:
        row_str = f"{model_name:<12}"
        for arm in ARM_NAMES:
            v = model_arm_results[model_name].get(arm, float("nan"))
            row_str += f"  {v:.6f}              "
        log(row_str)

    summary = {
        "experiment": "I26_S1_case_order_curriculum",
        "smoke": args.smoke,
        "models": MODELS,
        "arms": ARM_NAMES,
        "ramp_start_frac": {k: v for k, v in {**{"CaseCurriculum_mild": MILD_START_FRAC,
                                                  "CaseCurriculum_default": FORWARD_START_FRAC,
                                                  "CaseCurriculum_strong": STRONG_START_FRAC,
                                                  "AntiCaseCurriculum": ANTI_START_FRAC}}.items()},
        "seeds": seeds,
        "case_scope": case_scope,
        "epochs_rnn": e_rnn, "epochs_mlp": e_mlp, "epochs_bnn": e_bnn,
        "input_dim": INPUT_DIM,
        "extrapolated_runs": {f"{c}_{r}": vb for (c, r), vb in EXTRAPOLATED_RUNS.items()},
        "similarity_metric": "Hamming distance over (DOC,feed,material), 0=sibling..3=all differ",
        "noise_aug": "none (single-variable isolation vs I5)",
        "metrics": metrics.to_dict(orient="records"),
        "metrics_excl_case1": metrics_x1.to_dict(orient="records"),
        "inference_time_ms_mean": float(np.mean(infer_ms)) if infer_ms else float("nan"),
        "inference_time_ms_total": float(np.sum(infer_ms)) if infer_ms else float("nan"),
        "inference_calls": len(infer_ms),
        "elapsed_sec": round(time_mod.time() - t0, 1),
        "timestamp": ts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_sec']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
