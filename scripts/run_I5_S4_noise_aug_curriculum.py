#!/usr/bin/env python3
"""I5_S4: Curriculum-scheduled Feature Noise Augmentation — per-epoch DL models only.

I5_S1/S2 fixed alpha (noise_std/feature_std ratio) constant across all epochs of a run.
This experiment tests scheduling alpha over the epoch axis instead of holding it fixed —
a curriculum-learning idea: start training on "easy" (weak-noise / near-clean) samples
and progressively increase noise strength toward the end of training, on the intuition
that the model should first learn clean structure before being asked to be robust to
strong perturbations.

Scope: only the 5 models whose I5_S2 noise mechanism is *per-epoch* (fresh noise draw
every training epoch) — FeatureMLP, BNN, FeatGRU, FeatLSTM, FeatTCN. The 8 ML models use
one-shot per-seed noise (no epoch axis to schedule over) and are out of scope here.

Arms (6, all vs no-noise Baseline):
  - Baseline              : no noise (sigma=0 all epochs)
  - Fixed_best            : constant alpha = each model's own I5_S2 best arm
                             (FeatLSTM=0.20, FeatGRU=0.25, FeatTCN=0.30, BNN=0.30,
                             FeatureMLP=0.25) — reproduces I5_S2 as an in-run sanity
                             anchor and same-seed reference point for the arms below.
  - Curriculum_00to30     : linear ramp alpha: epoch0=0.00 -> last epoch=0.30
  - Curriculum_10to30     : linear ramp alpha: epoch0=0.10 -> last epoch=0.30
  - Curriculum_00to40     : linear ramp alpha: epoch0=0.00 -> last epoch=0.40 (tests
                             whether curriculum "eases in" to an alpha higher than the
                             0.10-0.30 range I5_S2 swept, where BNN/FeatTCN/FeatureMLP
                             were still improving monotonically at the top of that range)
  - AntiCurriculum_30to00 : reverse ramp alpha: epoch0=0.30 -> last epoch=0.00 (direction
                             control — noise strong when CosineAnnealingLR's LR is also
                             high (early), tapering together with LR by the end, vs the
                             forward curriculum where noise and LR move in *opposite*
                             directions)

Mechanism unchanged from I5_S2 otherwise: sigma = alpha(epoch) * std(train raw features),
noise added to raw stat features before delta computation (NoiseAug->Delta order, per
I5_S3's finding that this order is the one that benefits the Run-Sequential models this
project's hypothesis centers on). Same 15-case LOCV, 5 seeds, current official A5(3-stat)
+ C7R8 protocol as I5_S2. Hyperparameters loaded from configs/models/*.yaml (new-experiment
policy, 2026-07-06) rather than re-hardcoded.

Reuses I5_S2's data pipeline (parse/extract/build_raw_cases/preprocess/raw_to_delta_meta,
model classes, add_noise) verbatim by import — only the per-epoch alpha (constant -> a
schedule function of epoch index) and the model subset change.

출력: experiments/executions/class_I/I5/S4/<ts>_noise_aug_curriculum/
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories,
    locv_metrics_from_predictions, locv_metrics_excluding_case1, inference_timer,
)
from _configs import load_model_config  # noqa: E402
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS, SEEDS, INPUT_DIM,
    preprocess, obs_mask, build_raw_cases, raw_to_delta_meta, add_noise,
    build_noisy_flat, FeatMLP, BNNMlp, DeltaMetaRNN, FeatTCN, _fit_scaler_clean,
    _pad_seq_batch,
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
               grad_clip=_lstm_cfg["training"]["grad_clip"])   # shared by FeatGRU/FeatLSTM/FeatTCN training loop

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

MODELS = ["FeatGRU", "FeatLSTM", "FeatTCN", "FeatureMLP", "BNN"]   # per-epoch-noise subset only

# I5_S2 (2026-07-07, 3-stat+C7R8) best fixed arm per model — Fixed_best reference point
BEST_ALPHA = {"FeatLSTM": 0.20, "FeatGRU": 0.25, "FeatTCN": 0.30, "BNN": 0.30, "FeatureMLP": 0.25}

ARM_ENDPOINTS = {   # arm -> (alpha at epoch 0, alpha at last epoch), linear interpolation
    "Curriculum_00to30": (0.00, 0.30),
    "Curriculum_10to30": (0.10, 0.30),
    "Curriculum_00to40": (0.00, 0.40),
    "AntiCurriculum_30to00": (0.30, 0.00),
}
ARM_NAMES = ["Baseline", "Fixed_best"] + list(ARM_ENDPOINTS)


def make_schedule(arm_name: str, model_name: str) -> Callable[[int, int], float] | None:
    """arm/model -> f(epoch, total_epochs) -> alpha, or None for Baseline (no noise)."""
    if arm_name == "Baseline":
        return None
    if arm_name == "Fixed_best":
        a = BEST_ALPHA[model_name]
        return lambda epoch, total, _a=a: _a
    start, end = ARM_ENDPOINTS[arm_name]

    def _sched(epoch: int, total: int, s=start, e=end) -> float:
        if total <= 1:
            return e
        return s + (e - s) * (epoch / (total - 1))
    return _sched


def compute_base_std(train_cases: dict[int, dict]) -> np.ndarray:
    all_raw = np.concatenate([info["raw"] for info in train_cases.values()], axis=0)
    return np.std(all_raw, axis=0, ddof=1).astype(np.float32)


def sigma_for_alpha(base_std: np.ndarray, alpha: float) -> np.ndarray | None:
    if alpha <= 0:
        return None
    return np.maximum(alpha * base_std, 1e-8).astype(np.float32)


# ─── DL-Tab: per-epoch scheduled noise, run-independent ──────────────────────────────
def fit_predict_mlp_curriculum(
    train_cases: dict[int, dict], test_case: dict,
    schedule: Callable[[int, int], float] | None, device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)
    base_std = compute_base_std(train_cases)

    model = FeatMLP(INPUT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        alpha_e = schedule(epoch, epochs) if schedule is not None else 0.0
        sigma = sigma_for_alpha(base_std, alpha_e)
        X_raw, y_raw = build_noisy_flat(train_cases, sigma, rng)
        X_t = torch.tensor(scaler.transform(X_raw), dtype=torch.float32).to(device)
        y_t = torch.tensor(y_raw, dtype=torch.float32).to(device)
        opt.zero_grad()
        ((model(X_t) - y_t) ** 2).mean().backward()
        opt.step(); sch.step()

    model.eval()
    t0 = time_mod.perf_counter()
    with torch.no_grad():
        pred = np.clip(model(X_te).cpu().numpy(), 0.0, None)
    infer_ms.append((time_mod.perf_counter() - t0) * 1000.0)
    return pred


def fit_predict_bnn_curriculum(
    train_cases: dict[int, dict], test_case: dict,
    schedule: Callable[[int, int], float] | None, device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32).to(device)
    base_std = compute_base_std(train_cases)

    all_vb = np.concatenate([info["vb"] for info in train_cases.values()])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = BNNMlp(INPUT_DIM, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])

    model.train()
    for epoch in range(epochs):
        alpha_e = schedule(epoch, epochs) if schedule is not None else 0.0
        sigma = sigma_for_alpha(base_std, alpha_e)
        X_raw, y_raw = build_noisy_flat(train_cases, sigma, rng)
        X_t = torch.tensor(scaler.transform(X_raw), dtype=torch.float32).to(device)
        y_t = torch.tensor((y_raw - ymu) / ysd, dtype=torch.float32).to(device)
        opt.zero_grad()
        ((model(X_t) - y_t) ** 2).mean().backward()
        opt.step()

    model.train()   # MC dropout: keep dropout active at inference
    t0 = time_mod.perf_counter()
    with torch.no_grad():
        preds = torch.stack([model(X_te) for _ in range(BNN_CFG["mc"])], 0).mean(0)
    infer_ms.append((time_mod.perf_counter() - t0) * 1000.0)
    return np.clip(preds.cpu().numpy() * ysd + ymu, 0.0, None)


# ─── DL-Seq: per-epoch scheduled noise, case-level sequence ──────────────────────────
def fit_predict_rnn_curriculum(
    train_cases: dict[int, dict], test_case: dict, cell_type: str,
    schedule: Callable[[int, int], float] | None, device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    base_std = compute_base_std(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNN(INPUT_DIM, cell_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        alpha_e = schedule(epoch, epochs) if schedule is not None else 0.0
        sigma = sigma_for_alpha(base_std, alpha_e)
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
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
    schedule: Callable[[int, int], float] | None, device: torch.device,
    seed: int, epochs: int, infer_ms: list[float],
) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    base_std = compute_base_std(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCN(INPUT_DIM, **TCN_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        alpha_e = schedule(epoch, epochs) if schedule is not None else 0.0
        sigma = sigma_for_alpha(base_std, alpha_e)
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
                for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x)[mask] - y[mask]) ** 2).mean()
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
    schedule = make_schedule(arm_name, model_name)

    for tc in case_scope:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in case_scope if c != tc and c in cases}
        test_case = cases[tc]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_name == "FeatureMLP":
                pred = fit_predict_mlp_curriculum(train, test_case, schedule, device, seed, epochs_mlp, infer_ms)
            elif model_name == "BNN":
                pred = fit_predict_bnn_curriculum(train, test_case, schedule, device, seed, epochs_bnn, infer_ms)
            elif model_name in ("FeatGRU", "FeatLSTM"):
                pred = fit_predict_rnn_curriculum(train, test_case, model_name, schedule, device, seed, epochs_rnn, infer_ms)
            elif model_name == "FeatTCN":
                pred = fit_predict_tcn_curriculum(train, test_case, schedule, device, seed, epochs_rnn, infer_ms)
            else:
                raise ValueError(model_name)

        runs = test_case["runs"]
        collect(collector, collect_key, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def plot_alpha_schedules(epochs_by_model: dict[str, int], out_dir: Path) -> None:
    """arm별 alpha(epoch) 곡선 — 모델마다 총 epoch 수가 달라 별도 서브플롯."""
    colors = {"Fixed_best": "#6b7280", "Curriculum_00to30": "#2563eb",
              "Curriculum_10to30": "#0891b2", "Curriculum_00to40": "#7c3aed",
              "AntiCurriculum_30to00": "#dc2626"}
    fig, axes = plt.subplots(1, len(epochs_by_model), figsize=(4 * len(epochs_by_model), 3.2), squeeze=False)
    for i, (model_name, total) in enumerate(epochs_by_model.items()):
        ax = axes[0][i]
        x = np.arange(total)
        for arm in ["Fixed_best"] + list(ARM_ENDPOINTS):
            sched = make_schedule(arm, model_name)
            y = [sched(e, total) for e in x]
            ax.plot(x, y, lw=1.6, color=colors[arm], label=arm)
        ax.set_title(model_name, fontsize=10)
        ax.set_xlabel("epoch"); ax.set_ylabel("alpha")
        ax.set_ylim(-0.02, 0.42)
        ax.tick_params(labelsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle("I5_S4 — Noise Alpha Schedules by Arm", y=1.02, fontsize=12)
    fig.tight_layout(rect=[0, 0.08, 1, 0.98])
    fig.savefig(out_dir / "alpha_schedules.png", dpi=140, bbox_inches="tight")
    fig.savefig(out_dir / "alpha_schedules.svg", bbox_inches="tight")
    plt.close(fig)


# ─── Main ───────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="I5_S4: Curriculum-scheduled Noise Aug — DL per-epoch models")
    ap.add_argument("--smoke", action="store_true",
                    help="quick smoke: seeds=[0], epochs_rnn=3/mlp=3/bnn=5, cases=[1,2,3,4]")
    args = ap.parse_args()

    seeds      = [0] if args.smoke else SEEDS
    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    e_rnn      = 3   if args.smoke else RNN_CFG["epochs"]
    e_mlp      = 3   if args.smoke else MLP_EPOCHS
    e_bnn      = 5   if args.smoke else BNN_CFG["epochs"]
    tag        = "smoke_noise_aug_curriculum" if args.smoke else "noise_aug_curriculum"

    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I5" / "S4" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I5_S4: Curriculum-scheduled Feature Noise Aug — DL per-epoch models ===")
    log(f"smoke={args.smoke} | seeds={seeds} | cases={case_scope}")
    log(f"epochs: RNN/TCN={e_rnn}, MLP={e_mlp}, BNN={e_bnn}")
    log(f"models ({len(MODELS)}): {MODELS}")
    log(f"arms ({len(ARM_NAMES)}): {ARM_NAMES}")
    log(f"BEST_ALPHA (Fixed_best per model): {BEST_ALPHA}")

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
        title="I5_S4 Curriculum Noise Aug — FeatGRU/FeatLSTM/FeatTCN/FeatureMLP/BNN",
        models=[f"{m}::{a}" for m in MODELS for a in ARM_NAMES],
    )
    epochs_by_model = {"FeatGRU": e_rnn, "FeatLSTM": e_rnn, "FeatTCN": e_rnn,
                       "FeatureMLP": e_mlp, "BNN": e_bnn}
    plot_alpha_schedules(epochs_by_model, out_dir / "figures")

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
        "experiment": "I5_S4_noise_aug_curriculum",
        "smoke": args.smoke,
        "models": MODELS,
        "arms": ARM_NAMES,
        "arm_endpoints": ARM_ENDPOINTS,
        "best_alpha_fixed_ref": BEST_ALPHA,
        "seeds": seeds,
        "case_scope": case_scope,
        "epochs_rnn": e_rnn, "epochs_mlp": e_mlp, "epochs_bnn": e_bnn,
        "input_dim": INPUT_DIM,
        "extrapolated_runs": {f"{c}_{r}": vb for (c, r), vb in EXTRAPOLATED_RUNS.items()},
        "noise_target": "raw_features_before_delta (NoiseAug->Delta order, I5_S3-confirmed for RS)",
        "noise_strategy": "per-epoch, alpha scheduled by epoch index (see arm_endpoints)",
        "metrics": metrics.to_dict(orient="records"),
        "metrics_excl_case1": metrics_x1.to_dict(orient="records"),
        "inference_time_ms_mean": float(np.mean(infer_ms)) if infer_ms else float("nan"),
        "inference_time_ms_total": float(np.sum(infer_ms)) if infer_ms else float("nan"),
        "inference_calls": len(infer_ms),
        "elapsed_sec": round(time_mod.time() - t0, 1),
        "timestamp": ts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_sec']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
