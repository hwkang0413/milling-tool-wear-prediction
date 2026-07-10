#!/usr/bin/env python3
"""I5_S3: Noise-augmentation ORDER ablation — Delta→NoiseAug vs NoiseAug→Delta.

Every noise-aug script so far (I4, I5_S1/S2, I8, I13/I14/I15's noise_alpha) adds Gaussian
noise to the RAW per-run stat features first, THEN computes delta = raw_noised -
raw_noised[reference run]:
    delta = (raw + eps_i) - (raw[ref] + eps_ref) = delta_true + (eps_i - eps_ref)
This means (a) the reference run's own noise draw contaminates every delta in that
epoch (all deltas in a case share the same eps_ref), and (b) the effective noise on the
delta is a difference of two independent draws, i.e. variance 2*sigma^2, not sigma^2.

This script tests the reverse order: compute delta from *clean* raw first, then add
noise directly to the delta (meta untouched either way — process conditions aren't
signal-derived):
    delta = raw - raw[reference]          (deterministic, clean)
    delta_noised = delta + eps            (single independent noise draw per delta)
sigma is recomputed as alpha * std(delta) (not std(raw)) so the "noise as a fraction of
feature scale" semantics stay comparable between orders.

Same 13-model pool, same alpha sweep (Baseline + {0.10,0.15,0.20,0.25,0.30}), same
architectures/hyperparameters as I5_S2 — only this ordering changes. I5_S2's own results
serve as the "NoiseAug→Delta" (original order) comparison; not re-run here.

Output: experiments/executions/class_I/I5/S3/{timestamp}_noise_aug_delta_order_3stat/
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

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

from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, META_FEATURES, SEEDS as _SEEDS_SHARED, THRESH,
    INPUT_DIM, MASK, N_STAT, ALPHA_CONDITIONS, ML_MODELS, DL_TAB_MODELS, DL_SEQ_MODELS, ALL_MODELS,
    RNN_CFG, XGB_CFG, RF_CFG, MLP_EPOCHS, MLP_LR, MLP_HIDDEN, BNN_CFG, TCN_CFG,
    parse_signal, preprocess, obs_mask, build_raw_cases,
    FeatMLP, BNNMlp, DeltaMetaRNN, FeatTCN, make_sklearn_model, _NEEDS_SCALE,
)

SEEDS = list(_SEEDS_SHARED)


# ─── Delta-then-noise feature construction ───────────────────────────────────
def compute_sigma_delta(train_cases: dict[int, dict], alpha: float) -> np.ndarray:
    """alpha * std(delta), not std(raw) — delta's own scale (order-appropriate)."""
    all_delta = np.concatenate([info["raw"] - info["raw"][0] for info in train_cases.values()], axis=0)
    return np.maximum(alpha * np.std(all_delta, axis=0, ddof=1), 1e-8).astype(np.float32)


def raw_to_delta_meta_noised_after(raw_mat: np.ndarray, meta: np.ndarray,
                                    sigma: np.ndarray | None, rng: np.random.Generator | None) -> np.ndarray:
    """delta computed from CLEAN raw first, noise added to delta afterward (reverse order)."""
    delta = raw_mat - raw_mat[0]
    delta = np.where(np.isfinite(delta), delta, 0.0).astype(np.float32)
    if sigma is not None:
        delta = delta + rng.normal(0.0, 1.0, delta.shape).astype(np.float32) * sigma
    return np.concatenate([delta, meta], axis=1).astype(np.float32)


def build_noisy_flat_delta_order(train_cases: dict[int, dict], sigma: np.ndarray | None,
                                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for info in train_cases.values():
        X.append(raw_to_delta_meta_noised_after(info["raw"], info["meta"], sigma, rng))
        y.append(info["vb"])
    return np.vstack(X).astype(np.float32), np.concatenate(y).astype(np.float32)


# ─── ML: one-shot noise per seed ─────────────────────────────────────────────
def fit_predict_ml(name: str, train_cases: dict, test_case: dict,
                    sigma: np.ndarray | None, seed: int, rng: np.random.Generator) -> np.ndarray:
    X_tr, y_tr = build_noisy_flat_delta_order(train_cases, sigma, rng)
    X_te = raw_to_delta_meta_noised_after(test_case["raw"], test_case["meta"], None, None)  # test always clean
    scaler = StandardScaler()
    if name in _NEEDS_SCALE:
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
    m = make_sklearn_model(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X_tr, y_tr)
        pred = np.clip(np.asarray(m.predict(X_te)).ravel(), 0.0, None)
    return pred


# ─── DL-Tab: per-epoch noise, run-independent ────────────────────────────────
def _fit_scaler_clean(train_cases: dict) -> StandardScaler:
    X = np.vstack([raw_to_delta_meta_noised_after(info["raw"], info["meta"], None, None)
                   for info in train_cases.values()])
    return StandardScaler().fit(X)


def fit_predict_mlp(train_cases: dict, test_case: dict, sigma: np.ndarray | None,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta_noised_after(test_case["raw"], test_case["meta"], None, None)),
                        dtype=torch.float32).to(device)

    model = FeatMLP(INPUT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        X_raw, y_raw = build_noisy_flat_delta_order(train_cases, sigma, rng)
        X_t = torch.tensor(scaler.transform(X_raw), dtype=torch.float32).to(device)
        y_t = torch.tensor(y_raw, dtype=torch.float32).to(device)
        opt.zero_grad()
        ((model(X_t) - y_t) ** 2).mean().backward()
        opt.step(); sch.step()

    model.eval()
    with torch.no_grad():
        return np.clip(model(X_te).cpu().numpy(), 0.0, None)


def fit_predict_bnn(train_cases: dict, test_case: dict, sigma: np.ndarray | None,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta_noised_after(test_case["raw"], test_case["meta"], None, None)),
                        dtype=torch.float32).to(device)

    all_vb = np.concatenate([info["vb"] for info in train_cases.values()])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = BNNMlp(INPUT_DIM, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])

    model.train()
    for _ in range(epochs):
        X_raw, y_raw = build_noisy_flat_delta_order(train_cases, sigma, rng)
        X_t = torch.tensor(scaler.transform(X_raw), dtype=torch.float32).to(device)
        y_t = torch.tensor((y_raw - ymu) / ysd, dtype=torch.float32).to(device)
        opt.zero_grad()
        ((model(X_t) - y_t) ** 2).mean().backward()
        opt.step()

    model.train()  # MC dropout
    with torch.no_grad():
        preds = torch.stack([model(X_te) for _ in range(BNN_CFG["mc"])], 0).mean(0)
    return np.clip(preds.cpu().numpy() * ysd + ymu, 0.0, None)


# ─── DL-Seq: per-epoch noise, case-level sequence ────────────────────────────
def _pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict_rnn(train_cases: dict, test_case: dict, cell_type: str, sigma: np.ndarray | None,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNN(INPUT_DIM, cell_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = [raw_to_delta_meta_noised_after(train_cases[c]["raw"], train_cases[c]["meta"], sigma, rng)
                for c in train_ids]
        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta_noised_after(test_case["raw"], test_case["meta"], None, None)
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_tcn(train_cases: dict, test_case: dict, sigma: np.ndarray | None,
                     device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCN(INPUT_DIM, **TCN_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = [raw_to_delta_meta_noised_after(train_cases[c]["raw"], train_cases[c]["meta"], sigma, rng)
                for c in train_ids]
        tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta_noised_after(test_case["raw"], test_case["meta"], None, None)
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


# ─── LOCV runner ──────────────────────────────────────────────────────────────
def run_locv_model(cases: dict, model_name: str, arm_name: str, alpha: float | None, seed: int,
                    collector: list[dict], device: torch.device,
                    epochs_rnn: int, epochs_mlp: int, epochs_bnn: int, case_scope: list[int]) -> float:
    rng = np.random.default_rng(seed)
    rmses: list[float] = []
    collect_key = f"{model_name}::{arm_name}"

    for tc in case_scope:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in case_scope if c != tc and c in cases}
        sigma = compute_sigma_delta(train, alpha) if alpha is not None else None
        test_case = cases[tc]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_name in ML_MODELS:
                pred = fit_predict_ml(model_name, train, test_case, sigma, seed, rng)
            elif model_name == "FeatureMLP":
                pred = fit_predict_mlp(train, test_case, sigma, device, seed, epochs_mlp)
            elif model_name == "BNN":
                pred = fit_predict_bnn(train, test_case, sigma, device, seed, epochs_bnn)
            elif model_name in ("FeatGRU", "FeatLSTM"):
                pred = fit_predict_rnn(train, test_case, model_name, sigma, device, seed, epochs_rnn)
            elif model_name == "FeatTCN":
                pred = fit_predict_tcn(train, test_case, sigma, device, seed, epochs_rnn)
            else:
                raise ValueError(model_name)

        runs = test_case["runs"]
        collect(collector, collect_key, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum() > 0:
            rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][obs], pred[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="I5_S3: Noise-aug ORDER ablation — Delta→NoiseAug")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds      = [0] if args.smoke else SEEDS
    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    alphas     = [0.15] if args.smoke else ALPHA_CONDITIONS
    e_rnn      = 3 if args.smoke else RNN_CFG["epochs"]
    e_mlp      = 3 if args.smoke else MLP_EPOCHS
    e_bnn      = 5 if args.smoke else BNN_CFG["epochs"]
    tag        = "smoke_noise_aug_delta_order_3stat" if args.smoke else "noise_aug_delta_order_3stat"

    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I5" / "S3" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I5_S3: Noise-aug order ablation — Delta→NoiseAug (compare vs I5_S2 NoiseAug→Delta) ===")
    log(f"smoke={args.smoke} | seeds={seeds} | cases={case_scope}")
    log(f"alpha conditions: {alphas}")
    log(f"models ({len(ALL_MODELS)}): {ALL_MODELS}")

    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    signal_df  = signal_df[signal_df["case"].isin(case_scope)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    cases = build_raw_cases(signal_df, proc_clean)
    log(f"Cases built: {len(cases)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}, INPUT_DIM={INPUT_DIM}")

    arms: dict[str, float | None] = {"Baseline": None}
    for a in alphas:
        arms[f"NoiseAug_a{int(a * 100):02d}"] = a

    pred_rows: list[dict] = []
    model_arm_results: dict[str, dict[str, float]] = {}
    t0 = time_mod.time()

    for model_name in ALL_MODELS:
        model_arm_results[model_name] = {}
        log(f"\n{'='*60}\nModel: {model_name}")
        t_model = time_mod.time()
        for arm_name, alpha in arms.items():
            seed_rmses: list[float] = []
            for seed in seeds:
                rmse = run_locv_model(cases, model_name, arm_name, alpha, seed, pred_rows,
                                       device, e_rnn, e_mlp, e_bnn, case_scope)
                seed_rmses.append(rmse)
                log(f"  {arm_name:<18} seed={seed}  RMSE={rmse:.6f}")
            mu = float(np.mean(seed_rmses)); std = float(np.std(seed_rmses))
            model_arm_results[model_name][arm_name] = mu
            log(f"  → {arm_name:<16} mean RMSE={mu:.6f} ±{std:.6f}")
        log(f"  [{model_name} done in {time_mod.time()-t_model:.0f}s]")
        pred_df = save_predictions(pred_rows, out_dir / "metrics")
        metrics = locv_metrics_from_predictions(pred_df)
        metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures",
                            title="I5_S3: Delta→NoiseAug order ablation", models=list(model_arm_results))

    log("\n=== ARM×MODEL summary (Delta→NoiseAug order) ===")
    log(f"{'Model':<14}" + "".join(f"  {a:<17}" for a in arms))
    for model_name in ALL_MODELS:
        row_str = f"{model_name:<14}"
        for arm in arms:
            v = model_arm_results[model_name].get(arm, float("nan"))
            row_str += f"  {v:.6f}        "
        log(row_str)

    summary = {
        "experiment": "I5_S3_noise_aug_delta_order_3stat",
        "order": "delta_then_noise",
        "alpha_conditions": alphas, "arms": list(arms), "models": ALL_MODELS, "seeds": seeds,
        "case_scope": case_scope, "epochs_rnn": e_rnn, "epochs_mlp": e_mlp, "epochs_bnn": e_bnn,
        "input_dim": INPUT_DIM,
        "metrics": metrics.to_dict(orient="records"),
        "elapsed_sec": round(time_mod.time() - t0, 1), "timestamp": ts,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_sec']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
