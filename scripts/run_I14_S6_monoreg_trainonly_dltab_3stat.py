#!/usr/bin/env python3
"""I14_S6: MonoReg train-only on non-Feat* DL-tab models.

Applies the same run-order monotonicity regularization idea to FeatureMLP and BNN
(run-independent DL-tab models) by evaluating the model over each training case's
own run sequence and averaging mono_loss across training cases. The held-out test
case is never forward-passed during training.

Controls:
  - current A5 3-stat + C7R8 protocol from I5_S2
  - FeatureMLP noise_alpha=0.25 and BNN noise_alpha=0.30, matching each model's
    best I5_S2 arm used in the I16 leakage-free pool
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions  # noqa: E402
from _i14_monoreg_runner import DWA_TAU, MONO_MARGIN, MONO_TAU_D, dwa_weights, mono_loss  # noqa: E402
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    BNNMlp,
    BNN_CFG,
    CASE_SCOPE,
    INPUT_DIM,
    MLP_EPOCHS,
    MLP_LR,
    NON_OBSERVED_RUNS,
    SENSORS,
    FeatMLP,
    add_noise,
    build_raw_cases,
    compute_sigma,
    obs_mask,
    preprocess,
    raw_to_delta_meta,
)

SEEDS = [0, 1, 2, 3, 4]

MODEL_PARAMS = {
    "FeatureMLP": {"noise_alpha": 0.25, "epochs": MLP_EPOCHS},
    "BNN": {"noise_alpha": 0.30, "epochs": BNN_CFG["epochs"]},
}

I5_BEST = {
    "FeatureMLP": 0.12002372220390478,
    "BNN": 0.11420193093151547,
}
I5_BASELINE = {
    "FeatureMLP": 0.122459,  # I5_S2 FeatureMLP::Baseline
    "BNN": 0.119790,         # I5_S2 BNN::Baseline
}


def _fit_scaler_clean(train_cases: dict[int, dict]):
    from sklearn.preprocessing import StandardScaler

    X = np.vstack([raw_to_delta_meta(info["raw"], info["meta"]) for info in train_cases.values()])
    return StandardScaler().fit(X)


def mono_loss_train_cases(
    preds_by_case: list[torch.Tensor],
    margin: float,
    tau_d: float,
    device: torch.device,
) -> torch.Tensor:
    losses = [mono_loss(p, margin, tau_d, device) for p in preds_by_case if p.numel() >= 2]
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def build_train_case_tensors(
    train_cases: dict[int, dict],
    sigma: np.ndarray | None,
    rng: np.random.Generator,
    scaler,
    device: torch.device,
    normalize_y: bool,
    ymu: float = 0.0,
    ysd: float = 1.0,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    flat_x, flat_y = [], []
    for info in train_cases.values():
        raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
        x_np = scaler.transform(raw_to_delta_meta(raw, info["meta"]))
        y_np = info["vb"].astype(np.float32)
        if normalize_y:
            y_np = ((y_np - ymu) / ysd).astype(np.float32)
        x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_np, dtype=torch.float32, device=device)
        xs.append(x_t)
        ys.append(y_t)
        flat_x.append(x_t)
        flat_y.append(y_t)
    return xs, ys, torch.cat(flat_x, dim=0), torch.cat(flat_y, dim=0)


def fit_predict_featuremlp_monoreg(
    train_cases: dict[int, dict],
    test_case: dict,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    epochs: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32, device=device)
    model = FeatMLP(INPUT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    hist_source: list[float] = []
    hist_mono: list[float] = []
    model.train()
    for epoch in range(epochs):
        xs, ys, X_flat, y_flat = build_train_case_tensors(
            train_cases, sigma, rng, scaler, device, normalize_y=False
        )
        opt.zero_grad()
        pred_flat = model(X_flat)
        mse = ((pred_flat - y_flat) ** 2).mean()
        pred_cases = [model(x) for x in xs]
        l_mono = mono_loss_train_cases(pred_cases, MONO_MARGIN, MONO_TAU_D, device)
        hist_source.append(float(mse.detach().cpu()))
        hist_mono.append(float(l_mono.detach().cpu()))
        lam_s, lam_m = dwa_weights(hist_source, hist_mono, epoch, DWA_TAU)
        loss = lam_s * mse + lam_m * l_mono
        loss.backward()
        opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        pred = model(X_te).cpu().numpy()
    return np.clip(pred, 0.0, None)


def fit_predict_bnn_monoreg(
    train_cases: dict[int, dict],
    test_case: dict,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    epochs: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    scaler = _fit_scaler_clean(train_cases)
    X_te = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                        dtype=torch.float32, device=device)
    all_vb = np.concatenate([info["vb"] for info in train_cases.values()])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = BNNMlp(INPUT_DIM, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])

    hist_source: list[float] = []
    hist_mono: list[float] = []
    model.train()
    for epoch in range(epochs):
        xs, ys, X_flat, y_flat = build_train_case_tensors(
            train_cases, sigma, rng, scaler, device, normalize_y=True, ymu=ymu, ysd=ysd
        )
        opt.zero_grad()
        pred_flat = model(X_flat)
        mse = ((pred_flat - y_flat) ** 2).mean()
        pred_cases = [model(x) for x in xs]
        l_mono = mono_loss_train_cases(pred_cases, MONO_MARGIN, MONO_TAU_D, device)
        hist_source.append(float(mse.detach().cpu()))
        hist_mono.append(float(l_mono.detach().cpu()))
        lam_s, lam_m = dwa_weights(hist_source, hist_mono, epoch, DWA_TAU)
        loss = lam_s * mse + lam_m * l_mono
        loss.backward()
        opt.step()

    model.train()  # MC dropout
    with torch.no_grad():
        pred = torch.stack([model(X_te) for _ in range(BNN_CFG["mc"])], 0).mean(0).cpu().numpy()
    return np.clip(pred * ysd + ymu, 0.0, None)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I14/S6" / f"{ts}_monoreg_trainonly_dltab_3stat{suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I14_S6: MonoReg train-only on DL-tab models (FeatureMLP/BNN) ===")
    log(f"models={MODEL_PARAMS} seeds={seeds}")
    log(f"I5 best refs={I5_BEST}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows = []
    results = {}
    t_total = time_mod.time()
    for model_name, params in MODEL_PARAMS.items():
        t0 = time_mod.time()
        epochs = 3 if args.smoke else int(params["epochs"])
        noise_alpha = float(params["noise_alpha"])
        seed_rmses = []
        for seed in seeds:
            fold_rmses = []
            for tc in CASE_SCOPE:
                if tc not in all_cases:
                    continue
                train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                sigma = compute_sigma(train, noise_alpha)
                test_case = all_cases[tc]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if model_name == "FeatureMLP":
                        pred = fit_predict_featuremlp_monoreg(train, test_case, sigma, device, seed, epochs)
                    elif model_name == "BNN":
                        pred = fit_predict_bnn_monoreg(train, test_case, sigma, device, seed, epochs)
                    else:
                        raise ValueError(model_name)
                runs = test_case["runs"]
                collect(pred_rows, model_name, seed, tc, runs, test_case["vb"], pred, NON_OBSERVED_RUNS)
                omask = obs_mask(tc, runs)
                if omask.sum():
                    fold_rmses.append(float(np.sqrt(mean_squared_error(test_case["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
            seed_rmses.append(seed_rmse)
            log(f"  {model_name:<10} seed={seed} RMSE={seed_rmse:.6f}")
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        results[model_name] = {"mean": mu, "std": sd, "seed_rmses": seed_rmses}
        log(f"  -> {model_name:<10} MonoReg-trainonly={mu:.6f}±{sd:.6f} "
            f"I5_best={I5_BEST[model_name]:.6f}  Δ={mu - I5_BEST[model_name]:+.6f} "
            f"[{time_mod.time() - t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics/locv_metrics.csv", index=False)
    plot_case_trajectories(pred_df, out_dir / "figures", title="I14_S6: DL-tab MonoReg train-only")

    summary = {
        "experiment": "I14_S6_monoreg_trainonly_dltab_3stat",
        "models": list(MODEL_PARAMS),
        "seeds": seeds,
        "model_params": MODEL_PARAMS,
        "results": results,
        "i5_best_refs": I5_BEST,
        "i5_baseline_refs": I5_BASELINE,
        "elapsed_s": round(time_mod.time() - t_total, 1),
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs/summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "logs/run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log("\n=== SUMMARY ===")
    for m, r in results.items():
        log(f"  {m:<10} I5_baseline={I5_BASELINE[m]:.6f}  I5_best={I5_BEST[m]:.6f}  "
            f"MonoReg-trainonly={r['mean']:.6f}±{r['std']:.6f}")
    log(f"Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
