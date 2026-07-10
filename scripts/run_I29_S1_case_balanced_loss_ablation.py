#!/usr/bin/env python3
"""I29_S1: Case-balanced loss ablation for run-sequence length imbalance.

The current RNN training loss averages MSE over all valid runs in the batch, so long
cases contribute more to the gradient than short cases. This experiment changes the
MSE normalization only:

    run-balanced MSE:  mean over all valid run points
    case-balanced MSE: mean_case(mean_valid_runs_in_case squared error)

Targets:
  - FeatLSTM / FeatGRU
  - case-balanced MSE-only
  - case-balanced best delta loss

References are loaded rather than re-run:
  - MSE-only from I8_S5
  - fixed best delta from I28_S1

Output: experiments/executions/class_I/I29/S1/{timestamp}_case_balanced_loss_ablation/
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE,
    INPUT_DIM,
    NON_OBSERVED_RUNS,
    SENSORS,
    add_noise,
    build_raw_cases,
    compute_sigma,
    obs_mask,
    preprocess,
    raw_to_delta_meta,
)
from _artifacts import collect, locv_metrics_from_predictions  # noqa: E402
from _i8_hpo_runner import DeltaMetaRNNParam, _pad_seq_batch  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
GRAD_CLIP = 1.0

MSE_REF_PREDICTIONS = (
    ROOT / "experiments/executions/class_I/I8/S5/"
    "2026-07-08_195459_best_confirm_3stat/metrics/predictions.csv"
)
I28_S1_PREDICTIONS = (
    ROOT / "experiments/executions/class_I/I28/S1/"
    "2026-07-10_133940_progression_loss_3arms/metrics/predictions.csv"
)
BEST_DELTA_ALPHA = {"FeatLSTM": 0.25, "FeatGRU": 0.5}

MODEL_PARAMS = {
    "FeatLSTM": dict(
        hidden_size=64,
        num_layers=4,
        dropout=0.19817977374853749,
        head_hidden=128,
        lr=0.003310704753633179,
        weight_decay=0.0005849744274292497,
        noise_alpha=0.2,
    ),
    "FeatGRU": dict(
        hidden_size=128,
        num_layers=2,
        dropout=0.10250332782519057,
        head_hidden=32,
        lr=0.0010802651928861684,
        weight_decay=1.584086778692536e-05,
        noise_alpha=0.25,
    ),
}


def label_mse_reference(models: list[str], seeds: list[int]) -> pd.DataFrame:
    df = pd.read_csv(MSE_REF_PREDICTIONS)
    df = df[df["model"].isin(models) & df["seed"].isin(seeds)].copy()
    df["model"] = df["model"].map(lambda m: f"{m}::run_balanced_mse_ref")
    return df


def label_best_delta_reference(models: list[str], seeds: list[int]) -> pd.DataFrame:
    df = pd.read_csv(I28_S1_PREDICTIONS)
    frames = []
    for model in models:
        alpha = BEST_DELTA_ALPHA[model]
        src = f"{model}::delta_{alpha:g}"
        sub = df[(df["model"] == src) & df["seed"].isin(seeds)].copy()
        sub["model"] = f"{model}::run_balanced_best_delta_ref"
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def case_balanced_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    losses = []
    for b in range(pred.shape[0]):
        valid = mask[b]
        if bool(valid.any()):
            losses.append(((pred[b, valid] - target[b, valid]) ** 2).mean())
    if not losses:
        return torch.zeros((), device=pred.device)
    return torch.stack(losses).mean()


def delta_huber_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    losses = []
    for b in range(pred.shape[0]):
        valid_idx = torch.nonzero(mask[b], as_tuple=False).flatten()
        if valid_idx.numel() < 2:
            continue
        p = pred[b, valid_idx]
        y = target[b, valid_idx]
        losses.append(nn.functional.smooth_l1_loss(p[1:] - p[:-1], y[1:] - y[:-1]))
    if not losses:
        return torch.zeros((), device=pred.device)
    return torch.stack(losses).mean()


def make_batch(
    train_cases: dict,
    train_ids: list[int],
    sigma: np.ndarray | None,
    rng: np.random.Generator,
    ymu: float,
    ysd: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = []
    for c in train_ids:
        info = train_cases[c]
        raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
        seqs.append(raw_to_delta_meta(raw, info["meta"]))
    x, lengths = _pad_seq_batch(seqs, device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)
    return x, lengths, y, mask


def fit_predict_case_balanced(
    train_cases: dict,
    test_case: dict,
    model_name: str,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    use_delta: bool,
    delta_alpha: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    head_hidden: int,
    lr: float,
    weight_decay: float,
    epochs: int = EPOCHS,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(INPUT_DIM, model_name, hidden_size, num_layers, dropout, head_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        x, lengths, y, mask = make_batch(train_cases, train_ids, sigma, rng, ymu, ysd, device)
        opt.zero_grad()
        pred = model(x, lengths)
        loss = case_balanced_mse(pred, y, mask)
        if use_delta:
            loss = loss + float(delta_alpha) * delta_huber_loss(pred, y, mask)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def split_model_arm(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    parts = out["model"].str.split("::", n=1, expand=True)
    out.insert(0, "base_model", parts[0])
    out.insert(1, "arm", parts[1])
    return out.drop(columns=["model"])


def add_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, g in metrics.groupby("base_model", sort=False):
        g = g.copy()
        mse_ref = float(g.loc[g["arm"] == "run_balanced_mse_ref", "rmse_mean"].iloc[0])
        delta_ref = float(g.loc[g["arm"] == "run_balanced_best_delta_ref", "rmse_mean"].iloc[0])
        g["delta_vs_run_balanced_mse_ref"] = g["rmse_mean"] - mse_ref
        g["delta_vs_run_balanced_best_delta_ref"] = g["rmse_mean"] - delta_ref
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    order = {
        "run_balanced_mse_ref": 0,
        "case_balanced_mse": 1,
        "run_balanced_best_delta_ref": 2,
        "case_balanced_best_delta": 3,
    }
    out["_ord"] = out["arm"].map(order)
    return out.sort_values(["base_model", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", nargs="+", choices=list(MODEL_PARAMS), default=list(MODEL_PARAMS))
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I29/S1" / f"{ts}_case_balanced_loss_ablation{suffix}"
    for sub in ("metrics", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I29_S1: Case-balanced loss ablation ===")
    log(f"models={args.models} seeds={seeds} epochs={epochs}")
    log(f"best_delta_alpha={BEST_DELTA_ALPHA}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    all_cases = build_raw_cases(signal_df, preprocess(process_df))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Clean cases={len(all_cases)} device={device}")

    pred_rows: list[dict] = []
    results: dict[str, dict] = {}
    t_total = time_mod.time()

    arms = [
        ("case_balanced_mse", False),
        ("case_balanced_best_delta", True),
    ]
    for arm_name, use_delta in arms:
        log(f"\n[{arm_name}]")
        for model_name in args.models:
            p = MODEL_PARAMS[model_name]
            delta_alpha = BEST_DELTA_ALPHA[model_name]
            seed_rmses = []
            t0 = time_mod.time()
            for seed in seeds:
                fold_rmses = []
                for tc in CASE_SCOPE:
                    if tc not in all_cases:
                        continue
                    train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                    sigma = compute_sigma(train, float(p["noise_alpha"])) if float(p["noise_alpha"]) > 0 else None
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pred = fit_predict_case_balanced(
                            train,
                            all_cases[tc],
                            model_name,
                            sigma,
                            device,
                            seed,
                            use_delta=use_delta,
                            delta_alpha=delta_alpha,
                            hidden_size=int(p["hidden_size"]),
                            num_layers=int(p["num_layers"]),
                            dropout=float(p["dropout"]),
                            head_hidden=int(p["head_hidden"]),
                            lr=float(p["lr"]),
                            weight_decay=float(p["weight_decay"]),
                            epochs=epochs,
                        )
                    runs = all_cases[tc]["runs"]
                    collect(pred_rows, f"{model_name}::{arm_name}", seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                    omask = obs_mask(tc, runs)
                    if omask.sum():
                        fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
                seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
                seed_rmses.append(seed_rmse)
                log(f"  {model_name:<10} seed={seed} RMSE={seed_rmse:.6f}")
            key = f"{model_name}::{arm_name}"
            results[key] = {
                "mean": float(np.mean(seed_rmses)),
                "std": float(np.std(seed_rmses)),
                "seed_rmses": seed_rmses,
            }
            log(f"  -> {model_name:<10} {arm_name:<24} RMSE={results[key]['mean']:.6f}±{results[key]['std']:.6f} [{time_mod.time()-t0:.0f}s]")

    pred_df = pd.concat(
        [
            label_mse_reference(args.models, seeds),
            label_best_delta_reference(args.models, seeds),
            pd.DataFrame(pred_rows),
        ],
        ignore_index=True,
    )
    pred_df.to_csv(out_dir / "metrics" / "predictions.csv", index=False)
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    summary_df = add_deltas(split_model_arm(metrics))
    summary_df.to_csv(out_dir / "metrics" / "case_balanced_loss_summary.csv", index=False)

    log("\n=== SUMMARY (RMSE mean±std, lower is better) ===")
    for model_name in args.models:
        for _, row in summary_df[summary_df["base_model"] == model_name].iterrows():
            log(
                f"  {model_name:<10} {row['arm']:<28} "
                f"{row['rmse_mean']:.6f}±{row['rmse_std']:.6f} "
                f"ΔMSEref={row['delta_vs_run_balanced_mse_ref']:+.6f} "
                f"ΔDeltaref={row['delta_vs_run_balanced_best_delta_ref']:+.6f}"
            )

    summary = {
        "experiment": "I29_S1_case_balanced_loss_ablation",
        "models": args.models,
        "seeds": seeds,
        "epochs": epochs,
        "best_delta_alpha": {m: BEST_DELTA_ALPHA[m] for m in args.models},
        "model_params": {m: MODEL_PARAMS[m] for m in args.models},
        "reference_predictions": {
            "run_balanced_mse_ref": str(MSE_REF_PREDICTIONS),
            "run_balanced_best_delta_ref": str(I28_S1_PREDICTIONS),
        },
        "results": results,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
