#!/usr/bin/env python3
"""I27_S4: Supervised delta loss lambda sweep and Huber beta sensitivity.

Two analyses are intentionally separated:

1. lambda_delta fine sweep:
   - beta fixed to 1.0 (PyTorch SmoothL1 default)
   - existing I27_S2 lambda points are loaded as references
   - new lambda points are trained here

2. Huber beta sensitivity:
   - lambda fixed to each model's I27_S2 best
       FeatLSTM: lambda_delta=0.25
       FeatGRU : lambda_delta=0.5
   - beta=1.0 reference is loaded from I27_S2
   - new beta points are trained here

No lambda x beta grid is run.

Output: experiments/executions/class_I/I27/S4/{timestamp}_delta_lambda_beta_sensitivity/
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

I27_S2_PREDICTIONS = (
    ROOT / "experiments/executions/class_I/I27/S2/"
    "2026-07-10_133940_progression_loss_3arms/metrics/predictions.csv"
)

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

REFERENCE_LAMBDAS = [0.05, 0.1, 0.25, 0.5]
NEW_LAMBDAS = [0.15, 0.2, 0.3, 0.4, 0.6, 0.75, 1.0]
BEST_LAMBDA = {"FeatLSTM": 0.25, "FeatGRU": 0.5}
NEW_BETAS = [0.1, 0.25, 0.5, 2.0, 4.0]


def fmt_num(x: float) -> str:
    return f"{x:g}"


def lambda_arm(lambda_delta: float) -> str:
    return f"lambda_{fmt_num(lambda_delta)}_beta_1"


def beta_arm(beta: float) -> str:
    return f"bestlambda_beta_{fmt_num(beta)}"


def label_references(models: list[str], seeds: list[int]) -> pd.DataFrame:
    src = pd.read_csv(I27_S2_PREDICTIONS)
    frames = []
    for model in models:
        mse = src[(src["model"] == f"{model}::mse_only") & src["seed"].isin(seeds)].copy()
        mse["model"] = f"{model}::mse_only_ref"
        frames.append(mse)

        for lam in REFERENCE_LAMBDAS:
            arm = f"delta_{fmt_num(lam)}"
            sub = src[(src["model"] == f"{model}::{arm}") & src["seed"].isin(seeds)].copy()
            sub["model"] = f"{model}::{lambda_arm(lam)}"
            frames.append(sub)

        best = BEST_LAMBDA[model]
        best_sub = src[(src["model"] == f"{model}::delta_{fmt_num(best)}") & src["seed"].isin(seeds)].copy()
        best_sub["model"] = f"{model}::{beta_arm(1.0)}"
        frames.append(best_sub)
    return pd.concat(frames, ignore_index=True)


def mse_on_mask(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((pred[mask] - target[mask]) ** 2).mean()


def delta_huber_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    losses = []
    for b in range(pred.shape[0]):
        valid_idx = torch.nonzero(mask[b], as_tuple=False).flatten()
        if valid_idx.numel() < 2:
            continue
        p = pred[b, valid_idx]
        y = target[b, valid_idx]
        losses.append(nn.functional.smooth_l1_loss(p[1:] - p[:-1], y[1:] - y[:-1], beta=float(beta)))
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


def fit_predict_delta_loss(
    train_cases: dict,
    test_case: dict,
    model_name: str,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    lambda_delta: float,
    beta: float,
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
        loss = mse_on_mask(pred, y, mask) + float(lambda_delta) * delta_huber_loss(pred, y, mask, beta)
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


def run_arm(
    all_cases: dict,
    device: torch.device,
    seeds: list[int],
    epochs: int,
    models: list[str],
    arm_name: str,
    lambda_by_model: dict[str, float],
    beta: float,
    log,
) -> tuple[list[dict], dict[str, dict]]:
    pred_rows: list[dict] = []
    results: dict[str, dict] = {}
    for model_name in models:
        p = MODEL_PARAMS[model_name]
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
                    pred = fit_predict_delta_loss(
                        train,
                        all_cases[tc],
                        model_name,
                        sigma,
                        device,
                        seed,
                        lambda_delta=lambda_by_model[model_name],
                        beta=beta,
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
            log(f"  {model_name:<10} {arm_name:<22} seed={seed} RMSE={seed_rmse:.6f}")
        key = f"{model_name}::{arm_name}"
        results[key] = {
            "mean": float(np.mean(seed_rmses)),
            "std": float(np.std(seed_rmses)),
            "seed_rmses": seed_rmses,
        }
        log(
            f"  -> {model_name:<10} {arm_name:<22} "
            f"RMSE={results[key]['mean']:.6f}±{results[key]['std']:.6f} "
            f"[{time_mod.time() - t0:.0f}s]"
        )
    return pred_rows, results


def split_model_arm(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    parts = out["model"].str.split("::", n=1, expand=True)
    out.insert(0, "base_model", parts[0])
    out.insert(1, "arm", parts[1])
    return out.drop(columns=["model"])


def summarize_lambda(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = metrics[metrics["arm"].str.startswith("lambda_") | (metrics["arm"] == "mse_only_ref")].copy()
    rows["lambda_delta"] = np.nan
    rows["beta"] = np.nan
    for idx, arm in rows["arm"].items():
        if arm.startswith("lambda_"):
            rows.at[idx, "lambda_delta"] = float(arm.split("_")[1])
            rows.at[idx, "beta"] = 1.0
    out = []
    for _, g in rows.groupby("base_model", sort=False):
        g = g.copy()
        mse = float(g.loc[g["arm"] == "mse_only_ref", "rmse_mean"].iloc[0])
        g["delta_vs_mse"] = g["rmse_mean"] - mse
        out.append(g)
    return pd.concat(out, ignore_index=True).sort_values(["base_model", "lambda_delta"], na_position="first")


def summarize_beta(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = metrics[metrics["arm"].str.startswith("bestlambda_beta_") | (metrics["arm"] == "mse_only_ref")].copy()
    rows["lambda_delta"] = np.nan
    rows["beta"] = np.nan
    for idx, row in rows.iterrows():
        if row["arm"].startswith("bestlambda_beta_"):
            rows.at[idx, "lambda_delta"] = BEST_LAMBDA[row["base_model"]]
            rows.at[idx, "beta"] = float(row["arm"].removeprefix("bestlambda_beta_"))
    out = []
    for _, g in rows.groupby("base_model", sort=False):
        g = g.copy()
        mse = float(g.loc[g["arm"] == "mse_only_ref", "rmse_mean"].iloc[0])
        beta1 = float(g.loc[g["arm"] == "bestlambda_beta_1", "rmse_mean"].iloc[0])
        g["delta_vs_mse"] = g["rmse_mean"] - mse
        g["delta_vs_beta1"] = g["rmse_mean"] - beta1
        out.append(g)
    return pd.concat(out, ignore_index=True).sort_values(["base_model", "beta"], na_position="first")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", nargs="+", choices=list(MODEL_PARAMS), default=list(MODEL_PARAMS))
    ap.add_argument("--lambda-values", nargs="+", type=float, default=NEW_LAMBDAS)
    ap.add_argument("--beta-values", nargs="+", type=float, default=NEW_BETAS)
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS
    lambda_values = [float(x) for x in args.lambda_values]
    beta_values = [float(x) for x in args.beta_values]
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I27/S4" / f"{ts}_delta_lambda_beta_sensitivity{suffix}"
    for sub in ("metrics", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I27_S4: Delta loss lambda sweep + Huber beta sensitivity ===")
    log(f"models={args.models} seeds={seeds} epochs={epochs}")
    log(f"lambda sweep new values={lambda_values} with beta=1.0")
    log(f"beta sensitivity values={beta_values} with best lambda={BEST_LAMBDA}")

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

    log("\n=== Lambda sweep (beta fixed to 1.0) ===")
    for lam in lambda_values:
        arm = lambda_arm(lam)
        rows, res = run_arm(
            all_cases,
            device,
            seeds,
            epochs,
            args.models,
            arm,
            {m: lam for m in args.models},
            beta=1.0,
            log=log,
        )
        pred_rows.extend(rows)
        results.update(res)

    log("\n=== Huber beta sensitivity (lambda fixed to model best) ===")
    for beta in beta_values:
        arm = beta_arm(beta)
        rows, res = run_arm(
            all_cases,
            device,
            seeds,
            epochs,
            args.models,
            arm,
            {m: BEST_LAMBDA[m] for m in args.models},
            beta=beta,
            log=log,
        )
        pred_rows.extend(rows)
        results.update(res)

    pred_df = pd.concat([label_references(args.models, seeds), pd.DataFrame(pred_rows)], ignore_index=True)
    pred_df.to_csv(out_dir / "metrics" / "predictions.csv", index=False)
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    metric_split = split_model_arm(metrics)
    lambda_summary = summarize_lambda(metric_split)
    beta_summary = summarize_beta(metric_split)
    lambda_summary.to_csv(out_dir / "metrics" / "lambda_sweep_summary.csv", index=False)
    beta_summary.to_csv(out_dir / "metrics" / "beta_sensitivity_summary.csv", index=False)

    log("\n=== Lambda sweep summary ===")
    for model in args.models:
        sm = lambda_summary[lambda_summary["base_model"] == model]
        best = sm[sm["arm"] != "mse_only_ref"].sort_values("rmse_mean").iloc[0]
        log(f"  {model:<10} best_lambda={best['lambda_delta']:.3g} RMSE={best['rmse_mean']:.6f}±{best['rmse_std']:.6f}")

    log("\n=== Beta sensitivity summary ===")
    for model in args.models:
        sm = beta_summary[beta_summary["base_model"] == model]
        best = sm[sm["arm"] != "mse_only_ref"].sort_values("rmse_mean").iloc[0]
        log(f"  {model:<10} best_beta={best['beta']:.3g} lambda={best['lambda_delta']:.3g} RMSE={best['rmse_mean']:.6f}±{best['rmse_std']:.6f}")

    summary = {
        "experiment": "I27_S4_delta_lambda_beta_sensitivity",
        "models": args.models,
        "seeds": seeds,
        "epochs": epochs,
        "lambda_sweep_new_values": lambda_values,
        "lambda_sweep_reference_values": REFERENCE_LAMBDAS,
        "beta_sensitivity_values": beta_values,
        "beta_sensitivity_reference": 1.0,
        "best_lambda_fixed_for_beta": {m: BEST_LAMBDA[m] for m in args.models},
        "source_reference_predictions": str(I27_S2_PREDICTIONS),
        "model_params": {m: MODEL_PARAMS[m] for m in args.models},
        "results": results,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
