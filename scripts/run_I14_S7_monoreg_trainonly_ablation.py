#!/usr/bin/env python3
"""I14_S7: MonoReg train-only ablation study.

Full train-only MonoReg (I14_S5) = MSE + train-case MonoReg with
margin=0.05, run-distance pair weights, and DWA loss weights. This ablation keeps the
same 3-stat+C7R8 data pipeline, I8 HPO-best architectures, noise_alpha, seeds, and
epochs, then changes only one MonoReg design choice at a time.

Reference arms are loaded rather than re-run:
  - mse_only: I8_S5, exact HPO/noise/3-stat/C7R8 plain MSE control
  - full_trainonly: I14_S5, exact full train-only MonoReg

New arms trained here:
  - no_margin: margin=0, distance pair weight, DWA
  - uniform_pair_weight: margin=0.05, uniform pair weight, DWA
  - fixed_equal_loss: margin=0.05, distance pair weight, fixed 1:1 loss weights

Output: experiments/executions/class_I/I14/S7/{timestamp}_monoreg_trainonly_ablation/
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
from _artifacts import collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions  # noqa: E402
from _i8_hpo_runner import DeltaMetaRNNParam, FeatTCNParam, _pad_seq_batch  # noqa: E402
from _i14_monoreg_runner import DWA_TAU, MONO_MARGIN, MONO_TAU_D, dwa_weights  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
GRAD_CLIP = 1.0

MSE_REF_PREDICTIONS = (
    ROOT / "experiments/executions/class_I/I8/S5/"
    "2026-07-08_195459_best_confirm_3stat/metrics/predictions.csv"
)
FULL_REF_PREDICTIONS = (
    ROOT / "experiments/executions/class_I/I14/S5/"
    "2026-07-08_190315_monoreg_trainonly_3models_3stat/metrics/predictions.csv"
)

MODEL_PARAMS = {
    "FeatLSTM": dict(
        kind="rnn",
        hidden_size=64,
        num_layers=4,
        dropout=0.19817977374853749,
        head_hidden=128,
        lr=0.003310704753633179,
        weight_decay=0.0005849744274292497,
        noise_alpha=0.2,
    ),
    "FeatGRU": dict(
        kind="rnn",
        hidden_size=128,
        num_layers=2,
        dropout=0.10250332782519057,
        head_hidden=32,
        lr=0.0010802651928861684,
        weight_decay=1.584086778692536e-05,
        noise_alpha=0.25,
    ),
    "FeatTCN": dict(
        kind="tcn",
        n_layers=5,
        channels=32,
        kernel_size=7,
        dropout=0.07249571668026032,
        lr=0.0009913742383539253,
        weight_decay=6.335982905058639e-05,
        noise_alpha=0.2,
    ),
}

ABLATION_ARMS = {
    "no_margin": {
        "margin": 0.0,
        "pair_weight": "distance",
        "loss_weight": "dwa",
        "description": "margin=0, distance pair weight, DWA",
    },
    "uniform_pair_weight": {
        "margin": MONO_MARGIN,
        "pair_weight": "uniform",
        "loss_weight": "dwa",
        "description": "margin=0.05, uniform pair weight, DWA",
    },
    "fixed_equal_loss": {
        "margin": MONO_MARGIN,
        "pair_weight": "distance",
        "loss_weight": "fixed_equal",
        "description": "margin=0.05, distance pair weight, fixed 1:1 loss weights",
    },
}


def _label_reference_predictions(path: Path, arm: str, models: list[str], seeds: list[int]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["model"].isin(models) & df["seed"].isin(seeds)].copy()
    df["model"] = df["model"].map(lambda m: f"{m}::{arm}")
    return df


def mono_loss_variant(
    pred: torch.Tensor,
    margin: float,
    tau_d: float,
    device: torch.device,
    pair_weight: str,
) -> torch.Tensor:
    n = pred.shape[0]
    if n < 2:
        return torch.zeros((), device=device)
    idx_i, idx_j = torch.triu_indices(n, n, offset=1, device=device)
    yi, yj = pred[idx_i], pred[idx_j]
    raw = torch.clamp(-(yj - yi) + margin, min=0.0)
    if pair_weight == "uniform":
        w = torch.ones_like(raw)
    elif pair_weight == "distance":
        d = (idx_j - idx_i).float()
        w = 1.0 - torch.exp(-d / tau_d)
    else:
        raise ValueError(f"Unknown pair_weight={pair_weight!r}")
    return (w * raw).sum() / w.sum().clamp_min(1e-8)


def mono_loss_train_cases_variant(
    pred_src: torch.Tensor,
    lengths: torch.Tensor,
    margin: float,
    tau_d: float,
    device: torch.device,
    pair_weight: str,
) -> torch.Tensor:
    losses = []
    for b in range(pred_src.shape[0]):
        length = int(lengths[b])
        if length >= 2:
            losses.append(mono_loss_variant(pred_src[b, :length], margin, tau_d, device, pair_weight))
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def combine_losses(
    mse: torch.Tensor,
    mono: torch.Tensor,
    hist_mse: list[float],
    hist_mono: list[float],
    epoch: int,
    loss_weight: str,
) -> torch.Tensor:
    hist_mse.append(float(mse.detach().cpu()))
    hist_mono.append(float(mono.detach().cpu()))
    if loss_weight == "dwa":
        lam_mse, lam_mono = dwa_weights(hist_mse, hist_mono, epoch, tau=DWA_TAU)
    elif loss_weight == "fixed_equal":
        lam_mse, lam_mono = 1.0, 1.0
    else:
        raise ValueError(f"Unknown loss_weight={loss_weight!r}")
    return lam_mse * mse + lam_mono * mono


def combine_losses_alpha(
    mse: torch.Tensor,
    mono: torch.Tensor,
    hist_mse: list[float],
    hist_mono: list[float],
    epoch: int,
    loss_weight: str,
    mono_alpha: float | None = None,
) -> torch.Tensor:
    hist_mse.append(float(mse.detach().cpu()))
    hist_mono.append(float(mono.detach().cpu()))
    if loss_weight == "dwa":
        lam_mse, lam_mono = dwa_weights(hist_mse, hist_mono, epoch, tau=DWA_TAU)
    elif loss_weight == "fixed_equal":
        lam_mse, lam_mono = 1.0, 1.0
    elif loss_weight == "fixed_alpha":
        if mono_alpha is None:
            raise ValueError("mono_alpha is required when loss_weight='fixed_alpha'")
        lam_mse, lam_mono = 1.0, float(mono_alpha)
    else:
        raise ValueError(f"Unknown loss_weight={loss_weight!r}")
    return lam_mse * mse + lam_mono * mono


def fit_predict_rnn_ablation(
    train_cases: dict,
    test_case: dict,
    cell_type: str,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    arm_cfg: dict,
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

    model = DeltaMetaRNNParam(INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist_mse: list[float] = []
    hist_mono: list[float] = []

    model.train()
    for epoch in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x, lengths)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()
        mono = mono_loss_train_cases_variant(
            pred_src,
            lengths,
            float(arm_cfg["margin"]),
            MONO_TAU_D,
            device,
            str(arm_cfg["pair_weight"]),
        )
        loss = combine_losses_alpha(
            mse,
            mono,
            hist_mse,
            hist_mono,
            epoch,
            str(arm_cfg["loss_weight"]),
            arm_cfg.get("mono_alpha"),
        )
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


def fit_predict_tcn_ablation(
    train_cases: dict,
    test_case: dict,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    arm_cfg: dict,
    n_layers: int,
    channels: int,
    kernel_size: int,
    dropout: float,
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

    model = FeatTCNParam(INPUT_DIM, n_layers, channels, kernel_size, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist_mse: list[float] = []
    hist_mono: list[float] = []

    model.train()
    for epoch in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        lengths = torch.tensor([len(s) for s in seqs])
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()
        mono = mono_loss_train_cases_variant(
            pred_src,
            lengths,
            float(arm_cfg["margin"]),
            MONO_TAU_D,
            device,
            str(arm_cfg["pair_weight"]),
        )
        loss = combine_losses_alpha(
            mse,
            mono,
            hist_mse,
            hist_mono,
            epoch,
            str(arm_cfg["loss_weight"]),
            arm_cfg.get("mono_alpha"),
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def split_model_arm(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    parts = out["model"].str.split("::", n=1, expand=True)
    out.insert(0, "base_model", parts[0])
    out.insert(1, "arm", parts[1])
    out = out.drop(columns=["model"])
    return out


def add_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in metrics.groupby("base_model", sort=False):
        g = g.copy()
        mse = float(g.loc[g["arm"] == "mse_only", "rmse_mean"].iloc[0])
        full = float(g.loc[g["arm"] == "full_trainonly", "rmse_mean"].iloc[0])
        g["delta_vs_mse"] = g["rmse_mean"] - mse
        g["delta_vs_full_trainonly"] = g["rmse_mean"] - full
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    order = {
        "mse_only": 0,
        "no_margin": 1,
        "uniform_pair_weight": 2,
        "fixed_equal_loss": 3,
        "full_trainonly": 4,
    }
    out["_ord"] = out["arm"].map(order).fillna(99)
    return out.sort_values(["base_model", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", nargs="+", choices=list(MODEL_PARAMS), default=list(MODEL_PARAMS))
    ap.add_argument("--arms", nargs="+", choices=list(ABLATION_ARMS), default=list(ABLATION_ARMS))
    ap.add_argument("--skip-plot", action="store_true")
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I14/S7" / f"{ts}_monoreg_trainonly_ablation{suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I14_S7: MonoReg train-only ablation ===")
    log(f"models={args.models} arms={args.arms} seeds={seeds} epochs={epochs}")
    log(f"reference mse_only={MSE_REF_PREDICTIONS}")
    log(f"reference full_trainonly={FULL_REF_PREDICTIONS}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    all_cases = build_raw_cases(signal_df, preprocess(process_df))
    log(f"Clean cases: {len(all_cases)} (C7R8 included)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    ref_frames = [
        _label_reference_predictions(MSE_REF_PREDICTIONS, "mse_only", args.models, seeds),
        _label_reference_predictions(FULL_REF_PREDICTIONS, "full_trainonly", args.models, seeds),
    ]
    pred_rows: list[dict] = []
    results: dict[str, dict] = {}
    t_total = time_mod.time()

    for arm_name in args.arms:
        arm_cfg = ABLATION_ARMS[arm_name]
        log(f"\n[{arm_name}] {arm_cfg['description']}")
        for model_name in args.models:
            p = MODEL_PARAMS[model_name]
            t0 = time_mod.time()
            seed_rmses = []
            for seed in seeds:
                fold_rmses = []
                for tc in CASE_SCOPE:
                    if tc not in all_cases:
                        continue
                    train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                    sigma = compute_sigma(train, float(p["noise_alpha"])) if float(p["noise_alpha"]) > 0 else None
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if p["kind"] == "rnn":
                            pred = fit_predict_rnn_ablation(
                                train,
                                all_cases[tc],
                                model_name,
                                sigma,
                                device,
                                seed,
                                arm_cfg,
                                hidden_size=int(p["hidden_size"]),
                                num_layers=int(p["num_layers"]),
                                dropout=float(p["dropout"]),
                                head_hidden=int(p["head_hidden"]),
                                lr=float(p["lr"]),
                                weight_decay=float(p["weight_decay"]),
                                epochs=epochs,
                            )
                        else:
                            pred = fit_predict_tcn_ablation(
                                train,
                                all_cases[tc],
                                sigma,
                                device,
                                seed,
                                arm_cfg,
                                n_layers=int(p["n_layers"]),
                                channels=int(p["channels"]),
                                kernel_size=int(p["kernel_size"]),
                                dropout=float(p["dropout"]),
                                lr=float(p["lr"]),
                                weight_decay=float(p["weight_decay"]),
                                epochs=epochs,
                            )
                    runs = all_cases[tc]["runs"]
                    collect(
                        pred_rows,
                        f"{model_name}::{arm_name}",
                        seed,
                        tc,
                        runs,
                        all_cases[tc]["vb"],
                        pred,
                        NON_OBSERVED_RUNS,
                    )
                    omask = obs_mask(tc, runs)
                    if omask.sum():
                        fold_rmses.append(
                            float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask])))
                        )
                seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
                seed_rmses.append(seed_rmse)
                log(f"  {model_name:<10} seed={seed} RMSE={seed_rmse:.6f}")
            key = f"{model_name}::{arm_name}"
            results[key] = {
                "mean": float(np.mean(seed_rmses)),
                "std": float(np.std(seed_rmses)),
                "seed_rmses": seed_rmses,
            }
            log(
                f"  -> {model_name:<10} {arm_name:<19} "
                f"RMSE={results[key]['mean']:.6f}±{results[key]['std']:.6f} "
                f"[{time_mod.time() - t0:.0f}s]"
            )

    new_pred_df = pd.DataFrame(pred_rows)
    pred_df = pd.concat(ref_frames + [new_pred_df], ignore_index=True)
    pred_df.to_csv(out_dir / "metrics" / "predictions.csv", index=False)

    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    metric_split = split_model_arm(metrics)
    summary_df = add_deltas(metric_split)
    summary_df.to_csv(out_dir / "metrics" / "ablation_summary.csv", index=False)

    if not args.skip_plot:
        # Plotting every model-arm makes the legend large, so keep it as an optional artifact.
        plot_case_trajectories(
            pred_df,
            out_dir / "figures",
            title="I14_S7: MonoReg train-only ablation",
            filename="vb_trajectories_all_arms",
        )

    log("\n=== SUMMARY (RMSE mean±std, lower is better) ===")
    for model_name in args.models:
        sm = summary_df[summary_df["base_model"] == model_name]
        for _, row in sm.iterrows():
            log(
                f"  {model_name:<10} {row['arm']:<19} "
                f"{row['rmse_mean']:.6f}±{row['rmse_std']:.6f} "
                f"ΔMSE={row['delta_vs_mse']:+.6f} "
                f"ΔFull={row['delta_vs_full_trainonly']:+.6f}"
            )

    summary = {
        "experiment": "I14_S7_monoreg_trainonly_ablation",
        "models": args.models,
        "seeds": seeds,
        "epochs": epochs,
        "model_params": {m: MODEL_PARAMS[m] for m in args.models},
        "ablation_arms": {a: ABLATION_ARMS[a] for a in args.arms},
        "reference_predictions": {
            "mse_only": str(MSE_REF_PREDICTIONS),
            "full_trainonly": str(FULL_REF_PREDICTIONS),
        },
        "new_arm_results": results,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
