#!/usr/bin/env python3
"""I27_S1: Delta + cumulative descriptor input for FeatLSTM/FeatGRU.

This tests whether explicitly giving the run-sequence models a cumulative wear-progress
descriptor helps.  The baseline to compare against is I14_S5:
    Delta + Meta, HPO-best noise augmentation, train-only MonoReg.

This script keeps the same model hyperparameters, noise alpha, seeds, LOCV protocol,
and train-only MonoReg loop, changing only the sequence representation to:
    [delta_features, cumulative_descriptor(delta_features), meta]  (cum-source=delta)
or:
    [delta_features, cumulative_descriptor(raw_features), meta]    (cum-source=raw)

The cumulative descriptor is computed inside each case along the run axis, using only
current and past runs in that case:
    c_t = cumsum(delta_1..delta_t) / sqrt(abs(cumsum(delta_1..delta_t)) + eps)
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
from _i8_hpo_runner import DeltaMetaRNNParam, _pad_seq_batch  # noqa: E402
from milling_experiment_framework.models.dl.cumulative_descriptor import CumulativeDescriptor  # noqa: E402
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE,
    INPUT_DIM,
    META_FEATURES,
    NON_OBSERVED_RUNS,
    SEEDS,
    SENSORS,
    add_noise,
    build_raw_cases,
    compute_sigma,
    obs_mask,
    preprocess,
)

F_RAW = INPUT_DIM - len(META_FEATURES)
CUM_INPUT_DIM = F_RAW * 2 + len(META_FEATURES)
DESCRIPTOR = CumulativeDescriptor(input_representation="cumulative")
GRAD_CLIP = 1.0

MODEL_PARAMS = {
    "FeatLSTM": dict(hidden_size=64, num_layers=4, dropout=0.19817977374853749,
                     head_hidden=128, lr=0.003310704753633179,
                     weight_decay=0.0005849744274292497, noise_alpha=0.2),
    "FeatGRU": dict(hidden_size=128, num_layers=2, dropout=0.10250332782519057,
                    head_hidden=32, lr=0.0010802651928861684,
                    weight_decay=1.584086778692536e-05, noise_alpha=0.25),
}

I14_S5_BASELINE = {
    "FeatLSTM": {"rmse_mean": 0.08671766235289353, "rmse_std": 0.0020765542618495377},
    "FeatGRU": {"rmse_mean": 0.08886307589818972, "rmse_std": 0.0018443212908206951},
}


def raw_to_delta_cum_meta(raw_mat: np.ndarray, meta: np.ndarray, cum_source: str) -> np.ndarray:
    delta = raw_mat - raw_mat[0]
    delta = np.where(np.isfinite(delta), delta, 0.0).astype(np.float32)
    if cum_source == "delta":
        cum_input = delta
    elif cum_source == "raw":
        cum_input = raw_mat.astype(np.float32)
    else:
        raise ValueError(f"Unsupported cum_source: {cum_source}")
    cum = DESCRIPTOR.transform_sequence(cum_input)
    return np.concatenate([delta, cum, meta.astype(np.float32)], axis=1).astype(np.float32)


def mono_loss_train_cases(
    pred_src: torch.Tensor,
    lengths: torch.Tensor,
    margin: float,
    tau_d: float,
    device: torch.device,
) -> torch.Tensor:
    losses = []
    for batch_idx in range(pred_src.shape[0]):
        length = int(lengths[batch_idx])
        if length >= 2:
            losses.append(mono_loss(pred_src[batch_idx, :length], margin, tau_d, device))
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def fit_predict_rnn_cumdelta_monoreg(
    train_cases: dict[int, dict],
    test_case: dict,
    cell_type: str,
    sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    head_hidden: int,
    lr: float,
    weight_decay: float,
    epochs: int,
    cum_source: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(
        CUM_INPUT_DIM,
        cell_type,
        hidden_size,
        num_layers,
        dropout,
        head_hidden,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    hist_source: list[float] = []
    hist_mono: list[float] = []

    model.train()
    for epoch in range(epochs):
        seqs = []
        for case_id in train_ids:
            info = train_cases[case_id]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_cum_meta(raw, info["meta"], cum_source))

        x, lengths = _pad_seq_batch(seqs, device)
        targets = [
            torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
            for c in train_ids
        ]
        y = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x, lengths)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()
        l_mono = mono_loss_train_cases(pred_src, lengths, MONO_MARGIN, MONO_TAU_D, device)
        hist_source.append(float(mse.detach().cpu()))
        hist_mono.append(float(l_mono.detach().cpu()))
        lam_s, lam_m = dwa_weights(hist_source, hist_mono, epoch, tau=DWA_TAU)
        loss = lam_s * mse + lam_m * l_mono
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_cum_meta(test_case["raw"], test_case["meta"], cum_source)
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def run_model_seed(
    all_cases: dict[int, dict],
    model_name: str,
    seed: int,
    device: torch.device,
    epochs: int,
    cum_source: str,
    pred_rows: list[dict],
) -> float:
    params = MODEL_PARAMS[model_name]
    fold_rmses = []
    for test_case_id in CASE_SCOPE:
        if test_case_id not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != test_case_id and c in all_cases}
        sigma = compute_sigma(train, float(params["noise_alpha"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = fit_predict_rnn_cumdelta_monoreg(
                train,
                all_cases[test_case_id],
                model_name,
                sigma,
                device,
                seed,
                hidden_size=int(params["hidden_size"]),
                num_layers=int(params["num_layers"]),
                dropout=float(params["dropout"]),
                head_hidden=int(params["head_hidden"]),
                lr=float(params["lr"]),
                weight_decay=float(params["weight_decay"]),
                epochs=epochs,
                cum_source=cum_source,
            )
        runs = all_cases[test_case_id]["runs"]
        collect(
            pred_rows,
            f"{model_name}::DeltaCum{cum_source.capitalize()}Meta_MonoRegTrainOnly",
            seed,
            test_case_id,
            runs,
            all_cases[test_case_id]["vb"],
            pred,
            NON_OBSERVED_RUNS,
        )
        obs = obs_mask(test_case_id, runs)
        if obs.sum():
            fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[test_case_id]["vb"][obs], pred[obs]))))
    return float(np.mean(fold_rmses)) if fold_rmses else float("nan")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cum-source", choices=["delta", "raw"], default="delta")
    args = ap.parse_args()

    seeds = [0] if args.smoke else list(SEEDS)
    epochs = 3 if args.smoke else 200

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = "_smoke" if args.smoke else ""
    tag = f"cum{args.cum_source}_featlstm_featgru"
    out_dir = ROOT / "experiments" / "executions" / "class_I" / "I27" / "S1" / f"{ts}_{tag}{suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I27_S1: Delta + cumulative descriptor for FeatLSTM/FeatGRU ===")
    log(f"Representation: Delta({F_RAW}) + Cum{args.cum_source.capitalize()}({F_RAW}) + Meta({len(META_FEATURES)}) = {CUM_INPUT_DIM}")
    log(f"Seeds={seeds}, epochs={epochs}, baseline=I14_S5 Delta+Meta+NoiseAug+MonoRegTrainOnly")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)
    log(f"Clean cases built: {len(all_cases)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows: list[dict] = []
    results: dict[str, dict] = {}
    t_total = time_mod.time()
    for model_name in ["FeatLSTM", "FeatGRU"]:
        t0 = time_mod.time()
        seed_rmses = []
        for seed in seeds:
            rmse = run_model_seed(all_cases, model_name, seed, device, epochs, args.cum_source, pred_rows)
            seed_rmses.append(rmse)
            log(f"  {model_name:<8} seed={seed}  RMSE={rmse:.6f}")
            save_predictions(pred_rows, out_dir / "metrics")
        mean = float(np.mean(seed_rmses))
        std = float(np.std(seed_rmses))
        base = I14_S5_BASELINE[model_name]["rmse_mean"]
        results[model_name] = {
            "rmse_mean": mean,
            "rmse_std": std,
            "seed_rmses": seed_rmses,
            "baseline_i14_s5_rmse_mean": base,
            "baseline_i14_s5_rmse_std": I14_S5_BASELINE[model_name]["rmse_std"],
            "delta_vs_i14_s5": mean - base,
            "delta_pct_vs_i14_s5": (mean - base) / base * 100.0,
        }
        log(
            f"  -> {model_name:<8} Cum{args.cum_source.capitalize()} RMSE={mean:.6f}±{std:.6f}  "
            f"vs I14_S5={base:.6f}  Δ={mean - base:+.6f}  [{time_mod.time() - t0:.0f}s]"
        )

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    plot_case_trajectories(
        pred_df,
        out_dir / "figures",
        title=f"I27_S1: Delta+Cum{args.cum_source.capitalize()}+Meta, MonoReg Train-only",
    )

    summary_rows = []
    for model_name, result in results.items():
        summary_rows.append({"model": model_name, **result})
    pd.DataFrame(summary_rows).to_csv(out_dir / "metrics" / "summary_table.csv", index=False)

    summary = {
        "experiment": "I27_S1_cumdelta_featlstm_featgru",
        "representation": f"Delta + cumulative_descriptor({args.cum_source}) + Meta",
        "cum_source": args.cum_source,
        "input_dim": CUM_INPUT_DIM,
        "f_raw": F_RAW,
        "meta_features": META_FEATURES,
        "models": list(results),
        "seeds": seeds,
        "epochs": epochs,
        "model_params": MODEL_PARAMS,
        "baseline_i14_s5": I14_S5_BASELINE,
        "results": results,
        "elapsed_s": round(time_mod.time() - t_total, 1),
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log("\n=== SUMMARY ===")
    for model_name, result in results.items():
        log(
            f"  {model_name:<8} I14_S5={result['baseline_i14_s5_rmse_mean']:.6f}  "
            f"Cum{args.cum_source.capitalize()}={result['rmse_mean']:.6f}±{result['rmse_std']:.6f}  "
            f"Δ={result['delta_vs_i14_s5']:+.6f} ({result['delta_pct_vs_i14_s5']:+.2f}%)"
        )
    log(f"\nDone in {summary['elapsed_s']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
