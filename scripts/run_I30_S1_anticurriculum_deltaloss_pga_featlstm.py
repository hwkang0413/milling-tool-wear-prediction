#!/usr/bin/env python3
"""I30_S1: FeatLSTM with AntiCurriculum(noise) + Delta loss + PGA, all combined.

User request (2026-07-10): stack four techniques on FeatLSTM —
  1. NoiseAug        — feature-noise augmentation (baked into every arm below via the
                        AntiCurriculum schedule itself; alpha=0 baseline arm has no NoiseAug)
  2. AntiCurriculum   — I5_S4's AntiCurriculum_30to00 noise schedule (alpha: 0.30 at
                        epoch 0 -> 0.00 at final epoch), NOT I26_S1's case-order
                        curriculum (that one was NEGATIVE/abandoned for FeatLSTM,
                        +28.2%). User confirmed this is the intended "AntiCurriculum".
  3. Delta loss       — supervised Huber(diff(yhat), diff(y)) auxiliary term,
                        lambda_delta=0.25 (best FeatLSTM value from two independent
                        deltaloss tracks today: I28_S1(this session)/I27+I19_S3
                        (concurrent session) both converge near this point).
  4. PGA              — Physics-Guided Adjustment post-hoc correction (Kim 2026,
                        I19_S1's fit_analytical_model/apply_pga, reused verbatim).

Architecture: FeatLSTM "official" arch (hidden=256, num_layers=3, dropout=0.1,
head_hidden=32, lr=0.001, wd=0.0001, configs/models/featlstm.yaml) — the architecture
AntiCurriculum(I5_S4) was validated on. NOT the I8-HPO-tuned architecture (hidden=64)
used in this session's I28_S1(cic_drift_loss) — those two tracks use different archs
and are not directly comparable; see feedback_verify_none_baseline_constants.md.

Arms (cumulative, each adds one component on top of the previous):
  - baseline          : no noise, no delta loss                        (= B1_S12 0.093037)
  - fixed_noise       : + constant noise_alpha=0.20 (I5_S2 Fixed_best)  (= 0.087677)
  - anticurriculum    : + AntiCurriculum_30to00 instead of constant     (= I5_S4 0.087004)
  - anticurriculum_delta : + lambda_delta=0.25 Huber(diff) loss term    (new, this script)
  - full_pga          : anticurriculum_delta + PGA post-hoc             (new, this script)

Only the last two arms are trained here; the first three are reference values loaded
from prior executions (B1_S12/I5_S2/I5_S4), not re-run.

Output: experiments/executions/class_I/I30/S1/{timestamp}_anticurriculum_deltaloss_pga_featlstm/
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
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, INPUT_DIM, build_raw_cases, preprocess,
    obs_mask, add_noise, raw_to_delta_meta, DeltaMetaRNN, RNN_CFG,
)
from run_I19_S1_physics_guided_adjustment import fit_analytical_model, apply_pga  # noqa: E402
from _i28_cic_drift_runner_3stat import huber  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
LAMBDA_DELTA = 0.25
HUBER_DELTA = 0.1
ANTICURRICULUM_ENDPOINTS = (0.30, 0.00)   # I5_S4 AntiCurriculum_30to00, epoch0 -> last epoch

# Reference values NOT re-run here (loaded from their own prior official executions)
REF_BASELINE = 0.093037            # B1_S12, no noise, no delta loss, no PGA
REF_FIXED_NOISE = 0.087677         # I5_S2 Fixed_best (constant alpha=0.20)
REF_ANTICURRICULUM = 0.087004      # I5_S4 AntiCurriculum_30to00 (no delta loss, no PGA)


def compute_base_std(train_cases: dict) -> np.ndarray:
    all_raw = np.concatenate([info["raw"] for info in train_cases.values()], axis=0)
    return np.std(all_raw, axis=0, ddof=1).astype(np.float32)


def sigma_for_alpha(base_std: np.ndarray, alpha: float) -> np.ndarray | None:
    if alpha <= 0:
        return None
    return np.maximum(alpha * base_std, 1e-8).astype(np.float32)


def anticurriculum_schedule(epoch: int, total: int) -> float:
    start, end = ANTICURRICULUM_ENDPOINTS
    if total <= 1:
        return end
    return start + (end - start) * (epoch / (total - 1))


def delta_loss_batch(pred_src: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor, huber_delta: float) -> torch.Tensor:
    losses = []
    for b in range(pred_src.shape[0]):
        L = int(lengths[b])
        if L < 2:
            continue
        d_pred = pred_src[b, 1:L] - pred_src[b, :L - 1]
        d_true = y[b, 1:L] - y[b, :L - 1]
        losses.append(huber(d_pred - d_true, huber_delta).mean())
    if not losses:
        return torch.zeros((), device=pred_src.device)
    return torch.stack(losses).mean()


def fit_predict_featlstm_combined(
    train_cases: dict, test_case: dict, device: torch.device, seed: int,
    lambda_delta: float, epochs: int = RNN_CFG["epochs"],
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    base_std = compute_base_std(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNN(INPUT_DIM, "FeatLSTM").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        alpha_e = anticurriculum_schedule(epoch, epochs)
        sigma = sigma_for_alpha(base_std, alpha_e)
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]
            seqs.append(raw_to_delta_meta(raw, info["meta"]))
        tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        lengths = torch.tensor([len(s) for s in seqs])
        x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred_src = model(x, lengths)
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()
        l_delta = delta_loss_batch(pred_src, torch.nan_to_num(y), lengths, HUBER_DELTA)
        loss = mse + lambda_delta * l_delta

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else RNN_CFG["epochs"]

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I30/S1" / f"{ts}_anticurriculum_deltaloss_pga_featlstm{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I30_S1: FeatLSTM AntiCurriculum(I5_S4) + Delta loss(lambda=0.25) + PGA(I19_S1) ===")
    log(f"seeds={seeds} epochs={epochs} lambda_delta={LAMBDA_DELTA} huber_delta={HUBER_DELTA}")
    log(f"reference (not re-run): baseline={REF_BASELINE} fixed_noise={REF_FIXED_NOISE} "
        f"anticurriculum={REF_ANTICURRICULUM}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)
    log(f"Clean cases: {len(all_cases)} (C7R8 included)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows = []
    fold_info = []
    t0 = time_mod.time()
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        train_ids = list(train)
        coef, r2, n_fit = fit_analytical_model(train_ids, process_df)
        t_star = float(process_df[process_df["case"].isin(train_ids)]["time"].max())
        fold_info.append({"case": int(tc), "t_star": t_star, "analytical_r2": float(r2), "n_fit_points": int(n_fit)})
        for seed in seeds:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = fit_predict_featlstm_combined(
                    train, all_cases[tc], device, seed, LAMBDA_DELTA, epochs=epochs,
                )
            runs = all_cases[tc]["runs"]
            collect(pred_rows, "FeatLSTM_anticurriculum_delta", seed, tc, runs,
                    all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
        log(f"  case={tc:2d}  t*={t_star:5.0f}  analytical_R2={r2:.3f}(n={n_fit})  seeds done")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")

    # PGA post-hoc: reuse per-fold analytical fit, apply to this arm's predictions only
    process_pga_cols = ["case", "run", "time", "DOC", "feed", "material"]
    adjusted_frames = []
    for finfo in fold_info:
        tc = finfo["case"]
        train_ids = [c for c in CASE_SCOPE if c != tc]
        coef, _, _ = fit_analytical_model(train_ids, process_df)
        t_star = finfo["t_star"]
        sub = pred_df[pred_df["case"] == tc].copy()
        adjusted_frames.append(apply_pga(sub, process_df[process_pga_cols], coef, t_star))
    full = pd.concat(adjusted_frames, ignore_index=True)
    full.to_csv(out_dir / "metrics" / "predictions_with_pga.csv", index=False)

    def macro_rmse(df: pd.DataFrame, col: str) -> tuple[float, float]:
        obs = df[df["observed"]]
        seed_vals = []
        for seed in sorted(obs["seed"].unique()):
            s = obs[obs["seed"] == seed]
            case_vals = [float(np.sqrt(mean_squared_error(g["vb_true"], g[col]))) for _, g in s.groupby("case")]
            seed_vals.append(float(np.mean(case_vals)))
        return float(np.mean(seed_vals)), float(np.std(seed_vals))

    raw_mean, raw_std = macro_rmse(full, "vb_pred")
    pga_mean, pga_std = macro_rmse(full, "vb_pred_pga")

    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I30_S1: FeatLSTM AntiCurriculum+DeltaLoss(+PGA) VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY (cumulative stacking) ===")
    log(f"  baseline (no noise, no delta)                      = {REF_BASELINE:.6f}  (ref, not re-run)")
    log(f"  + fixed noise (alpha=0.20)                          = {REF_FIXED_NOISE:.6f}  (ref, not re-run)")
    log(f"  + AntiCurriculum_30to00 (replaces fixed alpha)       = {REF_ANTICURRICULUM:.6f}  (ref, not re-run)")
    log(f"  + Delta loss (lambda=0.25)                          = {raw_mean:.6f}±{raw_std:.6f}  (this run, raw)")
    log(f"  + PGA post-hoc (full combination)                   = {pga_mean:.6f}±{pga_std:.6f}  (this run, +PGA)")
    log(f"  Delta-loss step vs AntiCurriculum alone: {(raw_mean-REF_ANTICURRICULUM)/REF_ANTICURRICULUM*100:+.2f}%")
    log(f"  PGA step vs Delta-loss (raw):            {(pga_mean-raw_mean)/raw_mean*100:+.2f}%")
    log(f"  Full combo vs plain baseline:            {(pga_mean-REF_BASELINE)/REF_BASELINE*100:+.2f}%")

    summary = {
        "experiment": "I30_S1_anticurriculum_deltaloss_pga_featlstm",
        "seeds": seeds, "lambda_delta": LAMBDA_DELTA, "huber_delta": HUBER_DELTA,
        "anticurriculum_endpoints": ANTICURRICULUM_ENDPOINTS,
        "reference_baseline": REF_BASELINE, "reference_fixed_noise": REF_FIXED_NOISE,
        "reference_anticurriculum": REF_ANTICURRICULUM,
        "anticurriculum_delta_raw": {"mean": raw_mean, "std": raw_std},
        "full_combo_with_pga": {"mean": pga_mean, "std": pga_std},
        "fold_info": fold_info,
        "elapsed_s": round(time_mod.time() - t0, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
