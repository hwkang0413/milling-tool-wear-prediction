#!/usr/bin/env python3
"""I30_S2: FeatGRU/FeatTCN stacking AntiCurriculum(noise schedule) + MonoReg(train-only,
DWA) + PGA(post-hoc) — extends I30_S1(FeatLSTM: AntiCurriculum+NoiseAug+DeltaLoss+PGA)
to the other 2 RS models, using MonoReg instead of Delta Loss (Delta Loss showed ~0%
effect for FeatGRU/FeatTCN in I28_S1, so it's dropped here; MonoReg(I14_S5) is the
established RS-wide positive technique).

Architecture: official B1 (configs/models/featgru.yaml, feattcn.yaml — same track
AntiCurriculum(I5_S4) was validated on, NOT the I8-HPO architecture MonoReg(I14_S5) was
originally validated on — same caveat as I30_S1).

Components:
  - AntiCurriculum_30to00 noise schedule (I5_S4's make_schedule mechanism, alpha:
    epoch0=0.30 -> last epoch=0.00)
  - MonoReg train-only (_i14_monoreg_runner.py's mono_loss/dwa_weights, applied to each
    training case's own predicted sequence — no held-out exposure, A9-compliant)
  - PGA post-hoc (I19_S1's fit_analytical_model/apply_pga, Case11-only in this LOCV
    scope) — reported as an optional final step on the same trained model's predictions,
    both with and without, since FeatTCN showed PGA REGRESSION in I19_S5 (Case11 only).

Output: experiments/executions/class_I/I30/S2/{timestamp}_anticurriculum_monoreg_pga_featgru_feattcn/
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

from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, INPUT_DIM, build_raw_cases, preprocess,
    obs_mask, raw_to_delta_meta, add_noise, DeltaMetaRNN, FeatTCN, RNN_CFG,
)
from run_I19_S1_physics_guided_adjustment import fit_analytical_model, apply_pga  # noqa: E402
from _i14_monoreg_runner import mono_loss, dwa_weights, MONO_MARGIN, MONO_TAU_D  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = RNN_CFG["epochs"]
GRAD_CLIP = RNN_CFG["grad_clip"]
ANTICURRICULUM_ENDPOINTS = (0.30, 0.00)

CASE11 = 11

# Reference points (not re-run here — each already has its own official execution)
REFS = {
    "FeatGRU": {"baseline_no_noise": 0.096631, "fixed_best_noiseaug": 0.087690,
                "anticurriculum_alone": 0.086669, "monoreg_trainonly_alone": 0.088863},
    "FeatTCN": {"baseline_no_noise": 0.108679, "fixed_best_noiseaug": 0.100630,
                "anticurriculum_alone": 0.100746, "monoreg_trainonly_alone": 0.101110},
}
MODEL_KIND = {"FeatGRU": "rnn", "FeatTCN": "tcn"}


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


def mono_loss_train_cases(pred_src: torch.Tensor, lengths: torch.Tensor, margin: float,
                          tau_d: float, device: torch.device) -> torch.Tensor:
    losses = []
    for b in range(pred_src.shape[0]):
        L = int(lengths[b])
        if L < 2:
            continue
        losses.append(mono_loss(pred_src[b, :L], margin, tau_d, device))
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def fit_predict(model_name: str, train_cases: dict, test_case: dict, device: torch.device,
                seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)
    base_std = compute_base_std(train_cases)
    kind = MODEL_KIND[model_name]

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = (DeltaMetaRNN(INPUT_DIM, model_name) if kind == "rnn"
             else FeatTCN(INPUT_DIM)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    hist_source: list[float] = []
    hist_mono: list[float] = []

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
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        if kind == "rnn":
            x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
            pred_src = model(x, lengths)
        else:
            x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
            pred_src = model(x)

        opt.zero_grad()
        mse = ((pred_src[mask] - y[mask]) ** 2).mean()
        l_mono = mono_loss_train_cases(pred_src, lengths, MONO_MARGIN, MONO_TAU_D, device)
        hist_source.append(float(mse.detach().cpu())); hist_mono.append(float(l_mono.detach().cpu()))
        lam_s, lam_m = dwa_weights(hist_source, hist_mono, epoch)
        loss = lam_s * mse + lam_m * l_mono

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    if kind == "rnn":
        xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
        lt = torch.tensor([test_case["n_runs"]])
        with torch.no_grad():
            pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    else:
        xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
        with torch.no_grad():
            pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_I/I30/S2" / f"{ts}_anticurriculum_monoreg_pga_featgru_feattcn{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I30_S2: FeatGRU/FeatTCN AntiCurriculum(noise)+MonoReg(train-only)+PGA ===")
    log(f"seeds={seeds} epochs={epochs}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)
    log(f"Clean cases: {len(all_cases)} (C7R8 included)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    train_ids_pga = [c for c in CASE_SCOPE if c != CASE11]
    coef, r2, n_fit = fit_analytical_model(train_ids_pga, process_df)
    t_star = float(process_df[process_df["case"].isin(train_ids_pga)]["time"].max())
    log(f"PGA: t*={t_star:.0f} analytical_R2={r2:.3f}(n={n_fit})")

    pred_rows = []
    results = {}
    t_total = time_mod.time()
    for model_name in ["FeatGRU", "FeatTCN"]:
        t0 = time_mod.time()
        seed_rmses_raw = []
        for seed in seeds:
            fold_rmses = []
            for tc in CASE_SCOPE:
                if tc not in all_cases:
                    continue
                train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred = fit_predict(model_name, train, all_cases[tc], device, seed, epochs)
                runs = all_cases[tc]["runs"]
                collect(pred_rows, model_name, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
                omask = obs_mask(tc, runs)
                if omask.sum():
                    fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
            seed_rmse = float(np.mean(fold_rmses))
            seed_rmses_raw.append(seed_rmse)
            log(f"  {model_name:<10} seed={seed}  RMSE(raw)={seed_rmse:.6f}")
        mu_raw, sd_raw = float(np.mean(seed_rmses_raw)), float(np.std(seed_rmses_raw))
        log(f"  -> {model_name:<10} raw RMSE={mu_raw:.6f}±{sd_raw:.6f}  [{time_mod.time()-t0:.0f}s]")
        results[model_name] = {"raw": {"mean": mu_raw, "std": sd_raw, "seed_rmses": seed_rmses_raw}}

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I30_S2: FeatGRU/FeatTCN AntiCurriculum+MonoReg(+PGA) VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    # PGA post-hoc on Case 11 (both models use the same analytical fit above)
    for model_name in ["FeatGRU", "FeatTCN"]:
        sub = pred_df[(pred_df["model"] == model_name) & (pred_df["case"] == CASE11)].copy()
        adj = apply_pga(sub, process_df, coef, t_star)
        pga_full = pred_df[pred_df["model"] == model_name].copy()
        pga_full = pga_full.merge(adj[["seed", "case", "run", "vb_pred_pga"]], on=["seed", "case", "run"], how="left")
        pga_full["vb_pred_final"] = pga_full["vb_pred_pga"].combine_first(pga_full["vb_pred"])

        seed_rmses_pga = []
        for seed, g in pga_full.groupby("seed"):
            case_rmses = []
            for tc, gg in g.groupby("case"):
                omask = obs_mask(tc, gg["run"].to_numpy())
                if omask.sum():
                    case_rmses.append(float(np.sqrt(mean_squared_error(
                        gg["vb_true"].to_numpy()[omask], gg["vb_pred_final"].to_numpy()[omask]))))
            seed_rmses_pga.append(float(np.mean(case_rmses)))
        mu_pga, sd_pga = float(np.mean(seed_rmses_pga)), float(np.std(seed_rmses_pga))
        results[model_name]["with_pga"] = {"mean": mu_pga, "std": sd_pga, "seed_rmses": seed_rmses_pga}

    log("\n=== SUMMARY ===")
    for m in ["FeatGRU", "FeatTCN"]:
        r = results[m]
        log(f"  {m}: baseline(no-noise)={REFS[m]['baseline_no_noise']:.6f}  "
            f"Fixed_best_NoiseAug={REFS[m]['fixed_best_noiseaug']:.6f}  "
            f"AntiCurriculum_alone={REFS[m]['anticurriculum_alone']:.6f}  "
            f"MonoReg_trainonly_alone={REFS[m]['monoreg_trainonly_alone']:.6f}")
        log(f"  {m}: **combined(AntiCurriculum+MonoReg)={r['raw']['mean']:.6f}±{r['raw']['std']:.6f}**  "
            f"+PGA={r['with_pga']['mean']:.6f}±{r['with_pga']['std']:.6f}  "
            f"(PGA Δ={r['with_pga']['mean']-r['raw']['mean']:+.6f})")

    summary = {
        "experiment": "I30_S2_anticurriculum_monoreg_pga_featgru_feattcn",
        "seeds": seeds, "epochs": epochs, "anticurriculum_endpoints": ANTICURRICULUM_ENDPOINTS,
        "references": REFS, "results": results,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
