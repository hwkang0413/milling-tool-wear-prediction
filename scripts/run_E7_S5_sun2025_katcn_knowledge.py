#!/usr/bin/env python3
"""E7_S5: Sun et al. (2025) KA-TCN + knowledge embedding.

TCN backbone (project's own 3-layer/64-channel dilated causal TCN structure) with its
final linear head replaced by a KAN (B-spline) layer, plus 2 "knowledge" features
(process code from DOC*feed, wear-state proxy from cumulative machining time — both
causal, no VB used) concatenated to the standard Delta+Meta 15-dim input -> 17-dim.
See configs/techniques/sun2025_katcn_knowledge.yaml for full mechanism/deviations.

Protocol: this project's own LOCV-15 (paper itself never ran wear prediction on NASA,
so there is no external number to reproduce — evaluated under our standard protocol
for leaderboard consistency). No noise augmentation (kept out to isolate the
architecture effect; reference is B1_S12 plain FeatTCN=0.108679, also no noise-aug).

Output: experiments/executions/class_E/E7/S5/{timestamp}_sun2025_katcn_knowledge/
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
    obs_mask, raw_to_delta_meta,
)
from _sun2025_katcn import KATCN, build_knowledge_features  # noqa: E402
from _configs import load_technique_config  # noqa: E402
from _fixed_split_protocol import FIXED_SPLIT_TEST_CASES, fixed_split_train_cases  # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
GRAD_CLIP = 1.0
REF_PLAIN_FEATTCN = 0.108679  # B1_S12, plain (no noise), same 3-stat+C7R8 base pipeline

_cfg = load_technique_config("sun2025_katcn_knowledge")
_hp = _cfg["hyperparameters"]
TCN_CHANNELS = int(_hp["tcn_channels"])
TCN_LAYERS = int(_hp["tcn_layers"])
TCN_KERNEL = int(_hp["tcn_kernel"])
KAN_GRID = int(_hp["kan_grid_size"])
LR = float(_hp["lr"])


def build_case_input(case_info: dict, doc_feed_range, time_range) -> np.ndarray:
    delta_meta = raw_to_delta_meta(case_info["raw"], case_info["meta"])
    doc, feed = case_info["meta"][0, 0], case_info["meta"][0, 1]
    knowledge = build_knowledge_features(doc, feed, case_info["time"], doc_feed_range, time_range)
    return np.concatenate([delta_meta, knowledge], axis=1)


def fit_predict(train_cases: dict, test_case: dict, device: torch.device, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)

    all_doc_feed = [train_cases[c]["meta"][0, 0] * train_cases[c]["meta"][0, 1] for c in train_ids]
    doc_feed_range = (min(all_doc_feed), max(all_doc_feed))
    all_times = np.concatenate([train_cases[c]["time"] for c in train_ids])
    time_range = (float(all_times.min()), float(all_times.max()))

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = KATCN(INPUT_DIM + 2, TCN_CHANNELS, TCN_LAYERS, TCN_KERNEL, KAN_GRID).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [build_case_input(train_cases[c], doc_feed_range, time_range) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _epoch in range(epochs):
        opt.zero_grad()
        pred = model(x)
        loss = ((pred[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_seq = build_case_input(test_case, doc_feed_range, time_range)
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fixed_split", action="store_true",
                    help="Use the papers' fixed train(11)/test({11,12,15,16}) split instead of LOCV-15")
    args = ap.parse_args()
    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS
    protocol = "fixed_split" if args.fixed_split else "locv15"

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    _proto_tag = "_fixed_split" if args.fixed_split else ""
    out_dir = ROOT / "experiments/executions/class_E/E7/S5" / f"{ts}_sun2025_katcn_knowledge{_proto_tag}{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E7_S5: Sun 2025 KA-TCN + knowledge embedding ===")
    log(f"protocol={protocol} tcn_channels={TCN_CHANNELS} layers={TCN_LAYERS} kernel={TCN_KERNEL} kan_grid={KAN_GRID} seeds={seeds}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_raw_cases(signal_df, proc_clean)
    # attach causal machining time (known process variable) per run, aligned to case["runs"]
    time_lookup = process_df.set_index(["case", "run"])["time"].to_dict()
    for c, info in all_cases.items():
        info["time"] = np.array([time_lookup.get((c, int(r)), 0.0) for r in info["runs"]], dtype=np.float32)
    log(f"Clean cases: {len(all_cases)} (C7R8 included)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    pred_rows = []
    t_total = time_mod.time()
    seed_rmses = []
    test_cases_this_run = FIXED_SPLIT_TEST_CASES if args.fixed_split else CASE_SCOPE
    for seed in seeds:
        fold_rmses = []
        for tc in test_cases_this_run:
            if tc not in all_cases:
                continue
            if args.fixed_split:
                train = {c: all_cases[c] for c in fixed_split_train_cases(CASE_SCOPE) if c in all_cases}
            else:
                train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = fit_predict(train, all_cases[tc], device, seed, epochs)
            runs = all_cases[tc]["runs"]
            collect(pred_rows, "KA_TCN_knowledge", seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(tc, runs)
            if omask.sum():
                fold_rmses.append(float(np.sqrt(mean_squared_error(all_cases[tc]["vb"][omask], pred[omask]))))
        seed_rmse = float(np.mean(fold_rmses))
        seed_rmses.append(seed_rmse)
        log(f"  seed={seed}  RMSE={seed_rmse:.6f}")

    mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures", title="E7_S5: Sun2025 KA-TCN+Knowledge VB Trajectory")
    metrics = locv_metrics_from_predictions(pred_df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== SUMMARY ===")
    log(f"  KA-TCN + knowledge  RMSE={mu:.6f}±{sd:.6f}")
    log(f"  Reference: plain FeatTCN(B1_S12, no noise) = {REF_PLAIN_FEATTCN:.6f}")
    log(f"  Delta: {(mu-REF_PLAIN_FEATTCN)/REF_PLAIN_FEATTCN*100:+.2f}%")

    summary = {
        "experiment": "E7_S5_sun2025_katcn_knowledge",
        "protocol": protocol, "seeds": seeds, "epochs": epochs,
        "result": {"mean": mu, "std": sd, "seed_rmses": seed_rmses},
        "reference_plain_feattcn": REF_PLAIN_FEATTCN,
        "elapsed_s": round(time_mod.time() - t_total, 1),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
