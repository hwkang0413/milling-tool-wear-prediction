#!/usr/bin/env python3
"""B4_S3: Shuffled-Sequence Ablation, Feat-axis re-run under the current official A5
(3-stat_nomean: rms/std/absmax, 15-dim) + EXTRAPOLATED_RUNS (Case7 Run8).

B4_S1/S2 (2026-06-23/2026-07-03) established that Feat-axis sequence models (FeatGRU/
FeatLSTM/FeatTCN) use run order (ordered << shuffled) under the *pre-A5-change* 4-stat/
19-dim feature block. Since 2026-07-06 the official A5 is 3-stat_nomean(rms/std/absmax,
15-dim) and B1_S12 confirmed the 16-model baseline under it — this script re-runs *only*
the Feat-axis half of B4_S2 (FeatGRU/FeatLSTM/FeatTCN) under the current A5, changing
nothing else (same shuffle mechanics, same EXTRAPOLATED_RUNS/A2, same 4-sensor/A3, same
5-seed protocol).

Repr-axis (ReprGRU/ReprLSTM/ReprTCN) is NOT re-run here: those models consume raw 4-sensor
signal through a learned TCN encoder, not the hand-crafted Delta+Meta stat block, so A5
does not apply to them (documented exception, same as B1_S12/I3). B4_S2's Repr-axis
numbers remain valid as-is and are just cited below as reference.

All model-fitting code (DeltaMetaRNN, FeatTCN, fit_predict_rnn, fit_predict_feattcn,
build_raw_cache, build_delta_meta, preprocess with EXTRAPOLATED_RUNS baked in) is imported
directly from scripts/run_B1_S12_all16_3stat_official_baseline.py (the current reference
implementation) — no reimplementation, so there is no risk of an accidental second change
sneaking in alongside the A5 swap.

Reference anchors (pre-A5-change, B4_S2, 4-stat/19-dim): FeatGRU ordered=0.100995/
shuffled=0.140106; FeatLSTM ordered=0.094252/shuffled=0.131994; FeatTCN
ordered=0.112825/shuffled=0.127582. FeatLSTM ordered anchor also matches B1_S7 exactly.

Output: experiments/executions/class_B/B4/S3/{timestamp}_shuffled_ablation_3stat/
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
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import (  # noqa: E402
    collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS, SENSORS_4, NON_OBSERVED_RUNS, INPUT_DIM,
    SEEDS as _SEEDS_SHARED, preprocess, obs_mask, build_raw_cache, build_delta_meta,
    fit_predict_rnn, fit_predict_feattcn,
)

SEEDS = list(_SEEDS_SHARED)
FEAT_MODELS = ["FeatGRU", "FeatLSTM", "FeatTCN"]
CONDITIONS = ["ordered", "shuffled"]

REFERENCE_ANCHORS_PRE_A5 = {   # B4_S2, 4-stat/19-dim
    "FeatGRU": {"ordered": 0.100995, "shuffled": 0.140106},
    "FeatLSTM": {"ordered": 0.094252, "shuffled": 0.131994},
    "FeatTCN": {"ordered": 0.112825, "shuffled": 0.127582},
}


def shuffle_delta_cases(cases: dict, rng: np.random.Generator) -> dict:
    """Identical logic to B4_S1/S2 — permute (feat, vb, run) jointly per case."""
    out = {}
    for cid, info in cases.items():
        n = info["n_runs"]
        perm = rng.permutation(n)
        out[cid] = {"seq": info["seq"][perm], "vb": info["vb"][perm],
                    "runs": info["runs"][perm], "n_runs": n}
    return out


def run_delta_seq_locv(all_cases, head_type, condition_name, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if head_type in ("FeatGRU", "FeatLSTM"):
                train = {c: all_cases[c] for c in train_ids}
                preds = fit_predict_rnn(train, {tc: all_cases[tc]}, INPUT_DIM, head_type, device, seed)[tc]
            else:  # FeatTCN
                preds = fit_predict_feattcn(all_cases, train_ids, tc, device, seed)
        runs, vb = all_cases[tc]["runs"], all_cases[tc]["vb"]
        collect(collector, condition_name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global SEEDS
    if args.smoke:
        SEEDS = [0]
        import run_B1_S12_all16_3stat_official_baseline as _b1s12
        _b1s12.RNN_CFG["epochs"] = 3

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments/executions/class_B/B4/S3" / f"{ts}_shuffled_ablation_3stat{_suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B4_S3: Shuffled ablation, Feat-axis, current A5 (3-stat_nomean/15-dim) ===")
    log(f"Sensors=AC+vT+vS+aS, Models={FEAT_MODELS}, Seeds={SEEDS}, INPUT_DIM={INPUT_DIM}")
    log("Repr-axis (ReprGRU/ReprLSTM/ReprTCN) not re-run — A5-exempt, B4_S2 values still valid.")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)   # includes EXTRAPOLATED_RUNS (Case7 Run8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8), device={device}")

    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)
    ordered_cases = build_delta_meta(raw_cache, first_run, proc_clean)
    rng = np.random.default_rng(0)
    shuffled_cases = shuffle_delta_cases(ordered_cases, rng)
    cases_by_cond = {"ordered": ordered_cases, "shuffled": shuffled_cases}

    results = {m: {} for m in FEAT_MODELS}
    pred_rows = []
    t_total = time_mod.time()
    for model_type in FEAT_MODELS:
        for cond in CONDITIONS:
            t0 = time_mod.time()
            name = f"{model_type}_{cond}"
            seed_rmses = []
            for seed in SEEDS:
                rmse = run_delta_seq_locv(cases_by_cond[cond], model_type, name, device, seed, pred_rows)
                seed_rmses.append(rmse)
            results[model_type][cond] = {"mean": float(np.mean(seed_rmses)),
                                         "std": float(np.std(seed_rmses)),
                                         "seed_rmses": seed_rmses, "n_seed": len(SEEDS)}
            log(f"  {model_type:<10} {cond:<10} RMSE={np.mean(seed_rmses):.6f}±{np.std(seed_rmses):.6f}  "
                f"[{time_mod.time()-t0:.0f}s]")

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="B4_S3: Shuffled ablation (Feat-axis, 3-stat) — Case-wise VB Trajectory")

    met = locv_metrics_from_predictions(pred_df)
    met.to_csv(out_dir / "metrics" / "metrics_rmse_r2_mae.csv", index=False)

    log("\n=== SUMMARY (RMSE / R² / MAE, observed-VB LOCV-15) ===")
    log(f"{'Model':<10}{'condition':<10}{'RMSE':>10}{'R2':>9}{'MAE':>9}{'Δ(shuf-ord)':>14}")
    log("-" * 62)
    rows = met.set_index("model")
    for m in FEAT_MODELS:
        ro = rows.loc[f"{m}_ordered"]
        rs = rows.loc[f"{m}_shuffled"]
        log(f"{m:<10}{'ordered':<10}{ro['rmse_mean']:>10.4f}{ro['r2_mean']:>9.3f}{ro['mae_mean']:>9.4f}")
        log(f"{m:<10}{'shuffled':<10}{rs['rmse_mean']:>10.4f}{rs['r2_mean']:>9.3f}{rs['mae_mean']:>9.4f}"
            f"{rs['rmse_mean']-ro['rmse_mean']:>+14.4f}")
        anchor = REFERENCE_ANCHORS_PRE_A5[m]
        log(f"  pre-A5 anchor (B4_S2, 4-stat): ordered={anchor['ordered']}, shuffled={anchor['shuffled']}")

    summary = {"experiment": "B4_S3_shuffled_ablation_3stat",
               "sensors": SENSORS_4, "models": FEAT_MODELS, "seeds": SEEDS,
               "input_dim": INPUT_DIM, "extrapolated_runs_included": True,
               "reference_anchors_pre_a5_change": REFERENCE_ANCHORS_PRE_A5,
               "elapsed_s": round(time_mod.time() - t_total, 1),
               "metrics": met[["model", "rmse_mean", "rmse_std", "r2_mean", "mae_mean"]].to_dict("records")}
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {summary['elapsed_s']}s → {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
