#!/usr/bin/env python3
"""E8_S1: Hyperparameter-sensitivity GRID sweep across every ML/DL model family.

Purpose (2026-07-10, user request): check whether the run-sequence (RS: FeatGRU/
FeatLSTM/FeatTCN/Repr*/WDCNN) family's edge over run-independent (RI) models is an
artifact of a favorable HPO search, rather than a property that holds across the
hyperparameter space. Order: ML(Deterministic) -> ML(Stochastic) -> DL(Feature-based)
-> DL(Signal-based) -> Papers' implementations.

Design (see _e8_hpo_sweep.py docstring for full rationale):
  - <=3 hyperparameter axes / <=5 values per axis per model — a capped GRID.
  - seed=0 LOCV-15 per grid point (I8 search-phase proxy convention).
  - Primary artifact: full RMSE distribution per model across its grid, not a
    single cherry-picked "best" — grid_results.csv / grid_summary.csv.
  - Resumable: checkpoint.txt + --resume DIR (H6_S4-style).

Usage:
  python run_E8_S1_hpo_sensitivity_sweep.py --smoke
  python run_E8_S1_hpo_sensitivity_sweep.py                       # full sweep, all stages
  python run_E8_S1_hpo_sensitivity_sweep.py --stage dl_signal      # one stage only
  python run_E8_S1_hpo_sensitivity_sweep.py --resume <exec_dir>    # continue interrupted run

Output: experiments/executions/class_E/E8/S1/{timestamp}_hpo_sensitivity_sweep/
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _e8_hpo_sweep as E8  # noqa: E402
from _artifacts import (  # noqa: E402
    locv_metrics_from_predictions, plot_case_trajectories, save_predictions,
)
from _configs import load_model_config, load_technique_config  # noqa: E402

RS_MODELS = {"FeatGRU", "FeatLSTM", "FeatTCN", "ReprGRU", "ReprLSTM", "ReprTCN", "WDCNN",
             "Otic2025_FactoredLSTM", "benchmark2026_ExtraTreesLSTM", "Mo2023_SDNN_stacked",
             "Sun2025_KATCN"}
SIGNAL_MODELS = {"SignalMLP", "SignalCNN", "SignalGRU", "SignalLSTM",
                 "ReprGRU", "ReprLSTM", "ReprTCN", "WDCNN"}

_OFFICIAL_RMSE_LOOKUP = {
    "Ridge": ("models", "ridge"), "Lasso": ("models", "lasso"), "ElasticNet": ("models", "elasticnet"),
    "PLSR": ("models", "plsr"), "SVR": ("models", "svr"), "RandomForest": ("models", "random_forest"),
    "XGBoost": ("models", "xgboost"), "GPR": ("models", "gpr"), "FeatureMLP": ("models", "featuremlp"),
    "BNN": ("models", "bnn"), "FeatGRU": ("models", "featgru"), "FeatLSTM": ("models", "featlstm"),
    "FeatTCN": ("models", "feattcn"), "ReprGRU": ("models", "reprgru"), "ReprLSTM": ("models", "reprlstm"),
    "WDCNN": ("models", "zhang2017_wdcnn"),
}


def official_rmse(model_name: str) -> float | None:
    kind_name = _OFFICIAL_RMSE_LOOKUP.get(model_name)
    if kind_name is None:
        return None
    kind, name = kind_name
    try:
        cfg = load_model_config(name) if kind == "models" else load_technique_config(name)
    except FileNotFoundError:
        return None
    return cfg.get("official_baseline_rmse")


def build_ctx(log) -> dict:
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + E8.SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(E8.CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(E8.CASE_SCOPE)].copy()
    proc_clean = E8.preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (C7R8 extrapolated included)")

    all_cases = E8.build_raw_cases(signal_df, proc_clean)
    E8.attach_time(all_cases, process_df)
    log(f"Feature-based cases built: {len(all_cases)}")

    log("Building run-independent raw-signal cache (Signal{MLP,CNN,GRU,LSTM})...")
    sig_len = E8._b1s11.compute_sig_len(signal_df, proc_clean)
    sig_cache_indep = E8._b1s11.build_signal_cache(signal_df, proc_clean, sig_len)
    log(f"  sig_len={sig_len}, cached runs={len(sig_cache_indep)}")

    log("Building run-sequence raw-signal cache (Repr*/WDCNN)...")
    sig_cases_seq = E8._b1s12.build_signal_cache(signal_df, proc_clean)
    log(f"  cached cases={len(sig_cases_seq)}")

    return {"all_cases": all_cases, "proc_clean": proc_clean,
            "sig_cache_indep": sig_cache_indep, "sig_cases_seq": sig_cases_seq}


def flush_csv(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    pd.DataFrame(rows).to_csv(out_dir / "metrics" / "grid_results.csv", index=False)


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    agg = (df.groupby(["stage", "model"])["rmse"]
             .agg(n="count", rmse_min="min", rmse_median="median", rmse_max="max",
                  rmse_mean="mean", rmse_std="std")
             .reset_index())
    agg["rmse_std"] = agg["rmse_std"].fillna(0.0)
    agg["official_baseline_rmse"] = agg["model"].map(official_rmse)
    agg["is_rs"] = agg["model"].isin(RS_MODELS)
    agg["is_signal"] = agg["model"].isin(SIGNAL_MODELS)
    return agg.sort_values(["stage", "rmse_median"])


def plot_grid_distribution(summary_df: pd.DataFrame, out_dir: Path, grid_df: pd.DataFrame) -> None:
    order = summary_df.sort_values("rmse_median")["model"].tolist()
    fig, ax = plt.subplots(figsize=(max(10, 0.5 * len(order)), 6))
    data = [grid_df[grid_df["model"] == m]["rmse"].values for m in order]
    colors = ["#d62728" if m in RS_MODELS else "#1f77b4" for m in order]
    bp = ax.boxplot(data, positions=np.arange(len(order)), widths=0.6, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    for i, m in enumerate(order):
        ref = official_rmse(m)
        if ref is not None:
            ax.scatter([i], [ref], marker="*", s=90, color="black", zorder=5,
                      label="Official baseline (in-grid point)" if i == 0 else None)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Observed-VB LOCV-15 RMSE (seed=0, full grid)")
    ax.set_title("E8: HPO-sensitivity grid distribution per model\n"
                 "(red=run-sequence, blue=run-independent; ★=official tuned config)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "grid_distribution.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / "grid_distribution.svg", bbox_inches="tight")
    plt.close(fig)

    # RS vs RI grouped comparison (median/min/max envelope)
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, mask, color in [("Run-sequence (RS)", summary_df["is_rs"], "#d62728"),
                               ("Run-independent (RI)", ~summary_df["is_rs"], "#1f77b4")]:
        sub = summary_df[mask]
        if sub.empty:
            continue
        ax.scatter(sub["model"], sub["rmse_median"], color=color, label=f"{label} median", zorder=5)
        ax.vlines(sub["model"], sub["rmse_min"], sub["rmse_max"], color=color, alpha=0.4, lw=6)
    ax.tick_params(axis="x", labelrotation=75, labelsize=7)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.set_ylabel("RMSE (grid median, min-max bar)")
    ax.set_title("E8: RS vs RI — grid range, not cherry-picked best")
    ax.grid(True, axis="y", alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rs_vs_ri_range.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_and_collect_point(stage: str, model: str, params: dict, ctx: dict, device, tag: str) -> tuple[float, list]:
    rows: list[dict] = []
    rmse = E8.eval_combo(stage, model, params, ctx, device, seed=E8.PROXY_SEED, collector=rows)
    return rmse, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny grids, 3 cases, quick correctness check")
    ap.add_argument("--stage", choices=E8.STAGE_ORDER, default=None,
                    help="run a single stage only (default: all, in order)")
    ap.add_argument("--resume", default=None, metavar="DIR", help="resume an interrupted run")
    args = ap.parse_args()

    if args.resume:
        out_dir = Path(args.resume).resolve()
        if not out_dir.exists():
            raise SystemExit(f"Resume directory not found: {out_dir}")
    else:
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        suffix = "_smoke" if args.smoke else ""
        out_dir = ROOT / "experiments/executions/class_E/E8/S1" / f"{ts}_hpo_sensitivity_sweep{suffix}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log("=== E8_S1: HPO-sensitivity grid sweep ===")
    log(f"Output: {out_dir}")

    grid_specs = E8.GRID_SPECS
    if args.smoke:
        # Shrink every axis to its first 2 values and cases to a 3-case subset for a quick
        # correctness pass (not a real sensitivity result).
        grid_specs = {
            stage: {m: {**s, "axes": {k: v[:2] for k, v in s["axes"].items()}}
                    for m, s in models.items()}
            for stage, models in E8.GRID_SPECS.items()
        }
        # Keep 2 fixed-split test cases (11, 12) alongside 3 regular cases so both the
        # LOCV-15 and fixed-split (papers stage) code paths get exercised in --smoke.
        E8.CASE_SCOPE[:] = [c for c in [1, 2, 3, 11, 12] if c in E8.CASE_SCOPE]

    stages = [args.stage] if args.stage else E8.STAGE_ORDER
    n_combos_total = sum(len(E8.grid_combos(s["axes"])) for stage in stages for s in grid_specs[stage].values())
    log(f"Stages: {stages}")
    log(f"Total grid points to evaluate (all stages/models): {n_combos_total}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    log("Building shared data caches (once, reused across all stages/models)...")
    ctx = build_ctx(log)

    completed = E8.load_completed(out_dir)
    log(f"Already completed (resume): {len(completed)}")
    results_path = out_dir / "metrics" / "grid_results.csv"
    rows: list[dict] = (pd.read_csv(results_path).to_dict("records") if results_path.exists() else [])

    combo_lookup: dict[str, dict] = {}  # combo_key -> original python dict (types preserved)

    t0 = time_mod.time()
    n_done_this_run = 0
    for stage in stages:
        for model_name, spec in grid_specs[stage].items():
            combos = E8.grid_combos(spec["axes"])
            for ci, combo in enumerate(combos, 1):
                key = E8.combo_key(stage, model_name, combo)
                combo_lookup[key] = combo
                if key in completed:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    t_pt = time_mod.time()
                    rmse = E8.eval_combo(stage, model_name, combo, ctx, device, seed=E8.PROXY_SEED)
                    elapsed = time_mod.time() - t_pt
                row = {"stage": stage, "model": model_name, "combo_key": key,
                      **{f"hp_{k}": v for k, v in combo.items()}, "rmse": rmse, "elapsed_s": round(elapsed, 2)}
                rows.append(row)
                E8.mark_done(out_dir, key)
                flush_csv(out_dir, rows)
                n_done_this_run += 1
                log(f"[{stage}/{model_name} {ci}/{len(combos)}] {combo} -> RMSE={rmse:.6f} [{elapsed:.1f}s]"
                   f"  (total done this run: {n_done_this_run}, elapsed: {time_mod.time()-t0:.0f}s)")

    if not rows:
        log("No grid points evaluated (all already complete?). Exiting.")
        print(f"EXECUTION_DIR={out_dir}", flush=True)
        return

    grid_df = pd.DataFrame(rows)
    summary_df = summarize(rows)
    summary_df.to_csv(out_dir / "metrics" / "grid_summary.csv", index=False)
    log("\n=== Grid summary (median RMSE, sorted) ===")
    log("\n" + summary_df[["stage", "model", "n", "rmse_min", "rmse_median", "rmse_max",
                           "official_baseline_rmse"]].to_string(index=False))

    plot_grid_distribution(summary_df, out_dir / "figures", grid_df)

    # ── Baseline-config and grid-best-config predictions/trajectories (only these 2
    # points per model get full prediction artifacts — full-grid artifacts would be
    # prohibitively large across hundreds of combos per model). ──
    log("\nCollecting predictions for grid-best config per model (trajectory plots)...")
    best_rows: list[dict] = []
    for stage in stages:
        for model_name, spec in grid_specs[stage].items():
            sub = grid_df[(grid_df["stage"] == stage) & (grid_df["model"] == model_name)]
            sub = sub[sub["rmse"].notna()]
            if sub.empty:
                log(f"  [WARN] {model_name}: all grid points NaN, skipping grid-best rerun")
                continue
            best = sub.loc[sub["rmse"].idxmin()]
            best_params = combo_lookup.get(best["combo_key"])
            if best_params is None:  # resumed run: combo wasn't (re)generated this session
                best_params = {k[3:]: v for k, v in best.items() if k.startswith("hp_")}
                best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, coll = run_and_collect_point(stage, model_name, best_params, ctx, device, "grid_best")
                best_rows.extend(coll)
            except Exception as e:  # noqa: BLE001
                log(f"  [WARN] grid-best rerun failed for {model_name}: {e}")

    if best_rows:
        pred_df = save_predictions(best_rows, out_dir / "metrics")
        plot_case_trajectories(pred_df, out_dir / "figures",
                               title="E8: grid-best-config VB trajectories (per model)")
        metrics = locv_metrics_from_predictions(pred_df)
        metrics.to_csv(out_dir / "metrics" / "grid_best_locv_metrics.csv", index=False)

    summary = {
        "experiment": "E8_S1_hpo_sensitivity_sweep",
        "stages_run": stages, "smoke": args.smoke,
        "n_grid_points_total": len(rows),
        "protocol": "seed=0 LOCV-15 per grid point (fixed-split for benchmark2026/Mo2023 papers)",
        "max_axes": E8.MAX_AXES, "max_values_per_axis": E8.MAX_VALUES,
        "elapsed_s_this_run": round(time_mod.time() - t0, 1),
        "execution_dir": str(out_dir),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log(f"\nDone. {len(rows)} grid points total. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
