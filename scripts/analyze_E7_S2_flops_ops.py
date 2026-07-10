#!/usr/bin/env python3
"""E7_S2: FLOPs / operation estimates for E7_S1 hardware table.

Definitions:
  - Dense neural/linear FLOPs use 1 MAC = 2 FLOPs.
  - Estimates exclude feature extraction and scaler/normalizer transforms, matching
    E7_S1's timed predict-only path.
  - Activations, bias adds, packing/padding overhead, CPU/GPU launch overhead, exp/sqrt
    library costs, and tree branch mechanics are not folded into FLOPs.
  - Tree ensembles are reported as comparisons/run, because their predict path is
    branch traversal rather than dense floating-point arithmetic.
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _extra_ml_models import EXTRA_ML_MODELS, make_extra_ml_model  # noqa: E402
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    BNN_CFG,
    CASE_SCOPE,
    INPUT_DIM,
    ML_MODELS,
    RNN_CFG,
    SENSORS,
    TCN_CFG,
    build_raw_cases,
    make_sklearn_model,
    preprocess,
    raw_to_delta_meta,
    _NEEDS_SCALE,
)

E7_S1_DIR = ROOT / "experiments/executions/class_E/E7/S1/2026-07-09_171121_hardware_performance_feature_models"
OUT_DIR = ROOT / "experiments/executions/class_E/E7/S2" / f"{datetime.now():%Y-%m-%d_%H%M%S}_flops_ops_estimates"
D = INPUT_DIM


def build_flat(cases: dict[int, dict]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for info in cases.values():
        xs.append(raw_to_delta_meta(info["raw"], info["meta"]))
        ys.append(info["vb"])
    return np.vstack(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def dense_linear_flops(input_dim: int = D) -> int:
    return int(2 * input_dim + 1)


def mlp_flops(input_dim: int = D, hidden: tuple[int, int] = (128, 64), mc_samples: int = 1) -> int:
    macs = input_dim * hidden[0] + hidden[0] * hidden[1] + hidden[1] * 1
    return int(2 * macs * mc_samples)


def rnn_flops(cell: str, input_dim: int = D) -> int:
    hidden = int(RNN_CFG["hidden_size"])
    layers = int(RNN_CFG["num_layers"])
    head_hidden = int(RNN_CFG["head_hidden"])
    gates = 4 if cell == "FeatLSTM" else 3
    macs = 0
    layer_input = input_dim
    for _ in range(layers):
        macs += gates * (layer_input * hidden + hidden * hidden)
        layer_input = hidden
    macs += hidden * head_hidden + head_hidden * 1
    return int(2 * macs)


def tcn_flops(input_dim: int = D) -> int:
    channels = tuple(TCN_CFG["channels"])
    kernel = int(TCN_CFG["kernel_size"])
    macs = 0
    cin = input_dim
    for cout in channels:
        macs += cin * cout * kernel
        cin = cout
    macs += cin * 1  # 1x1 head conv per timestep
    return int(2 * macs)


def tree_path_comparisons_sklearn(model, x: np.ndarray) -> float:
    estimators = []
    if hasattr(model, "estimators_"):
        arr = np.asarray(model.estimators_, dtype=object).ravel()
        estimators = [e for e in arr if e is not None]
    elif hasattr(model, "tree_"):
        estimators = [model]
    if not estimators:
        return float("nan")
    per_est = []
    for est in estimators:
        # decision_path includes the leaf; internal nodes correspond to comparisons.
        counts = np.asarray(est.decision_path(x).sum(axis=1)).ravel() - 1
        per_est.append(counts.astype(float))
    return float(np.vstack(per_est).sum(axis=0).mean())


def xgb_path_comparisons(model, x: np.ndarray) -> float:
    booster = model.get_booster()
    tree_df = booster.trees_to_dataframe()
    depths: dict[tuple[int, int], int] = {}
    for tree_id, g in tree_df.groupby("Tree"):
        child_map = {}
        for row in g.itertuples(index=False):
            if row.Feature == "Leaf":
                continue
            node = int(row.Node)
            for child in (row.Yes, row.No, row.Missing):
                if isinstance(child, str):
                    child_map.setdefault(node, set()).add(int(child.split("-")[-1]))
        stack = [(0, 0)]
        seen = set()
        while stack:
            node, depth = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            depths[(int(tree_id), int(node))] = int(depth)
            for child in child_map.get(node, ()):
                stack.append((child, depth + 1))
    leaves = model.apply(x)
    if leaves.ndim == 1:
        leaves = leaves[:, None]
    vals = []
    for row in leaves:
        vals.append(sum(depths.get((tree_id, int(node_id)), np.nan) for tree_id, node_id in enumerate(row)))
    return float(np.nanmean(vals))


def fit_model(name: str, train_cases: dict[int, dict], seed: int = 0):
    x_tr, y_tr = build_flat(train_cases)
    if name in _NEEDS_SCALE or name == "KNN":
        scaler = StandardScaler().fit(x_tr)
        x_tr = scaler.transform(x_tr)
    model = make_extra_ml_model(name, seed) if name in EXTRA_ML_MODELS else make_sklearn_model(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x_tr, y_tr)
    return model


def estimate_dynamic_ops(cases: dict[int, dict]) -> pd.DataFrame:
    rows = []
    models = ["SVR", "GPR", "KNN", "RandomForest", "ExtraTrees", "GradientBoosting", "XGBoost"]
    for model_name in models:
        for test_case_id in CASE_SCOPE:
            if test_case_id not in cases:
                continue
            train = {c: cases[c] for c in CASE_SCOPE if c != test_case_id and c in cases}
            x_te = raw_to_delta_meta(cases[test_case_id]["raw"], cases[test_case_id]["meta"])
            if model_name in _NEEDS_SCALE or model_name == "KNN":
                x_tr, _ = build_flat(train)
                scaler = StandardScaler().fit(x_tr)
                x_te_eval = scaler.transform(x_te)
            else:
                x_te_eval = x_te
            model = fit_model(model_name, train)
            n_train = sum(info["n_runs"] for info in train.values())

            if model_name == "SVR":
                n_support = int(np.sum(model.n_support_))
                # RBF distance arithmetic + weighted sum; exp calls reported separately.
                flops = n_support * (3 * D + 3)
                exp_calls = n_support
                comparisons = np.nan
            elif model_name == "GPR":
                # Matern kernel to every training point + alpha dot; exp/sqrt costs omitted.
                flops = n_train * (3 * D + 5)
                exp_calls = n_train
                comparisons = np.nan
            elif model_name == "KNN":
                # Brute-force Euclidean/Manhattan distance arithmetic; top-k selection omitted.
                flops = n_train * (3 * D)
                exp_calls = 0
                comparisons = np.nan
            elif model_name == "XGBoost":
                flops = np.nan
                exp_calls = 0
                comparisons = xgb_path_comparisons(model, x_te_eval)
            else:
                flops = np.nan
                exp_calls = 0
                comparisons = tree_path_comparisons_sklearn(model, x_te_eval)

            rows.append({
                "model": model_name,
                "case": int(test_case_id),
                "n_runs": int(cases[test_case_id]["n_runs"]),
                "n_train_runs": int(n_train),
                "estimated_flops_per_run": float(flops) if np.isfinite(flops) else np.nan,
                "estimated_kflops_per_run": float(flops) / 1000.0 if np.isfinite(flops) else np.nan,
                "exp_or_sqrt_calls_per_run": float(exp_calls),
                "tree_comparisons_per_run": float(comparisons) if np.isfinite(comparisons) else np.nan,
            })
    return pd.DataFrame(rows)


def main() -> None:
    for sub in ("metrics", "logs"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    cases = build_raw_cases(signal_df, preprocess(process_df))

    dynamic = estimate_dynamic_ops(cases)
    dynamic.to_csv(OUT_DIR / "metrics" / "flops_ops_per_case.csv", index=False)
    dyn_summary = (
        dynamic.groupby("model", as_index=False)
        .agg(
            estimated_kflops_per_run_mean=("estimated_kflops_per_run", "mean"),
            estimated_kflops_per_run_std=("estimated_kflops_per_run", "std"),
            exp_or_sqrt_calls_per_run_mean=("exp_or_sqrt_calls_per_run", "mean"),
            tree_comparisons_per_run_mean=("tree_comparisons_per_run", "mean"),
            tree_comparisons_per_run_std=("tree_comparisons_per_run", "std"),
        )
    )

    static_rows = [
        {"model": "Ridge", "estimated_kflops_per_run_mean": dense_linear_flops() / 1000.0, "flops_kind": "dense-linear"},
        {"model": "Lasso", "estimated_kflops_per_run_mean": dense_linear_flops() / 1000.0, "flops_kind": "dense-linear"},
        {"model": "ElasticNet", "estimated_kflops_per_run_mean": dense_linear_flops() / 1000.0, "flops_kind": "dense-linear"},
        {"model": "PLSR", "estimated_kflops_per_run_mean": dense_linear_flops() / 1000.0, "flops_kind": "linearized-predict"},
        {"model": "FeatureMLP", "estimated_kflops_per_run_mean": mlp_flops() / 1000.0, "flops_kind": "dense-nn"},
        {"model": "BNN", "estimated_kflops_per_run_mean": mlp_flops(mc_samples=int(BNN_CFG["mc"])) / 1000.0, "flops_kind": "dense-nn-mc-dropout"},
        {"model": "FeatTCN", "estimated_kflops_per_run_mean": tcn_flops() / 1000.0, "flops_kind": "conv1d-sequence"},
        {"model": "FeatGRU", "estimated_kflops_per_run_mean": rnn_flops("FeatGRU") / 1000.0, "flops_kind": "recurrent-sequence"},
        {"model": "FeatLSTM", "estimated_kflops_per_run_mean": rnn_flops("FeatLSTM") / 1000.0, "flops_kind": "recurrent-sequence"},
    ]
    static = pd.DataFrame(static_rows)
    summary = pd.concat([static, dyn_summary], ignore_index=True, sort=False)
    summary["estimated_kflops_per_run_std"] = summary["estimated_kflops_per_run_std"].fillna(0.0)
    summary["exp_or_sqrt_calls_per_run_mean"] = summary["exp_or_sqrt_calls_per_run_mean"].fillna(0.0)
    summary["tree_comparisons_per_run_mean"] = summary["tree_comparisons_per_run_mean"].fillna(0.0)

    e7 = pd.read_csv(E7_S1_DIR / "metrics" / "hardware_summary.csv")
    merged = e7.merge(summary, on="model", how="left")
    merged = merged.sort_values("inference_ms_per_run_mean").reset_index(drop=True)
    merged.to_csv(OUT_DIR / "metrics" / "hardware_summary_with_flops_ops.csv", index=False)
    summary.to_csv(OUT_DIR / "metrics" / "flops_ops_summary.csv", index=False)

    meta = {
        "experiment": "E7_S2_flops_ops_estimates",
        "definition": "1 MAC = 2 FLOPs; predict-only model arithmetic; tree models reported as branch comparisons/run.",
        "input_dim": D,
        "source_e7_s1": str(E7_S1_DIR),
        "output_dir": str(OUT_DIR),
        "notes": [
            "Feature extraction and scaler transforms are excluded.",
            "Activation/bias/dropout/packing overhead is excluded for neural models.",
            "Tree ensemble FLOPs are not meaningful; comparisons/run are reported instead.",
            "Kernel models omit implementation-specific exp/sqrt costs but report exp/sqrt call counts.",
        ],
    }
    (OUT_DIR / "logs" / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(merged[[
        "model", "family", "estimated_kflops_per_run_mean",
        "tree_comparisons_per_run_mean", "exp_or_sqrt_calls_per_run_mean",
        "inference_ms_per_run_mean", "model_size_kb_mean", "param_count_mean",
    ]].to_string(index=False))
    print(f"EXECUTION_DIR={OUT_DIR}")


if __name__ == "__main__":
    main()
