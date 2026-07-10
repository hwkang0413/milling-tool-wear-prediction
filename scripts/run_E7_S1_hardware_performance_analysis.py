#!/usr/bin/env python3
"""E7_S1: Hardware performance analysis for feature-based models.

Measures inference latency, serialized model size, parameter count, and input feature
memory footprint under the current official 3-stat Delta+Meta protocol.

Scope:
  RI ML: Ridge, RandomForest, XGBoost, SVR, Lasso, ElasticNet, PLSR, GPR,
         ExtraTrees, GradientBoosting, KNN
  RI DL-Tab: FeatureMLP, BNN
  RS DL-Seq: FeatGRU, FeatLSTM, FeatTCN

The script uses seed=0 by default for stochastic models because the target is hardware
cost, not accuracy uncertainty. Inference timing excludes training.

Output: experiments/executions/class_E/E7/S1/<ts>_hardware_performance_feature_models/
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _extra_ml_models import (  # noqa: E402
    EXTRA_ML_MODELS, EXTRA_ML_NEEDS_SCALE, make_extra_ml_model,
)
from run_I5_S2_noise_aug_all_b1_3stat import (  # noqa: E402
    ALPHA_CONDITIONS, BNN_CFG, CASE_SCOPE, DL_SEQ_MODELS, DL_TAB_MODELS, INPUT_DIM,
    ML_MODELS, MLP_EPOCHS, MLP_LR, NON_OBSERVED_RUNS, RNN_CFG, SENSORS, TCN_CFG,
    BNNMlp, DeltaMetaRNN, FeatMLP, FeatTCN,
    build_raw_cases, make_sklearn_model, obs_mask, preprocess, raw_to_delta_meta,
    _NEEDS_SCALE,
)

ALL_MODELS = list(ML_MODELS) + list(EXTRA_ML_MODELS) + list(DL_TAB_MODELS) + list(DL_SEQ_MODELS)
RS_MODELS = {"FeatGRU", "FeatLSTM", "FeatTCN"}
RI_MODELS = set(ALL_MODELS) - RS_MODELS


def now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def serialize_size_bytes(obj) -> int:
    buf = io.BytesIO()
    pickle.dump(obj, buf, protocol=pickle.HIGHEST_PROTOCOL)
    return int(buf.tell())


def torch_checkpoint_size_bytes(model: nn.Module, **extra) -> int:
    buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict(), **extra}, buf)
    return int(buf.tell())


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def timed_call(fn: Callable[[], object], repeat: int) -> float:
    # One warmup call keeps lazy allocations out of the timed block.
    fn()
    t0 = time.perf_counter()
    for _ in range(int(repeat)):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / float(repeat)


def build_flat(cases: dict[int, dict]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for info in cases.values():
        xs.append(raw_to_delta_meta(info["raw"], info["meta"]))
        ys.append(info["vb"])
    return np.vstack(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def model_family(name: str) -> str:
    if name in RS_MODELS:
        return "RS-DLSeq"
    if name in DL_TAB_MODELS:
        return "RI-DLTab"
    if name in {"RandomForest", "XGBoost", "ExtraTrees", "GradientBoosting"}:
        return "RI-Tree"
    if name in {"SVR", "GPR", "KNN"}:
        return "RI-KernelNeighbor"
    return "RI-Linear"


def make_any_sklearn_model(name: str, seed: int):
    if name in EXTRA_ML_MODELS:
        return make_extra_ml_model(name, seed)
    return make_sklearn_model(name, seed)


def needs_scale(name: str) -> bool:
    return name in _NEEDS_SCALE or name in EXTRA_ML_NEEDS_SCALE


def measure_ml_fold(
    model_name: str,
    train_cases: dict[int, dict],
    test_case: dict,
    seed: int,
    repeat: int,
) -> dict:
    x_tr, y_tr = build_flat(train_cases)
    x_te = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    scaler = None
    if needs_scale(model_name):
        scaler = StandardScaler().fit(x_tr)
        x_tr = scaler.transform(x_tr)
        x_te = scaler.transform(x_te)
    model = make_any_sklearn_model(model_name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x_tr, y_tr)
    elapsed = timed_call(lambda: model.predict(x_te), repeat)
    artifact = {"model": model, "scaler": scaler}
    return {
        "inference_ms_total_per_case": elapsed,
        "model_size_bytes": serialize_size_bytes(artifact),
        "param_count": np.nan,
    }


def measure_feature_mlp_fold(
    train_cases: dict[int, dict],
    test_case: dict,
    device: torch.device,
    seed: int,
    repeat: int,
    epochs: int,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    scaler = StandardScaler().fit(np.vstack([raw_to_delta_meta(info["raw"], info["meta"]) for info in train_cases.values()]))
    x_tr, y_tr = build_flat(train_cases)
    x_tr_t = torch.tensor(scaler.transform(x_tr), dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).to(device)
    x_te_t = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                          dtype=torch.float32).to(device)

    model = FeatMLP(INPUT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        ((model(x_tr_t) - y_tr_t) ** 2).mean().backward()
        opt.step()
        sch.step()

    model.eval()
    def infer():
        with torch.no_grad():
            return model(x_te_t)

    elapsed = timed_call(infer, repeat)
    return {
        "inference_ms_total_per_case": elapsed,
        "model_size_bytes": torch_checkpoint_size_bytes(
            model,
            scaler_mean=scaler.mean_,
            scaler_scale=scaler.scale_,
        ),
        "param_count": count_params(model),
    }


def measure_bnn_fold(
    train_cases: dict[int, dict],
    test_case: dict,
    device: torch.device,
    seed: int,
    repeat: int,
    epochs: int,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    scaler = StandardScaler().fit(np.vstack([raw_to_delta_meta(info["raw"], info["meta"]) for info in train_cases.values()]))
    x_tr, y_tr = build_flat(train_cases)
    x_tr_t = torch.tensor(scaler.transform(x_tr), dtype=torch.float32).to(device)
    ymu, ysd = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)
    y_tr_t = torch.tensor((y_tr - ymu) / ysd, dtype=torch.float32).to(device)
    x_te_t = torch.tensor(scaler.transform(raw_to_delta_meta(test_case["raw"], test_case["meta"])),
                          dtype=torch.float32).to(device)

    model = BNNMlp(INPUT_DIM, BNN_CFG["hidden"], BNN_CFG["p"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BNN_CFG["lr"], weight_decay=BNN_CFG["wd"])
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        ((model(x_tr_t) - y_tr_t) ** 2).mean().backward()
        opt.step()

    # Match the BNN prediction path: MC dropout with dropout active.
    model.train()
    def infer():
        with torch.no_grad():
            return torch.stack([model(x_te_t) for _ in range(BNN_CFG["mc"])], 0).mean(0) * ysd + ymu

    elapsed = timed_call(infer, repeat)
    return {
        "inference_ms_total_per_case": elapsed,
        "model_size_bytes": torch_checkpoint_size_bytes(
            model,
            scaler_mean=scaler.mean_,
            scaler_scale=scaler.scale_,
            y_mean=ymu,
            y_std=ysd,
            mc_samples=BNN_CFG["mc"],
        ),
        "param_count": count_params(model),
    }


def pad_seq_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def measure_rnn_fold(
    model_name: str,
    train_cases: dict[int, dict],
    test_case: dict,
    device: torch.device,
    seed: int,
    repeat: int,
    epochs: int,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)
    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNN(INPUT_DIM, model_name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    x, lengths = pad_seq_batch(seqs, device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])

    def infer():
        with torch.no_grad():
            return model(xt, lt).squeeze(0) * ysd + ymu

    elapsed = timed_call(infer, repeat)
    return {
        "inference_ms_total_per_case": elapsed,
        "model_size_bytes": torch_checkpoint_size_bytes(model, y_mean=ymu, y_std=ysd),
        "param_count": count_params(model),
    }


def measure_tcn_fold(
    train_cases: dict[int, dict],
    test_case: dict,
    device: torch.device,
    seed: int,
    repeat: int,
    epochs: int,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_ids = list(train_cases)
    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = FeatTCN(INPUT_DIM, **TCN_CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    seqs = [raw_to_delta_meta(train_cases[c]["raw"], train_cases[c]["meta"]) for c in train_ids]
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
    tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)

    def infer():
        with torch.no_grad():
            return model(xt).squeeze(0) * ysd + ymu

    elapsed = timed_call(infer, repeat)
    return {
        "inference_ms_total_per_case": elapsed,
        "model_size_bytes": torch_checkpoint_size_bytes(model, y_mean=ymu, y_std=ysd),
        "param_count": count_params(model),
    }


def plot_bars(summary: pd.DataFrame, out_dir: Path) -> None:
    order = summary.sort_values("inference_ms_per_run_mean")["model"].tolist()
    fig, ax = plt.subplots(figsize=(10, 5))
    data = summary.set_index("model").loc[order]
    ax.bar(range(len(data)), data["inference_ms_per_run_mean"], color="#4c78a8")
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylabel("Inference time (ms/run)")
    ax.set_title("E7_S1: Inference latency per run")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "inference_ms_per_run.png", dpi=160)
    fig.savefig(out_dir / "inference_ms_per_run.svg")
    plt.close(fig)

    order = summary.sort_values("model_size_kb_mean")["model"].tolist()
    fig, ax = plt.subplots(figsize=(10, 5))
    data = summary.set_index("model").loc[order]
    ax.bar(range(len(data)), data["model_size_kb_mean"], color="#59a14f")
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylabel("Serialized model size (KB)")
    ax.set_title("E7_S1: Model size")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "model_size_kb.png", dpi=160)
    fig.savefig(out_dir / "model_size_kb.svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="E7_S1 hardware performance analysis")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeat", type=int, default=100, help="Repeated inference calls per fold")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    repeat = 5 if args.smoke else int(args.repeat)
    epochs_rnn = 3 if args.smoke else RNN_CFG["epochs"]
    epochs_mlp = 3 if args.smoke else MLP_EPOCHS
    epochs_bnn = 5 if args.smoke else BNN_CFG["epochs"]
    models = ["Ridge", "RandomForest", "XGBoost", "SVR", "Lasso", "ElasticNet", "PLSR", "GPR",
              "ExtraTrees", "GradientBoosting", "KNN", "FeatureMLP", "BNN", "FeatGRU", "FeatLSTM", "FeatTCN"]

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag = "smoke_hardware_performance_feature_models" if args.smoke else "hardware_performance_feature_models"
    out_dir = ROOT / "experiments/executions/class_E/E7/S1" / f"{ts}_{tag}"
    for sub in ("metrics", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== E7_S1: hardware performance analysis (feature-based models) ===")
    log(f"smoke={args.smoke} | repeat={repeat} | seed={args.seed} | cases={case_scope}")
    log(f"models={models}")
    log(f"note: ALPHA_CONDITIONS available but not used here: {ALPHA_CONDITIONS}; all inputs are clean baseline features")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(case_scope)].copy()
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    cases = build_raw_cases(signal_df, preprocess(process_df))
    log(f"Cases built: {len(cases)} | run counts={ {c: cases[c]['n_runs'] for c in cases} }")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    rows: list[dict] = []
    t_all = time.time()
    for model_name in models:
        log(f"\n--- {model_name} ---")
        t_model = time.time()
        for tc in case_scope:
            if tc not in cases:
                continue
            train = {c: cases[c] for c in case_scope if c != tc and c in cases}
            test_case = cases[tc]
            n_runs = int(test_case["n_runs"])
            if model_name in ML_MODELS or model_name in EXTRA_ML_MODELS:
                measured = measure_ml_fold(model_name, train, test_case, args.seed, repeat)
            elif model_name == "FeatureMLP":
                measured = measure_feature_mlp_fold(train, test_case, device, args.seed, repeat, epochs_mlp)
            elif model_name == "BNN":
                measured = measure_bnn_fold(train, test_case, device, args.seed, repeat, epochs_bnn)
            elif model_name in ("FeatGRU", "FeatLSTM"):
                measured = measure_rnn_fold(model_name, train, test_case, device, args.seed, repeat, epochs_rnn)
            elif model_name == "FeatTCN":
                measured = measure_tcn_fold(train, test_case, device, args.seed, repeat, epochs_rnn)
            else:
                raise ValueError(model_name)

            input_bytes_case = n_runs * INPUT_DIM * 4
            row = {
                "model": model_name,
                "family": model_family(model_name),
                "case": int(tc),
                "n_runs": n_runs,
                "input_dim": INPUT_DIM,
                "input_memory_bytes_per_run": INPUT_DIM * 4,
                "input_memory_bytes_per_case": input_bytes_case,
                "inference_ms_total_per_case": float(measured["inference_ms_total_per_case"]),
                "inference_ms_per_run": float(measured["inference_ms_total_per_case"]) / max(n_runs, 1),
                "model_size_bytes": int(measured["model_size_bytes"]),
                "model_size_kb": float(measured["model_size_bytes"]) / 1024.0,
                "param_count": measured["param_count"],
            }
            rows.append(row)
            log(f"case={tc:>2} runs={n_runs:>2} infer={row['inference_ms_per_run']:.4f} ms/run "
                f"size={row['model_size_kb']:.1f} KB")
        log(f"{model_name} done in {time.time() - t_model:.1f}s")

    per_case = pd.DataFrame(rows)
    per_case.to_csv(out_dir / "metrics" / "hardware_per_case.csv", index=False)

    summary = (per_case.groupby(["model", "family"], as_index=False)
               .agg(inference_ms_per_run_mean=("inference_ms_per_run", "mean"),
                    inference_ms_per_run_std=("inference_ms_per_run", "std"),
                    inference_ms_total_per_case_mean=("inference_ms_total_per_case", "mean"),
                    model_size_kb_mean=("model_size_kb", "mean"),
                    model_size_kb_std=("model_size_kb", "std"),
                    param_count_mean=("param_count", "mean"),
                    input_memory_bytes_per_run=("input_memory_bytes_per_run", "mean"),
                    input_memory_bytes_per_case_mean=("input_memory_bytes_per_case", "mean"),
                    n_case=("case", "nunique")))
    summary = summary.sort_values("inference_ms_per_run_mean").reset_index(drop=True)
    summary.to_csv(out_dir / "metrics" / "hardware_summary.csv", index=False)
    plot_bars(summary, out_dir / "figures")

    raw_signal_estimate = {
        "raw_signal_bytes_per_run_nominal_9000x4_float32": 9000 * 4 * 4,
        "feature_vector_bytes_per_run_15_float32": INPUT_DIM * 4,
        "raw_to_feature_ratio_nominal": (9000 * 4 * 4) / float(INPUT_DIM * 4),
    }
    meta = {
        "experiment": "E7_S1_hardware_performance_analysis",
        "scope": "feature-based models, clean official 3-stat Delta+Meta input",
        "smoke": args.smoke,
        "seed": args.seed,
        "repeat": repeat,
        "epochs": {"rnn_tcn": epochs_rnn, "feature_mlp": epochs_mlp, "bnn": epochs_bnn},
        "case_scope": case_scope,
        "device": str(device),
        "input_dim": INPUT_DIM,
        "raw_signal_estimate": raw_signal_estimate,
        "elapsed_sec": round(time.time() - t_all, 1),
        "timestamp": ts,
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines))

    log("\n=== Summary (sorted by ms/run) ===")
    for r in summary.itertuples(index=False):
        log(f"{r.model:<17} {r.inference_ms_per_run_mean:>8.4f} ms/run | "
            f"{r.model_size_kb_mean:>9.1f} KB | family={r.family}")
    log(f"raw signal nominal / feature vector memory ratio = {raw_signal_estimate['raw_to_feature_ratio_nominal']:.0f}x")
    log(f"Done in {meta['elapsed_sec']}s -> {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
