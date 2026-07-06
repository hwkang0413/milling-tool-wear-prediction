#!/usr/bin/env python3
"""B4_S2: Shuffled-Sequence Ablation, extended to the representation axis.

B4_S1(=구 B2_S1) 질문 "GRU가 feature-vector 순서 정보를 쓰는가"를 확장: hand-crafted
Delta+Meta representation뿐 아니라 raw-signal 학습 representation(TCN encoder)에서도
run-sequence 모델이 순서 정보를 쓰는지 확인한다. 2x2 grid(representation x seq-head)
전체를 커버:

    Feat* (hand-crafted Delta+Meta 19-dim) : FeatGRU, FeatLSTM, FeatTCN
    Repr* (raw 4-sensor -> TCN encoder)     : ReprGRU, ReprLSTM, ReprTCN

ReprGRU/ReprLSTM은 B1_S7에서 이미 구현·실행됨(milling_experiment_framework.models.dl.
repr_gru_regressor.ReprGRU, cell_type="gru"/"lstm"). **ReprTCN은 신규 구현**
(milling_experiment_framework/models/dl/repr_tcn_regressor.py) — 동일 TCN encoder +
FeatTCN과 같은 run-axis TCNBlock 시퀀스 헤드 조합, 기존에 없던 조합이었음.

통제 변수: 새 공식 Baseline Protocol(2026-07-02, B1_S7 기준) 그대로 — mask=45(AC+vT+vS+
aS), MSE, LOCV-15 observed-VB-only, EXTRAPOLATED_RUNS(Case7 Run8=0.477404) 포함, 5-seed.
Shuffle 방식은 B4_S1과 동일: case별 run 순서를 무작위 permutation하되 (입력, 라벨, run_id)
를 함께 이동시켜 개별 대응은 보존하고 시간적 위치 정보만 파괴한다.

통계 검정(paired Wilcoxon 등)은 이번 실행에서 보류 — 사용자 지시(2026-07-03)로 추후 별도
진행. 이번엔 B4_S1과 동일한 ">2σ" 어림 판정만 기록한다.

Output: experiments/executions/class_B/B4/S2/{timestamp}_shuffled_ablation_repr/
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
import torch.nn as nn
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import collect, locv_metrics_from_predictions, plot_case_trajectories, save_predictions  # noqa: E402
from milling_experiment_framework.models.dl.tcn_encoder import TCNEncoder  # noqa: E402
from milling_experiment_framework.models.dl.repr_tcn_regressor import ReprTCN  # noqa: E402
from run_B1_S7_all16_official_baseline import (  # noqa: E402
    CASE_SCOPE, SENSORS, EXCLUDED_RUNS, EXTRAPOLATED_RUNS, NON_OBSERVED_RUNS,
    META_FEATURES, MASK, INPUT_DIM, N_CHANNELS_4, RNN_CFG as _RNN_CFG_SHARED,
    TCN_FEAT_CFG, TCN_REPR_CFG,
    preprocess, build_raw_cache, build_delta_meta, build_signal_cache,
    channel_stats, assemble, obs_mask, fit_predict_rnn, fit_predict_feattcn,
    run_repr_locv_seed,
)

# ─── Local mutable copy (smoke mode reduces epochs without touching the imported dict) ──
RNN_CFG = dict(_RNN_CFG_SHARED)
SEEDS = [0, 1, 2, 3, 4]

FEAT_MODELS = ["FeatGRU", "FeatLSTM", "FeatTCN"]
REPR_MODELS = ["ReprGRU", "ReprLSTM", "ReprTCN"]
ALL_MODELS = FEAT_MODELS + REPR_MODELS
CONDITIONS = ["ordered", "shuffled"]


# ─── Shuffle utilities (mirrors B4_S1 shuffle_sequences, both data pipelines) ────────────
def shuffle_delta_cases(cases: dict, rng: np.random.Generator) -> dict:
    out = {}
    for cid, info in cases.items():
        n = info["n_runs"]
        perm = rng.permutation(n)
        out[cid] = {"seq": info["seq"][perm], "vb": info["vb"][perm],
                    "runs": info["runs"][perm], "n_runs": n}
    return out


def shuffle_signal_cases(cases: dict, rng: np.random.Generator) -> dict:
    out = {}
    for cid, info in cases.items():
        n = info["n_runs"]
        perm = rng.permutation(n)
        out[cid] = {
            "signals": [info["signals"][i] for i in perm],
            "runs": info["runs"][perm],
            "vb": info["vb"][perm],
            "meta": info["meta"][perm],
            "n_runs": n,
        }
    return out


# ─── Feat axis: run_delta_seq_locv wraps fit_predict_rnn / fit_predict_feattcn ───────────
# (B1_S7's run_rnn_locv_seed/run_feattcn_locv_seed hardcode the collected model name to
#  cell_type/"FeatTCN", which collides with our need for "<Model>_ordered"/"_shuffled"
#  names — so we call the lower-level fit_predict_* functions directly here instead.)
def run_delta_seq_locv(all_cases, input_dim, head_type, condition_name, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in all_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if head_type in ("FeatGRU", "FeatLSTM"):
                train = {c: all_cases[c] for c in train_ids}
                preds = fit_predict_rnn(train, {tc: all_cases[tc]}, input_dim, head_type, device, seed)[tc]
            else:  # FeatTCN
                preds = fit_predict_feattcn(all_cases, train_ids, tc, device, seed)
        runs, vb = all_cases[tc]["runs"], all_cases[tc]["vb"]
        collect(collector, condition_name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Repr axis: ReprTCN fit/LOCV (new — mirrors B1_S7's fit_predict_repr/run_repr_locv_seed) ──
def fit_predict_repr_tcn(cases, train_ids, test_id, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    mean, std = channel_stats(cases, train_ids)
    x_tr, rlen_tr, slen_tr, meta_tr, vb_tr, _ = assemble(cases, train_ids, mean, std, device)
    ymu, ysd = float(vb_tr.mean()), max(float(vb_tr.std()), 1e-8)
    smax = int(slen_tr.max())
    y_pad = np.full((len(train_ids), smax), np.nan, dtype=np.float32)
    pos = 0
    for b, n in enumerate(slen_tr.tolist()):
        y_pad[b, :n] = (vb_tr[pos:pos + n] - ymu) / ysd
        pos += n
    y_pad_t = torch.from_numpy(y_pad).to(device)
    mask_tr = ~torch.isnan(y_pad_t)

    encoder = TCNEncoder(input_channels=N_CHANNELS_4, **TCN_REPR_CFG)
    model = ReprTCN(encoder, channels=TCN_FEAT_CFG["channels"], kernel_size=TCN_FEAT_CFG["kernel_size"],
                     dropout=TCN_FEAT_CFG["dropout"], meta_dim=len(META_FEATURES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    model.train()
    for _ in range(RNN_CFG["epochs"]):
        opt.zero_grad()
        pred = model(x_tr, rlen_tr, slen_tr, meta_tr)
        loss = ((pred[mask_tr] - y_pad_t[mask_tr]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step()
        sched.step()
    model.eval()
    x_te, rlen_te, slen_te, meta_te, _, _ = assemble(cases, [test_id], mean, std, device)
    with torch.no_grad():
        pred = model(x_te, rlen_te, slen_te, meta_te).squeeze(0).cpu().numpy()
    n = cases[test_id]["n_runs"]
    return pred[:n] * ysd + ymu


def run_repr_tcn_locv_seed(sig_cases, model_name, device, seed, collector):
    rmses = []
    for tc in CASE_SCOPE:
        if tc not in sig_cases:
            continue
        train_ids = [c for c in CASE_SCOPE if c != tc and c in sig_cases]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_repr_tcn(sig_cases, train_ids, tc, device, seed)
        runs, vb = sig_cases[tc]["runs"], sig_cases[tc]["vb"]
        collect(collector, model_name, seed, tc, runs, vb, preds, NON_OBSERVED_RUNS)
        obs = obs_mask(tc, runs)
        if obs.sum():
            rmses.append(float(np.sqrt(mean_squared_error(vb[obs], preds[obs]))))
    return float(np.mean(rmses)) if rmses else float("nan")


# ─── Plot: ordered vs shuffled grouped bars (6 models) ───────────────────────────────────
def plot_ordered_vs_shuffled(results, out_dir):
    x = np.arange(len(ALL_MODELS))
    w = 0.35
    ord_means = [results[f"{m}_ordered"]["mean"] for m in ALL_MODELS]
    ord_stds = [results[f"{m}_ordered"]["std"] for m in ALL_MODELS]
    shuf_means = [results[f"{m}_shuffled"]["mean"] for m in ALL_MODELS]
    shuf_stds = [results[f"{m}_shuffled"]["std"] for m in ALL_MODELS]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w / 2, ord_means, w, yerr=ord_stds, capsize=3, label="Ordered", color="steelblue", alpha=0.9)
    ax.bar(x + w / 2, shuf_means, w, yerr=shuf_stds, capsize=3, label="Shuffled", color="tomato", alpha=0.9)
    for xi, (om, sm) in enumerate(zip(ord_means, shuf_means)):
        delta_pct = (sm - om) / om * 100.0 if om else float("nan")
        ax.text(xi, max(om, sm) + max(ord_stds + shuf_stds) + 0.004, f"{delta_pct:+.1f}%",
                ha="center", fontsize=8)
    ax.axvline(2.5, color="gray", linestyle=":", linewidth=1)
    ax.text(1.0, ax.get_ylim()[1] * 0.97, "Feat (hand-crafted)", ha="center", fontsize=9, style="italic")
    ax.text(4.0, ax.get_ylim()[1] * 0.97, "Repr (learned)", ha="center", fontsize=9, style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_MODELS, rotation=20)
    ax.set_ylabel("Observed-VB RMSE")
    ax.set_title("B4_S2: Ordered vs Shuffled — Feature-vector vs Representation axis")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ordered_vs_shuffled_bars.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / "ordered_vs_shuffled_bars.svg", bbox_inches="tight")
    plt.close(fig)


# ─── Main ─────────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        SEEDS[:] = [0]
        RNN_CFG["epochs"] = 3

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    _suffix = "_smoke" if args.smoke else ""
    out_dir = ROOT / "experiments" / "executions" / "class_B" / "B4" / "S2" / f"{ts}_shuffled_ablation_repr{_suffix}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== B4_S2: Shuffled-Sequence Ablation — Feat vs Repr axis (6 models) ===")
    log(f"Models={ALL_MODELS}  Conditions={CONDITIONS}  Seeds={SEEDS}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)} (includes extrapolated Case7 Run8)")

    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)
    all_cases_ordered = build_delta_meta(raw_cache, first_run, proc_clean)
    sig_cases_ordered = build_signal_cache(signal_df, proc_clean)
    log(f"Cases built: delta={len(all_cases_ordered)}  signal={len(sig_cases_ordered)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    log("Precomputing per-seed shuffled case orderings (shared across all 6 models per seed)...")
    shuffled_delta_by_seed = {s: shuffle_delta_cases(all_cases_ordered, np.random.default_rng(s)) for s in SEEDS}
    shuffled_signal_by_seed = {s: shuffle_signal_cases(sig_cases_ordered, np.random.default_rng(s)) for s in SEEDS}

    results: dict[str, dict] = {}
    pred_rows: list[dict] = []
    t_total = time_mod.time()

    for model in ALL_MODELS:
        for condition in CONDITIONS:
            name = f"{model}_{condition}"
            t0 = time_mod.time()
            seed_rmses = []
            for seed in SEEDS:
                if model in FEAT_MODELS:
                    cases = all_cases_ordered if condition == "ordered" else shuffled_delta_by_seed[seed]
                    rmse = run_delta_seq_locv(cases, INPUT_DIM, model, name, device, seed, pred_rows)
                else:
                    sig = sig_cases_ordered if condition == "ordered" else shuffled_signal_by_seed[seed]
                    if model == "ReprGRU":
                        rmse = run_repr_locv_seed(sig, "tcn", "gru", name, device, seed, pred_rows)
                    elif model == "ReprLSTM":
                        rmse = run_repr_locv_seed(sig, "tcn", "lstm", name, device, seed, pred_rows)
                    else:  # ReprTCN
                        rmse = run_repr_tcn_locv_seed(sig, name, device, seed, pred_rows)
                seed_rmses.append(rmse)
            mean_, std_ = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
            results[name] = {"mean": mean_, "std": std_, "seed_rmses": seed_rmses}
            log(f"  {name:<22} mean={mean_:.6f}  std={std_:.6f}  [{time_mod.time()-t0:.0f}s]")

            # Incremental checkpoint (lesson from B1_S7): re-write after every model/condition.
            pd.DataFrame([{"model": m, "mean": r["mean"], "std": r["std"]}
                          for m, r in results.items()]).to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
            save_predictions(pred_rows, out_dir / "metrics")

    # ── Delta analysis ────────────────────────────────────────────────────────────────────
    log("\n=== Δ (shuffled - ordered) per model ===")
    delta_rows = []
    for m in ALL_MODELS:
        o, s = results[f"{m}_ordered"], results[f"{m}_shuffled"]
        delta_abs = s["mean"] - o["mean"]
        delta_rel = delta_abs / o["mean"] * 100.0 if o["mean"] else float("nan")
        verdict = ("CONFIRMED (order used)" if delta_abs > 2 * o["std"]
                    else "weak/inconclusive" if delta_abs > 0 else "no effect")
        log(f"  {m:<10} ordered={o['mean']:.6f}  shuffled={s['mean']:.6f}  "
            f"Δ={delta_abs:+.6f} ({delta_rel:+.1f}%)  [{verdict}]")
        delta_rows.append({"model": m, "ordered_mean": o["mean"], "ordered_std": o["std"],
                            "shuffled_mean": s["mean"], "shuffled_std": s["std"],
                            "delta_abs": delta_abs, "delta_rel_pct": delta_rel, "verdict": verdict})
    pd.DataFrame(delta_rows).to_csv(out_dir / "metrics" / "delta_summary.csv", index=False)

    # ── Save final CSVs ───────────────────────────────────────────────────────────────────
    seed_rows = [{"model": m, "seed_idx": i, "rmse": v}
                 for m, r in results.items() for i, v in enumerate(r["seed_rmses"])]
    pd.DataFrame(seed_rows).to_csv(out_dir / "metrics" / "seed_detail.csv", index=False)

    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    metric_df = locv_metrics_from_predictions(pred_df)
    metric_df.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    # ── Figures ───────────────────────────────────────────────────────────────────────────
    figures_dir = out_dir / "figures"
    plot_ordered_vs_shuffled(results, figures_dir)

    for m in ALL_MODELS:
        plot_case_trajectories(pred_df, figures_dir, title=f"B4_S2: {m} — Ordered vs Shuffled",
                                models=[f"{m}_ordered", f"{m}_shuffled"],
                                filename=f"trajectory_{m.lower()}")
    plot_case_trajectories(pred_df, figures_dir, title="B4_S2: Feat-family Trajectory Overlay (ordered)",
                            models=[f"{m}_ordered" for m in FEAT_MODELS],
                            filename="trajectory_feat_family_overlay")
    plot_case_trajectories(pred_df, figures_dir, title="B4_S2: Repr-family Trajectory Overlay (ordered)",
                            models=[f"{m}_ordered" for m in REPR_MODELS],
                            filename="trajectory_repr_family_overlay")
    plot_case_trajectories(pred_df, figures_dir, title="B4_S2: All Models Trajectory Overlay (ordered)",
                            models=[f"{m}_ordered" for m in ALL_MODELS],
                            filename="trajectory_all_overlay")
    log(f"Saved predictions.csv ({len(pred_df)} rows) + 9 trajectory figures + ordered_vs_shuffled_bars")

    # ── Summary ───────────────────────────────────────────────────────────────────────────
    summary = {
        "experiment": "B4_S2_shuffled_ablation_repr",
        "models": ALL_MODELS, "conditions": CONDITIONS, "seeds": SEEDS,
        "mask": MASK, "extrapolated_runs": {"7_8": 0.477404},
        "results": results, "delta": delta_rows,
        "execution_dir": str(out_dir),
        "total_elapsed_s": time_mod.time() - t_total,
        "note": "Statistical test (paired Wilcoxon over 15 cases) deferred per user "
                "instruction 2026-07-03 — only the B4_S1-style >2*ordered_std heuristic "
                "is reported here. ReprTCN is a new model (repr_tcn_regressor.ReprTCN): "
                "TCN encoder (shared with ReprGRU/ReprLSTM) + run-axis TCNBlock seq head "
                "(shared config with FeatTCN).",
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nDone. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
