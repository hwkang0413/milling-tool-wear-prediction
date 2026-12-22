#!/usr/bin/env python3
"""I17_S2: 중복 제거된 34-dim feature pool로 FeatLSTM 재학습.

I17_S1에서 식별한 |r|>=0.95 중복 그룹(8개, 22 feature)에서 그룹당 대표 1개만 남겨
48-dim raw pool -> 34-dim으로 축소. 대표 선정 우선순위: rms > std > mean > absmax > ptp
> crest > spec_energy > spec_dom_power > (skew/kurtosis/spec_centroid/spec_entropy, 그룹에
없으므로 해당 없음).

아키텍처/손실/노이즈 하이퍼파라미터는 I8 HPO-best FeatLSTM 그대로 고정(hidden=64, layers=4,
dropout=0.198, head=128, lr=3.31e-3, wd=5.85e-4, noise_alpha=0.2) — **오직 입력 feature
pool만 바꿔서** 순수 feature 효과를 측정한다(아키텍처 탐색과 분리).

비교 기준:
  (a) I8 HPO-best 원본 19-dim pool(4stat x 4sensor + meta) = 0.087941 — 아키텍처/손실
      완전 동일, 가장 공정한 비교
  (b) I15_S3(IMMD+MonoReg, honest) = 0.084666 — 참고용(현 FeatLSTM 계열 최고치이나 손실
      함수가 다름, feature 효과만 보는 비교엔 부적합)

LOCV-15, 5-seed. 산출물 정책: predictions.csv + case별 vb_trajectories + inference time +
Case1 제외 성능.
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

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES,
    preprocess, obs_mask, compute_sigma, add_noise, raw_to_delta_meta,
)
from _i8_hpo_runner import DeltaMetaRNNParam, _pad_seq_batch  # noqa: E402
from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions,
    locv_metrics_excluding_case1, inference_timer,
)

S1_EXEC = ROOT / "experiments/executions/class_I/I17/S1/2026-07-01_135319_feature_pool_correlation"
SEEDS = [0, 1, 2, 3, 4]
MODEL_TYPE = "FeatLSTM"
EPOCHS = 200
GRAD_CLIP = 1.0
BASELINE_I8_19DIM = 0.08794114775427342   # I8_S4, 원본 19-dim pool, 완전 동일 아키텍처/손실
REF_I15_S3_HONEST = 0.084666               # 참고용, 손실함수 다름(IMMD+MonoReg)

BEST_PARAMS = dict(
    hidden_size=64, num_layers=4, dropout=0.19817977374853749, head_hidden=128,
    lr=0.003310704753633179, weight_decay=0.0005849744274292497, noise_alpha=0.2,
)

# 그룹당 대표 선정 우선순위(낮을수록 우선)
STAT_PRIORITY = ["rms", "std", "mean", "absmax", "ptp", "crest",
                 "spec_energy", "spec_dom_power", "skew", "kurtosis",
                 "spec_centroid", "spec_entropy"]


def pick_representatives(redundant_groups: list[list[str]]) -> tuple[list[str], list[str]]:
    """중복 그룹마다 우선순위가 가장 높은 1개만 남기고 나머지는 제거 목록에 추가."""
    removed: list[str] = []
    kept: list[str] = []
    for group in redundant_groups:
        def prio(feat: str) -> int:
            stat = feat.split("_", 1)[1]
            return STAT_PRIORITY.index(stat) if stat in STAT_PRIORITY else len(STAT_PRIORITY)
        ranked = sorted(group, key=prio)
        kept.append(ranked[0])
        removed.extend(ranked[1:])
    return kept, removed


def build_reduced_cases(feature_matrix: pd.DataFrame, pool_cols: list[str],
                        proc_clean: pd.DataFrame) -> dict[int, dict]:
    fm = feature_matrix.set_index(["case", "run"])
    cases: dict[int, dict] = {}
    for c in CASE_SCOPE:
        rows = sorted(
            [(int(row.run), float(row.VB),
              np.array([float(getattr(row, m, 0.0)) for m in META_FEATURES], np.float32))
             for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
             if (c, int(row.run)) in fm.index],
            key=lambda x: x[0])
        if not rows:
            continue
        raw_mat = np.stack([fm.loc[(c, r), pool_cols].to_numpy(dtype=np.float32) for r, _, _ in rows])
        vbs = np.array([vb for _, vb, _ in rows], np.float32)
        metas = np.stack([m for _, _, m in rows])
        run_ids = np.array([r for r, _, _ in rows], int)
        cases[c] = {"raw": raw_mat, "meta": metas, "vb": vbs, "runs": run_ids, "n_runs": len(rows)}
    return cases


def fit_predict(train_cases, test_case, input_dim, noise_alpha, device, seed, epochs=EPOCHS):
    """확장 pool은 feature 간 스케일이 극단적으로 다름(예: spec_energy~1e8 vs mean~0.1)
    — 원본 4-stat pool과 달리 정규화 없이 넣으면 큰 스케일 feature가 지배해버린다.

    순서 주의: 노이즈는 **raw 스케일에서 먼저** 주입(원본 파이프라인과 동일하게 sigma=
    alpha*std(train raw)를 각 feature 고유 변동성에 비례시킴)한 뒤, 그 결과를 train-only
    통계로 표준화한다. 표준화를 먼저 하면 noise_alpha가 "각 feature 고유 변동성의 비율"이
    아니라 "표준화된 모든 feature에 대한 균일한 절대값"이 돼버려 노이즈 주입 의미가 달라지고
    (원본 16-dim pool로 sanity check한 결과 0.088->0.103로 그 자체만으로 성능이 깎임을 확인),
    이는 새 feature 효과와 뒤섞이는 confound라 순서를 raw-noise -> standardize로 고정한다.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    pool_concat = np.concatenate([train_cases[c]["raw"] for c in train_ids], axis=0)
    pool_mu = pool_concat.mean(axis=0)
    pool_sd = np.maximum(pool_concat.std(axis=0), 1e-8)

    sigma = compute_sigma(train_cases, noise_alpha) if noise_alpha > 0 else None  # raw 스케일

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(input_dim, MODEL_TYPE, int(BEST_PARAMS["hidden_size"]),
                              int(BEST_PARAMS["num_layers"]), float(BEST_PARAMS["dropout"]),
                              int(BEST_PARAMS["head_hidden"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(BEST_PARAMS["lr"]),
                           weight_decay=float(BEST_PARAMS["weight_decay"]))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            raw = add_noise(info["raw"], sigma, rng) if sigma is not None else info["raw"]  # raw 스케일 노이즈
            raw_std = (raw - pool_mu) / pool_sd                                              # 그 후 표준화
            seqs.append(raw_to_delta_meta(raw_std, info["meta"]))
        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32) for c in train_ids]
        y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step(); sch.step()

    model.eval()
    test_std_raw = (test_case["raw"] - pool_mu) / pool_sd
    test_seq = raw_to_delta_meta(test_std_raw, test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None), xt, lt, model


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments" / "executions" / "class_I" / "I17" / "S2" / f"{ts}_reduced_pool_featlstm"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I17_S2: Reduced (deduplicated) feature pool FeatLSTM ===")

    s1_summary = json.loads((S1_EXEC / "logs" / "summary.json").read_text(encoding="utf-8"))
    redundant_groups = s1_summary["redundant_groups"]
    feature_matrix = pd.read_csv(S1_EXEC / "metrics" / "feature_matrix.csv")
    all_cols = [c for c in feature_matrix.columns if c not in ("case", "run")]

    kept_reps, removed = pick_representatives(redundant_groups)
    pool_cols = [c for c in all_cols if c not in removed]
    log(f"Original pool: {len(all_cols)}-dim. Removed {len(removed)} redundant: {sorted(removed)}")
    log(f"Reduced pool: {len(pool_cols)}-dim: {pool_cols}")
    input_dim = len(pool_cols) + len(META_FEATURES)
    log(f"input_dim = {len(pool_cols)} + {len(META_FEATURES)}(meta) = {input_dim}")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    all_cases = build_reduced_cases(feature_matrix, pool_cols, proc_clean)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    noise_alpha = float(BEST_PARAMS["noise_alpha"])
    pred_rows: list[dict] = []
    seed_rmses: list[float] = []
    t_total = time_mod.time()

    for seed in SEEDS:
        fold_rmses: list[float] = []
        for tc in CASE_SCOPE:
            if tc not in all_cases:
                continue
            train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred, _, _, _ = fit_predict(train, all_cases[tc], input_dim, noise_alpha, device, seed)

            runs = all_cases[tc]["runs"]
            collect(pred_rows, MODEL_TYPE, seed, tc, runs, all_cases[tc]["vb"], pred, NON_OBSERVED_RUNS)
            omask = obs_mask(tc, runs)
            if omask.sum() == 0:
                continue
            fold_rmses.append(float(np.sqrt(mean_squared_error(
                all_cases[tc]["vb"][omask], pred[omask]))))

        seed_rmse = float(np.mean(fold_rmses)) if fold_rmses else float("nan")
        seed_rmses.append(seed_rmse)
        log(f"  seed={seed}  RMSE={seed_rmse:.6f}")

    elapsed = time_mod.time() - t_total
    rmse_mean = float(np.mean(seed_rmses))
    rmse_std = float(np.std(seed_rmses))
    delta_i8 = rmse_mean - BASELINE_I8_19DIM
    log(f"\n[{MODEL_TYPE}+ReducedPool({input_dim}-dim)] mean={rmse_mean:.6f} std={rmse_std:.6f} "
        f"(Δ_I8_19dim={delta_i8:+.6f}) [{elapsed:.0f}s]")

    pred_df = save_predictions(pred_rows, out / "metrics")
    plot_case_trajectories(pred_df, out / "figures",
                           title=f"I17_S2: FeatLSTM Reduced Pool ({input_dim}-dim) VB Trajectory")

    metrics_all = locv_metrics_from_predictions(pred_df)
    metrics_no1 = locv_metrics_excluding_case1(pred_df)
    metrics_all.to_csv(out / "metrics" / "locv_metrics.csv", index=False)
    metrics_no1.to_csv(out / "metrics" / "locv_metrics_case1_excluded.csv", index=False)
    log(f"  Case1 제외(14-case): RMSE={metrics_no1['rmse_mean'].iloc[0]:.6f} "
        f"R2={metrics_no1['r2_mean'].iloc[0]:.3f}")

    # ── inference time (단일 fold 추론, GPU 워밍업 후 반복 측정) ─────────────────────
    tc_ref = CASE_SCOPE[0]
    train_ref = {c: all_cases[c] for c in CASE_SCOPE if c != tc_ref}
    _, xt_ref, lt_ref, model_ref = fit_predict(train_ref, all_cases[tc_ref], input_dim, noise_alpha, device, 0, epochs=20)
    model_ref.eval()
    for _ in range(3):
        with torch.no_grad():
            model_ref(xt_ref, lt_ref)
    if device.type == "cuda":
        torch.cuda.synchronize()
    timing: dict = {}
    N_REPEAT = 20
    with inference_timer(timing, "inference_time_ms_total"):
        with torch.no_grad():
            for _ in range(N_REPEAT):
                model_ref(xt_ref, lt_ref)
        if device.type == "cuda":
            torch.cuda.synchronize()
    timing["inference_time_ms_per_call"] = timing["inference_time_ms_total"] / N_REPEAT
    timing["inference_time_ms_per_run"] = timing["inference_time_ms_per_call"] / all_cases[tc_ref]["n_runs"]
    log(f"  Inference time: {timing['inference_time_ms_per_run']:.4f} ms/run "
        f"(n_runs={all_cases[tc_ref]['n_runs']}, epochs=20 proxy model)")

    summary = {
        "experiment": "I17_S2_reduced_pool_featlstm",
        "model": MODEL_TYPE, "seeds": SEEDS,
        "best_params": BEST_PARAMS,
        "original_pool_dim": len(all_cols), "reduced_pool_dim": len(pool_cols),
        "input_dim": input_dim, "removed_features": sorted(removed), "kept_pool": pool_cols,
        "baseline_i8_19dim_rmse": BASELINE_I8_19DIM, "ref_i15_s3_honest": REF_I15_S3_HONEST,
        "rmse_mean": rmse_mean, "rmse_std": rmse_std, "delta_i8_19dim": delta_i8,
        "seed_rmses": seed_rmses,
        "metrics_all_15case": metrics_all.to_dict("records")[0],
        "metrics_case1_excluded": metrics_no1.to_dict("records")[0],
        "inference_time": timing,
        "elapsed_s": elapsed, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
