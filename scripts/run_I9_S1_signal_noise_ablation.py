#!/usr/bin/env python3
"""I9_S1: Signal-Level Noise Augmentation — 2×2 Ablation.

2×2 ablation: {sig_noise: off/on} × {feat_noise: off/on}

Signal noise (Option B):
  - 각 학습 fold에서 K=5개 noisy signal → feature matrix 사전 계산
  - 학습 중 매 epoch마다 K개 중 무작위 1개 선택
  - noise_sigma[ch] = BETA * std(channel_signal_across_training_runs)

Feature noise:
  - 기존 add_noise() 동일 방식 (per-epoch online noise)
  - sigma = noise_alpha * std(raw_mat, across training runs)

Conditions (4):
  A_NoNoise   sig=False  feat=False
  B_FeatOnly  sig=False  feat=True   ← I8_S4 재현 (검증용)
  C_SigOnly   sig=True   feat=False
  D_SigFeat   sig=True   feat=True

Models: FeatLSTM (I8-best, alpha=0.20), FeatGRU (I8-best, alpha=0.25)
Eval: 15-case LOCV, 5-seed, observed-VB RMSE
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, SENSORS, META_FEATURES,
    MASK, N_STAT, N_SENSORS, THRESH, INPUT_DIM,
    preprocess, compute_sigma, obs_mask,
    raw_to_delta_meta, add_noise, extract_features, parse_signal,
)
from _i8_hpo_runner import DeltaMetaRNNParam, _pad_seq_batch  # noqa: E402
from _artifacts import (  # noqa: E402
    collect, save_predictions, plot_case_trajectories,
    locv_metrics_from_predictions,
)

# ─── 실험 상수 ────────────────────────────────────────────────────────────────
SEEDS    = [0, 1, 2, 3, 4]
K        = 5      # 사전 계산 noisy 버전 수
BETA     = 0.25   # signal noise 스케일
PRE_SEED = 42     # 사전 계산 noise 고정 seed (학습 seed와 독립)
EPOCHS   = 200
GRAD_CLIP = 1.0

# 사용 센서: MASK=45(0b101101) → smcAC, vib_table, vib_spindle, AE_spindle
USED_SENSOR_NAMES = [s for i, s in enumerate(SENSORS) if (MASK >> i) & 1]
N_USED = len(USED_SENSOR_NAMES)  # 4

# I8 HPO-best configs
FEATLSTM_BEST: dict = {
    "hidden_size": 64, "num_layers": 4, "dropout": 0.19817977374853749,
    "head_hidden": 128, "lr": 0.003310704753633179,
    "weight_decay": 0.0005849744274292497, "noise_alpha": 0.20,
}
FEATGRU_BEST: dict = {
    "hidden_size": 128, "num_layers": 2, "dropout": 0.10250332782519057,
    "head_hidden": 32, "lr": 0.0010802651928861684,
    "weight_decay": 1.584086778692536e-05, "noise_alpha": 0.25,
}
MODEL_CFGS: dict[str, dict] = {
    "FeatLSTM": FEATLSTM_BEST,
    "FeatGRU":  FEATGRU_BEST,
}

CONDITIONS: dict[str, dict[str, bool]] = {
    "A_NoNoise":  {"sig": False, "feat": False},
    "B_FeatOnly": {"sig": False, "feat": True},
    "C_SigOnly":  {"sig": True,  "feat": False},
    "D_SigFeat":  {"sig": True,  "feat": True},
}

# ─── 데이터 로딩 (시계열 캐시 포함) ─────────────────────────────────────────

def build_raw_cases_with_ts(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> dict:
    """build_raw_cases() + ts_mat: 사용 센서 시계열 저장.

    cases[c]["ts_mat"] = list of per-run arrays, each shape [N_USED, base_len]
    나머지 키(raw, meta, vb, runs, n_runs)는 기존 동일.
    """
    sensor_idx = [
        i * N_STAT + j
        for i in range(N_SENSORS) if (MASK >> i) & 1
        for j in range(N_STAT)
    ]
    raw_cache: dict[tuple, np.ndarray] = {}
    ts_cache:  dict[tuple, np.ndarray] = {}

    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        base_len = min(len(a) for a in arrays.values())
        full = np.concatenate([extract_features(arrays[s][:base_len]) for s in SENSORS])
        raw_cache[(c, r)] = full[sensor_idx]
        ts_cache[(c, r)]  = np.stack(
            [arrays[s][:base_len] for s in USED_SENSOR_NAMES]
        ).astype(np.float32)  # [N_USED, base_len]

    cases: dict[int, dict] = {}
    for c in CASE_SCOPE:
        rows = sorted(
            [(int(row.run), float(row.VB),
              np.array([float(getattr(row, m, 0.0)) for m in META_FEATURES], np.float32))
             for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
             if (c, int(row.run)) in raw_cache],
            key=lambda x: x[0],
        )
        if not rows:
            continue
        raw_mat = np.stack([raw_cache[(c, r)] for r, _, _ in rows]).astype(np.float32)
        ts_list = [ts_cache[(c, r)] for r, _, _ in rows]
        vbs     = np.array([vb for _, vb, _ in rows], np.float32)
        metas   = np.stack([m  for _, _, m in rows])
        run_ids = np.array([r  for r, _, _ in rows], int)
        cases[c] = {
            "raw": raw_mat, "ts_mat": ts_list,
            "meta": metas, "vb": vbs, "runs": run_ids, "n_runs": len(rows),
        }
    return cases

# ─── Signal noise 유틸 ────────────────────────────────────────────────────────

def compute_signal_sigma(train_cases: dict, beta: float) -> np.ndarray:
    """채널별 signal std × beta. 학습 케이스 전체 시계열 기준."""
    chunks = []
    for info in train_cases.values():
        for ts in info["ts_mat"]:            # ts: [N_USED, base_len]
            chunks.append(ts)               # 각 run을 채널별 열로 스택
    stacked = np.concatenate(
        [t.reshape(N_USED, -1) for t in chunks], axis=1
    )  # [N_USED, N_total_samples]
    return (beta * stacked.std(axis=1)).astype(np.float32)  # [N_USED]


def precompute_signal_noisy(
    train_cases: dict, K: int, sig_sigma: np.ndarray, seed: int
) -> dict[int, list[np.ndarray]]:
    """각 학습 케이스에 대해 K개 noisy raw_mat 사전 계산.

    Returns: {case_id: list of K arrays, each [n_runs, F_RAW(=16)]}
    """
    rng = np.random.default_rng(seed)
    noisy: dict[int, list] = {}
    for c, info in train_cases.items():
        ts_list = info["ts_mat"]   # list of [N_USED, base_len]
        versions = []
        for _ in range(K):
            noisy_raw = np.empty_like(info["raw"])   # [n_runs, 16]
            for r_idx, ts in enumerate(ts_list):
                noise = rng.normal(0.0, 1.0, ts.shape).astype(np.float32)
                noisy_ts = ts + noise * sig_sigma[:, None]  # [N_USED, base_len]
                feats = np.concatenate([
                    extract_features(noisy_ts[ch]) for ch in range(N_USED)
                ])  # [16]
                noisy_raw[r_idx] = feats
            versions.append(noisy_raw)
        noisy[c] = versions
    return noisy

# ─── 학습/예측 함수 ───────────────────────────────────────────────────────────

def fit_predict_rnn_sig_noise(
    train_cases: dict,
    test_case: dict,
    cell_type: str,
    precomputed_noisy: dict | None,
    feat_sigma: np.ndarray | None,
    device: torch.device,
    seed: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    head_hidden: int,
    lr: float,
    weight_decay: float,
    epochs: int = EPOCHS,
) -> np.ndarray:
    """Signal-noise + feature-noise를 지원하는 RNN 학습/예측.

    precomputed_noisy: K개 noisy raw_mat 사전 계산 결과. None이면 원본 사용.
    feat_sigma:       feature-level noise sigma. None이면 적용 안 함.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    train_ids = list(train_cases)

    all_vb = np.concatenate([train_cases[c]["vb"] for c in train_ids])
    ymu = float(all_vb.mean())
    ysd = max(float(all_vb.std()), 1e-8)

    model = DeltaMetaRNNParam(
        INPUT_DIM, cell_type, hidden_size, num_layers, dropout, head_hidden
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        seqs = []
        for c in train_ids:
            info = train_cases[c]
            # 1) Signal noise: K개 중 무작위 1개 선택
            if precomputed_noisy is not None and c in precomputed_noisy:
                k = int(rng.integers(0, K))
                raw = precomputed_noisy[c][k]
            else:
                raw = info["raw"]
            # 2) Feature noise: 기존 방식 순차 적용
            if feat_sigma is not None:
                raw = add_noise(raw, feat_sigma, rng)
            seqs.append(raw_to_delta_meta(raw, info["meta"]))

        x, lengths = _pad_seq_batch(seqs, device)
        tgts = [
            torch.tensor((train_cases[c]["vb"] - ymu) / ysd, dtype=torch.float32)
            for c in train_ids
        ]
        y = nn.utils.rnn.pad_sequence(
            tgts, batch_first=True, padding_value=float("nan")
        ).to(device)
        mask = ~torch.isnan(y)
        opt.zero_grad()
        loss = ((model(x, lengths)[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sch.step()

    model.eval()
    test_seq = raw_to_delta_meta(test_case["raw"], test_case["meta"])
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_case["n_runs"]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)

# ─── 메인 ────────────────────────────────────────────────────────────────────

def main() -> None:
    ts_str  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I9" / "S1" / f"{ts_str}_signal_noise_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I9_S1: Signal-Level Noise Augmentation Ablation ===")
    log(f"K={K}  BETA={BETA}  epochs={EPOCHS}  seeds={SEEDS}")
    log(f"Models: {list(MODEL_CFGS)}  |  Conditions: {list(CONDITIONS)}")
    log(f"Used sensors: {USED_SENSOR_NAMES}")

    # 데이터 로딩
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)

    log("Building cases with time-series cache…")
    all_cases = build_raw_cases_with_ts(signal_df, proc_clean)
    log(f"  {len(all_cases)} cases loaded  ({sum(v['n_runs'] for v in all_cases.values())} runs)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}\n")

    pred_rows: list[dict] = []
    results:   dict[str, dict] = {}

    t_total = time_mod.time()

    for model_name, cfg in MODEL_CFGS.items():
        feat_alpha = float(cfg["noise_alpha"])
        log(f"{'='*60}")
        log(f"Model: {model_name}  (feat_alpha={feat_alpha}  h={cfg['hidden_size']}  L={cfg['num_layers']})")

        for cond_name, cond in CONDITIONS.items():
            arm_key = f"{model_name}_{cond_name}"
            log(f"\n[{arm_key}]  sig={cond['sig']}  feat={cond['feat']}")
            t0 = time_mod.time()

            seed_fold_rmses: dict[int, list[float]] = {s: [] for s in SEEDS}

            for tc in CASE_SCOPE:
                if tc not in all_cases:
                    continue
                train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}

                # Signal noise: fold당 1회 사전 계산 (모든 seed 공유)
                if cond["sig"]:
                    sig_sigma      = compute_signal_sigma(train, BETA)
                    precomputed_noisy = precompute_signal_noisy(train, K, sig_sigma, PRE_SEED)
                else:
                    precomputed_noisy = None

                # Feature noise sigma
                if cond["feat"]:
                    feat_sigma = compute_sigma(train, feat_alpha)
                else:
                    feat_sigma = None

                for seed in SEEDS:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pred = fit_predict_rnn_sig_noise(
                            train, all_cases[tc], model_name,
                            precomputed_noisy, feat_sigma, device, seed,
                            hidden_size=int(cfg["hidden_size"]),
                            num_layers=int(cfg["num_layers"]),
                            dropout=float(cfg["dropout"]),
                            head_hidden=int(cfg["head_hidden"]),
                            lr=float(cfg["lr"]),
                            weight_decay=float(cfg["weight_decay"]),
                        )

                    runs    = all_cases[tc]["runs"]
                    vb_true = all_cases[tc]["vb"]
                    omask   = obs_mask(tc, runs)
                    if omask.sum() > 0:
                        fold_rmse = float(np.sqrt(np.mean(
                            (pred[omask] - vb_true[omask]) ** 2
                        )))
                        seed_fold_rmses[seed].append(fold_rmse)
                    collect(pred_rows, arm_key, seed, tc, runs, vb_true, pred,
                            NON_OBSERVED_RUNS)

            seed_rmses = [
                float(np.mean(seed_fold_rmses[s])) if seed_fold_rmses[s] else float("nan")
                for s in SEEDS
            ]
            for s, r in zip(SEEDS, seed_rmses):
                log(f"    seed={s}  RMSE={r:.6f}")

            mean_r   = float(np.mean(seed_rmses))
            std_r    = float(np.std(seed_rmses))
            elapsed  = time_mod.time() - t0
            log(f"  → mean={mean_r:.6f}  std={std_r:.6f}  [{elapsed:.0f}s]")
            results[arm_key] = {
                "mean": mean_r, "std": std_r,
                "seed_rmses": seed_rmses,
                "condition": cond, "model": model_name,
            }

    # 산출물 저장
    metrics_dir = out_dir / "metrics"
    figures_dir = out_dir / "figures"
    logs_dir    = out_dir / "logs"
    for d in (metrics_dir, figures_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = save_predictions(pred_rows, metrics_dir)
    locv_df = locv_metrics_from_predictions(df)
    locv_df.to_csv(metrics_dir / "locv_metrics.csv", index=False)
    plot_case_trajectories(df, figures_dir, title="I9_S1: Signal Noise Ablation")

    # 요약 출력
    log("\n" + "=" * 65)
    log("=== SUMMARY ===")
    log(f"{'Arm':<32} {'mean RMSE':>10} {'std':>8}  {'Δ vs B_FeatOnly':>16}")
    log("-" * 70)
    for model_name in MODEL_CFGS:
        ref = results.get(f"{model_name}_B_FeatOnly", {}).get("mean", float("nan"))
        for cond_name in CONDITIONS:
            arm_key = f"{model_name}_{cond_name}"
            r = results.get(arm_key, {})
            mean_r = r.get("mean", float("nan"))
            std_r  = r.get("std", float("nan"))
            delta  = mean_r - ref
            log(f"  {arm_key:<30}  {mean_r:.6f}  ±{std_r:.6f}  {delta:+.6f}")
        log("")

    # 판정
    log("=== FINDING ===")
    for model_name in MODEL_CFGS:
        ref  = results.get(f"{model_name}_B_FeatOnly", {}).get("mean", float("nan"))
        c_r  = results.get(f"{model_name}_C_SigOnly",  {}).get("mean", float("nan"))
        d_r  = results.get(f"{model_name}_D_SigFeat",  {}).get("mean", float("nan"))
        sig_helps = c_r < ref or d_r < ref
        log(f"  [{model_name}] C_SigOnly {c_r:.6f} vs B_FeatOnly {ref:.6f}  → {'BETTER' if c_r < ref else 'WORSE/EQUAL'}")
        log(f"  [{model_name}] D_SigFeat {d_r:.6f} vs B_FeatOnly {ref:.6f}  → {'BETTER' if d_r < ref else 'WORSE/EQUAL'}")
        log(f"  [{model_name}] Signal noise beneficial: {'YES → S2 beta sweep 필요' if sig_helps else 'NO → feature noise 유지'}")
        log("")

    total_elapsed = time_mod.time() - t_total
    log(f"Total elapsed: {total_elapsed:.0f}s")

    summary = {
        "experiment": "I9_S1_signal_noise_ablation",
        "K": K, "beta": BETA, "pre_seed": PRE_SEED,
        "feat_alphas": {m: float(cfg["noise_alpha"]) for m, cfg in MODEL_CFGS.items()},
        "conditions": CONDITIONS,
        "results": results,
        "execution_dir": str(out_dir),
    }
    (logs_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    (logs_dir / "run_log.txt").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )
    log(f"\nResults in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
