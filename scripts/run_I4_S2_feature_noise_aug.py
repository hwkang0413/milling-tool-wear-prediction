#!/usr/bin/env python3
"""I4_S2: Sequence Augmentation — Feature Noise Injection (FeatLSTM).

학습 시 매 epoch마다 raw 통계 feature에 Gaussian 노이즈를 추가한 뒤 delta를 계산.
Test time은 노이즈 없음. 가장 단순하고 물리적으로 타당한 증강:
  - 센서 측정 노이즈(랜덤 오차)를 시뮬레이션
  - delta = (raw_j + ε_j) - (raw_1 + ε_1) → 기준 run도 포함하므로 현실적
  - Meta(DOC/feed/material)는 공정 파라미터 → 노이즈 없음

노이즈 수준: σ_d = α × std(feature_d over train runs)  (adaptive per-feature)
α 조건: [0.02, 0.05, 0.10] 3수준 비교
         → 약한(0.02) / 중간(0.05) / 강한(0.10)

비교 arm(동일 모델/HP, LOCV-15, 5-seed):
  - Baseline   : 표준 학습 (노이즈 없음)
  - NoiseAug_α : 각 α 수준별 노이즈 증강

통제변수(I class): A1 LOCV-15·observed-VB / A2 보간VB·EXCLUDED / A3 4센서(AC+vT+vS+aS)
  / A5 Delta+Meta 19-dim / A6 meta{DOC,feed,material} / A8 RMSE·5seed / MSE loss 고정.

산출물: metrics/predictions.csv, metrics/locv_metrics.csv, figures/vb_trajectories.{png,svg},
        summary.json, logs/run.log
출력: experiments/executions/I4/S2/<ts>_feature_noise_aug/
"""
from __future__ import annotations

import argparse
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from _artifacts import collect, save_predictions, plot_case_trajectories, locv_metrics_from_predictions  # noqa: E402

# ─── Constants ────────────────────────────────────────────────────────────────
CASE_SCOPE    = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SENSORS       = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
SENSOR_ABBR   = {"smcAC": "AC", "smcDC": "DC", "vib_table": "vT",
                 "vib_spindle": "vS", "AE_table": "aT", "AE_spindle": "aS"}
EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1, 2), (1, 3), (1, 5), (1, 16), (2, 6), (8, 4), (11, 7), (11, 14), (11, 17),
    (12, 4), (12, 10), (13, 1), (13, 2), (14, 1), (14, 5), (15, 1), (16, 1), (16, 2), (16, 4),
}
META_FEATURES = ["DOC", "feed", "material"]
SEEDS         = [0, 1, 2, 3, 4]
PCT           = 100
THRESH        = 1e6
N_SENSORS     = len(SENSORS)
GRU_MASK      = 45    # AC+vT+vS+aS: mask bit 0(AC),2(vT),3(vS),5(aS)

ALPHA_CONDITIONS = [0.02, 0.05, 0.10]   # 노이즈 수준 α

RNN_CFG = dict(
    hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
    lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0,
)


# ─── Utils ────────────────────────────────────────────────────────────────────
def parse_signal(value: object) -> np.ndarray:
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array(
        [np.mean(arr), np.sqrt(np.mean(arr ** 2)), np.std(arr), np.abs(arr).max()],
        dtype=np.float64,
    )


def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def mask_sensor_indices(mask: int) -> list[int]:
    return [i * 4 + j for i in range(N_SENSORS) if (mask >> i) & 1 for j in range(4)]


def mask_label(mask: int) -> str:
    return "+".join(SENSOR_ABBR[SENSORS[i]] for i in range(N_SENSORS) if (mask >> i) & 1)


# ─── Data build: raw feature matrix (before delta) ────────────────────────────
def build_cases_raw(
    signal_df: pd.DataFrame,
    proc_clean: pd.DataFrame,
) -> dict[int, dict]:
    """케이스별로 raw 통계 feature 행렬(delta 계산 전)과 VB·meta를 저장.

    raw_feat shape: [n_runs, n_sensor_feats]  (delta 미적용)
    meta shape:     [n_runs, len(META_FEATURES)]
    """
    sensor_indices = mask_sensor_indices(GRU_MASK)
    raw_cache: dict[tuple[int, int], np.ndarray] = {}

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
        end = max(1, int(np.ceil(base_len * PCT / 100.0)))
        full = np.concatenate([extract_features(arrays[s][:end]) for s in SENSORS])
        raw_cache[(c, r)] = full[sensor_indices]     # shape: [n_sensor_feats]

    cases: dict[int, dict] = {}
    for c in CASE_SCOPE:
        rows = sorted(
            [(int(row.run), float(row.VB),
              np.array([float(getattr(row, m, 0.0)) for m in META_FEATURES], dtype=np.float32))
             for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
             if (c, int(row.run)) in raw_cache],
            key=lambda x: x[0])
        if not rows:
            continue
        raw_mat = np.stack([raw_cache[(c, r)] for r, _, _ in rows])  # [L, F_raw]
        vbs     = np.array([vb for _, vb, _ in rows], dtype=np.float32)
        metas   = np.stack([m for _, _, m in rows])                   # [L, meta_dim]
        run_ids = np.array([r for r, _, _ in rows], dtype=int)
        cases[c] = {
            "raw": raw_mat.astype(np.float32),   # raw 통계 feature (노이즈 추가 대상)
            "meta": metas,                        # meta feature (노이즈 없음)
            "vb": vbs,
            "runs": run_ids,
            "n_runs": len(rows),
        }
    return cases


def raw_to_feat(raw_mat: np.ndarray, meta: np.ndarray) -> np.ndarray:
    """raw → delta 계산 후 meta concat. 기준 = raw_mat[0] (첫 run)."""
    delta = raw_mat - raw_mat[0]                     # [L, F_raw], 첫 run 기준 차분
    delta = np.where(np.isfinite(delta), delta, 0.0)
    return np.concatenate([delta, meta], axis=1).astype(np.float32)  # [L, 19]


# ─── Noise injection ──────────────────────────────────────────────────────────
def compute_noise_sigma(
    cases: dict[int, dict],
    train_ids: list[int],
    alpha: float,
) -> np.ndarray:
    """Train 케이스의 raw feature std를 기준으로 σ = α × std 산출."""
    all_raw = np.concatenate([cases[c]["raw"] for c in train_ids], axis=0)
    sigma = alpha * np.std(all_raw, axis=0, ddof=1)
    sigma = np.maximum(sigma, 1e-8)   # zero-std 방지
    return sigma.astype(np.float32)


def add_noise(raw_mat: np.ndarray, sigma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """각 run × feature에 독립 Gaussian 노이즈 추가. r1 포함."""
    noise = rng.normal(0.0, 1.0, size=raw_mat.shape).astype(np.float32)
    return raw_mat + noise * sigma[np.newaxis, :]


# ─── Model ────────────────────────────────────────────────────────────────────
class DeltaMetaLSTM(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        cfg = RNN_CFG
        self.lstm = nn.LSTM(
            input_dim, cfg["hidden_size"], cfg["num_layers"],
            batch_first=True,
            dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(cfg["hidden_size"], cfg["head_hidden"]),
            nn.ReLU(),
            nn.Linear(cfg["head_hidden"], 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)   # [B, T_max]


def _pad_batch(feats: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(f, dtype=torch.float32) for f in feats]
    lengths = torch.tensor([len(f) for f in feats])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


# ─── Train / predict ──────────────────────────────────────────────────────────
def fit_predict(
    train_cases: dict[int, dict],
    test_cases: dict[int, dict],
    input_dim: int,
    device: torch.device,
    seed: int,
    alpha: float | None,   # None → baseline (no noise)
    epochs: int,
) -> dict[int, np.ndarray]:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    train_ids = list(train_cases.keys())
    sigma = compute_noise_sigma(train_cases, train_ids, alpha) if alpha is not None else None

    all_vb = np.concatenate([info["vb"] for info in train_cases.values()])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = DeltaMetaLSTM(input_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        # 매 epoch: raw에 노이즈 추가 후 delta 계산 (baseline은 그대로 delta)
        feats = []
        for c in train_ids:
            raw = train_cases[c]["raw"]
            if sigma is not None:
                raw = add_noise(raw, sigma, rng)   # 노이즈는 r1 포함 모든 run에 추가
            feats.append(raw_to_feat(raw, train_cases[c]["meta"]))

        x, lengths = _pad_batch(feats, device)
        tgt = [torch.tensor((info["vb"] - ymu) / ysd, dtype=torch.float32)
               for info in train_cases.values()]
        y = nn.utils.rnn.pad_sequence(tgt, batch_first=True,
                                      padding_value=float("nan")).to(device)
        mask = ~torch.isnan(y)

        opt.zero_grad()
        pred = model(x, lengths)
        loss = ((pred[mask] - y[mask]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    # Test: 노이즈 없이 clean delta feature로 예측
    model.eval()
    out: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for cid, info in test_cases.items():
            feat = raw_to_feat(info["raw"], info["meta"])
            x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)
            lengths = torch.tensor([info["n_runs"]])
            p = model(x, lengths).squeeze(0).cpu().numpy()
            out[cid] = p * ysd + ymu
    return out


# ─── LOCV ─────────────────────────────────────────────────────────────────────
def run_locv(
    cases: dict[int, dict],
    case_scope: list[int],
    input_dim: int,
    device: torch.device,
    seed: int,
    alpha: float | None,
    epochs: int,
    collector: list[dict],
    model_name: str,
) -> dict[int, float]:
    case_rmses: dict[int, float] = {}
    for tc in case_scope:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in case_scope if c != tc and c in cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict(train, {tc: cases[tc]}, input_dim, device,
                                seed, alpha, epochs)
        runs = cases[tc]["runs"]
        collect(collector, model_name, seed, tc, runs,
                cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
        case_rmses[tc] = float(np.sqrt(mean_squared_error(
            cases[tc]["vb"][obs], preds[tc][obs])))
    return case_rmses


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="I4_S2 feature noise augmentation (FeatLSTM)")
    ap.add_argument("--smoke", action="store_true",
                    help="fast smoke: seeds=[0], epochs=3, cases=[1,2,3,4], alpha=[0.05]")
    args = ap.parse_args()

    seeds       = [0] if args.smoke else SEEDS
    epochs      = 3   if args.smoke else RNN_CFG["epochs"]
    case_scope  = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    alphas      = [0.05] if args.smoke else ALPHA_CONDITIONS
    tag         = "smoke_feature_noise_aug" if args.smoke else "feature_noise_aug"

    ts      = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I4" / "S2" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I4_S2: Sequence Augmentation — Feature Noise Injection (FeatLSTM) ===")
    log(f"smoke={args.smoke} | seeds={seeds} epochs={epochs} cases={case_scope}")
    log(f"model=FeatLSTM {mask_label(GRU_MASK)} (mask={GRU_MASK}), Delta+Meta 19-dim, MSE")
    log(f"alpha conditions: {alphas}")

    log("Loading data...")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    signal_df  = signal_df[signal_df["case"].isin(case_scope)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)}")

    cases = build_cases_raw(signal_df, proc_clean)
    lens  = {c: cases[c]["n_runs"] for c in cases}
    log(f"Cases built: {len(cases)} | run counts: {lens}")

    n_sensor_feats = bin(GRU_MASK).count("1") * 4
    input_dim = n_sensor_feats + len(META_FEATURES)   # 16+3=19
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}, input_dim={input_dim}")
    log(f"raw feature dim (noise target): {n_sensor_feats}")

    # arm 정의: Baseline + 각 alpha
    arms: dict[str, float | None] = {"Baseline": None}
    for a in alphas:
        arms[f"NoiseAug_a{int(a*100):02d}"] = a

    pred_rows: list[dict] = []
    t0 = time_mod.time()

    for model_name, alpha in arms.items():
        log(f"\n--- arm: {model_name} (alpha={alpha}) ---")
        for seed in seeds:
            case_rmses = run_locv(cases, case_scope, input_dim, device,
                                  seed, alpha, epochs, pred_rows, model_name)
            mean_rmse = float(np.mean(list(case_rmses.values()))) if case_rmses else float("nan")
            log(f"  seed={seed}: macro-RMSE(observed)={mean_rmse:.6f}")

    df      = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)

    log("\n=== LOCV metrics (observed-VB-only, per-case→case-mean→seed mean±std) ===")
    for _, r in metrics.iterrows():
        log(f"  {r['model']:<22} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f} "
            f"R2={r['r2_mean']:.4f} MAE={r['mae_mean']:.6f}")

    plot_case_trajectories(
        df, out_dir / "figures",
        title=f"I4_S2 Feature Noise Aug — FeatLSTM ({'smoke' if args.smoke else 'full'})",
        models=list(arms.keys()))

    summary = {
        "experiment": "I4_S2_feature_noise_aug",
        "smoke": args.smoke,
        "model": "FeatLSTM",
        "sensors": mask_label(GRU_MASK),
        "input_dim": input_dim,
        "noise_target": "raw_features (before delta)",
        "alpha_conditions": alphas,
        "seeds": seeds,
        "epochs": epochs,
        "case_scope": case_scope,
        "arms": list(arms.keys()),
        "metrics": metrics.to_dict(orient="records"),
        "elapsed_sec": round(time_mod.time() - t0, 1),
        "timestamp": ts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "logs" / "run.log").write_text("\n".join(log_lines))
    log(f"\nDone in {summary['elapsed_sec']}s → {out_dir}")


if __name__ == "__main__":
    main()
