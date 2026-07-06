#!/usr/bin/env python3
"""I4_S1: Sequence Augmentation — History Dropout (FeatLSTM).

Run-sequence 모델(FeatLSTM)의 데이터 증강. 학습 시 각 case의 full run-sequence를
매 epoch마다 무작위 부분추출(history dropout)하여 '이력 일부가 빠진' 시퀀스를 추가
샘플로 공급한다. Dropout과 유사한 동적(stochastic) 증강 — 매 epoch 새 마스크.

증강 규칙(사용자 정의):
  (1) 매 epoch마다 case별 N ~ Uniform{1..L} (L = 해당 case의 run 수)를 뽑는다.
  (2) N<L 이면 L개 run 중 N개를 **시간순서 유지하며 무작위 선택**, 나머지는 drop.
  (3) N=L 이면 run_1..run_End 전체 입력 (기존 방식과 동일).
  (4) N=All(=N=L) full 시퀀스는 매 epoch 반드시 추가로 1개 보장(해석 A).
      → HistDropout arm은 case당 매 epoch 2 샘플: [random-N drop] + [full N=L].

핵심 설계:
  - delta 기준 = case 첫 run(run_1) 고정. run을 drop해도 남은 run의 delta는 run_1
    기준 그대로 → "delta=0 인데 VB>0" 모순이 생기지 않음(정보누수 없음).
  - 타깃 = 남은 run들의 VB. 손실 = 남은 run에 대한 MSE.
  - **평가는 증강과 무관**: test case는 항상 full 시퀀스(N=all), observed-VB-only.

비교 2-arm (동일 모델/HP, LOCV-15, 5-seed):
  - Baseline   : 표준 학습. case당 매 epoch full 시퀀스 1샘플(N=all only).
  - HistDropout: 위 증강 규칙(case당 매 epoch 2샘플).

통제변수(I class): A1 LOCV-15·observed-VB / A2 보간VB·EXCLUDED / A3 4센서(AC+vT+vS+aS)
  / A5 Delta+Meta 19-dim / A6 meta{DOC,feed,material} / A8 RMSE·5seed / MSE loss 고정.
  A7(입력길이)만 증강 축으로 변동(I class 허용).

산출물: metrics/predictions.csv, metrics/locv_metrics.csv, figures/vb_trajectories.{png,svg},
        summary.json, logs/run.log
출력: experiments/executions/I4/S1/<ts>_history_dropout_aug/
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
from _artifacts import (collect, save_predictions, plot_case_trajectories,  # noqa: E402
                        locv_metrics_from_predictions)

# ─── Constants (control variables) ──────────────────────────────────────────────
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
GRU_MASK      = 45    # AC+vT+vS+aS (A3): smcDC·AE_table 제외 → 4센서, 19-dim

CELL          = "lstm"   # FeatLSTM (증강 대상)
RNN_CFG = dict(
    hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
    lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0,
)


# ─── Utils ──────────────────────────────────────────────────────────────────────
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


# ─── Per-case Delta+Meta sequence build (delta ref = case first run) ─────────────
def build_cases(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> dict[int, dict]:
    sensor_indices = mask_sensor_indices(GRU_MASK)
    raw: dict[tuple[int, int], np.ndarray] = {}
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
        raw[(c, r)] = full[sensor_indices]

    cases: dict[int, dict] = {}
    for c in CASE_SCOPE:
        rows = sorted(
            [(int(row.run), float(row.VB),
              np.array([float(getattr(row, m, 0.0)) for m in META_FEATURES]))
             for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
             if (c, int(row.run)) in raw],
            key=lambda x: x[0])
        if not rows:
            continue
        ref = raw[(c, rows[0][0])]
        feats, vbs, runs = [], [], []
        for run_id, vb, meta in rows:
            delta = raw[(c, run_id)] - ref
            delta = np.where(np.isfinite(delta), delta, 0.0)
            feats.append(np.concatenate([delta, meta]).astype(np.float32))
            vbs.append(vb); runs.append(run_id)
        cases[c] = {"feat": np.stack(feats), "vb": np.array(vbs, np.float32),
                    "runs": np.array(runs, int), "n_runs": len(runs)}
    return cases


# ─── Augmentation: per-epoch training sample generation ──────────────────────────
def build_train_samples(
    cases: dict[int, dict],
    case_ids: list[int],
    arm: str,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of (feat[L',F], vb[L']) training samples for one epoch.

    arm == 'baseline'   : case당 full 시퀀스 1샘플(N=all).
    arm == 'histdropout': case당 2샘플 = [random-N drop] + [full N=L](보장).
    """
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    for c in case_ids:
        F, V, L = cases[c]["feat"], cases[c]["vb"], cases[c]["n_runs"]
        samples.append((F, V))                          # full N=L (baseline & 보장)
        if arm == "histdropout":
            n = int(rng.integers(1, L + 1))             # N ~ Uniform{1..L}
            if n < L:
                idx = np.sort(rng.choice(L, size=n, replace=False))   # 시간순서 유지
                samples.append((F[idx], V[idx]))
            # n == L 이면 full과 동일 → 보장 샘플로 이미 커버(중복 추가 안 함)
    return samples


# ─── Model: case-level seq2seq RNN (VB per run) ──────────────────────────────────
class DeltaMetaRNN(nn.Module):
    def __init__(self, input_dim: int, cell: str = "lstm") -> None:
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        cfg = RNN_CFG
        self.rnn = rnn_cls(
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
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)               # [B, T] (padded)


def _pad_batch(feats: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(f, dtype=torch.float32) for f in feats]
    lengths = torch.tensor([len(f) for f in feats])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)
    return x.to(device), lengths


def fit_predict(
    train_cases: dict[int, dict],
    test_cases: dict[int, dict],
    input_dim: int,
    device: torch.device,
    seed: int,
    arm: str,
    epochs: int,
) -> dict[int, np.ndarray]:
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    model = DeltaMetaRNN(input_dim, CELL).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"],
                           weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # target 정규화는 train full 시퀀스 VB 기준으로 1회 고정
    all_vb = np.concatenate([info["vb"] for info in train_cases.values()])
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)
    train_ids = list(train_cases.keys())

    model.train()
    for _ in range(epochs):
        samples = build_train_samples(train_cases, train_ids, arm, rng)
        feats = [s[0] for s in samples]
        x, lengths = _pad_batch(feats, device)
        tgt = [torch.tensor((s[1] - ymu) / ysd, dtype=torch.float32) for s in samples]
        y = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=float("nan")).to(device)
        m = ~torch.isnan(y)
        opt.zero_grad()
        pred = model(x, lengths)
        loss = ((pred[m] - y[m]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()

    model.eval()
    out: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for cid, info in test_cases.items():
            x = torch.tensor(info["feat"], dtype=torch.float32).unsqueeze(0).to(device)
            lengths = torch.tensor([info["n_runs"]])
            p = model(x, lengths).squeeze(0).cpu().numpy()
            out[cid] = p * ysd + ymu
    return out


# ─── LOCV per arm/seed ────────────────────────────────────────────────────────────
def run_locv(
    cases: dict[int, dict],
    case_scope: list[int],
    input_dim: int,
    device: torch.device,
    seed: int,
    arm: str,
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
            preds = fit_predict(train, {tc: cases[tc]}, input_dim, device, seed, arm, epochs)
        runs = cases[tc]["runs"]
        collect(collector, model_name, seed, tc, runs, cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum() == 0:
            continue
        case_rmses[tc] = float(np.sqrt(mean_squared_error(
            cases[tc]["vb"][obs], preds[tc][obs])))
    return case_rmses


# ─── Main ────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="I4_S1 history-dropout augmentation (FeatLSTM)")
    ap.add_argument("--smoke", action="store_true",
                    help="fast smoke: seeds=[0], epochs=3, cases=[1,2,3,4]")
    args = ap.parse_args()

    seeds = [0] if args.smoke else SEEDS
    epochs = 3 if args.smoke else RNN_CFG["epochs"]
    case_scope = [1, 2, 3, 4] if args.smoke else CASE_SCOPE
    tag = "smoke_history_dropout_aug" if args.smoke else "history_dropout_aug"

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I4" / "S1" / f"{ts}_{tag}"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== I4_S1: Sequence Augmentation — History Dropout (FeatLSTM) ===")
    log(f"smoke={args.smoke} | seeds={seeds} epochs={epochs} cases={case_scope}")
    log(f"model=FeatLSTM {mask_label(GRU_MASK)} (mask={GRU_MASK}), Delta+Meta, MSE")

    log("Loading data...")
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                            usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(case_scope)].copy()
    signal_df = signal_df[signal_df["case"].isin(case_scope)].copy()
    proc_clean = preprocess(process_df)
    log(f"Clean runs: {len(proc_clean)}")

    cases = build_cases(signal_df, proc_clean)
    lens = {c: cases[c]["n_runs"] for c in cases}
    log(f"Cases built: {len(cases)} | run counts: {lens}")

    n_sensor = bin(GRU_MASK).count("1")
    input_dim = n_sensor * 4 + len(META_FEATURES)       # 19
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}, input_dim={input_dim}")

    arms = {"Baseline": "baseline", "HistDropout": "histdropout"}
    pred_rows: list[dict] = []
    arm_seed_rmse: dict[str, list[float]] = {a: [] for a in arms}
    t0 = time_mod.time()

    for model_name, arm in arms.items():
        log(f"\n--- arm: {model_name} ({arm}) ---")
        for seed in seeds:
            case_rmses = run_locv(cases, case_scope, input_dim, device, seed,
                                  arm, epochs, pred_rows, model_name)
            mean_rmse = float(np.mean(list(case_rmses.values()))) if case_rmses else float("nan")
            arm_seed_rmse[model_name].append(mean_rmse)
            log(f"  seed={seed}: macro-RMSE(observed)={mean_rmse:.6f}")

    # ── Artifacts ──
    df = save_predictions(pred_rows, out_dir / "metrics")
    metrics = locv_metrics_from_predictions(df)
    metrics.to_csv(out_dir / "metrics" / "locv_metrics.csv", index=False)
    log("\n=== LOCV metrics (observed-VB-only, per-case→case-mean→seed mean±std) ===")
    for _, r in metrics.iterrows():
        log(f"  {r['model']:<12} RMSE={r['rmse_mean']:.6f}±{r['rmse_std']:.6f} "
            f"R2={r['r2_mean']:.4f} MAE={r['mae_mean']:.6f} (n_seed={int(r['n_seed'])})")

    plot_case_trajectories(df, out_dir / "figures",
                           title=f"I4_S1 History-Dropout — FeatLSTM ({'smoke' if args.smoke else 'full'})",
                           models=list(arms.keys()))

    summary = {
        "experiment": "I4_S1_history_dropout_aug",
        "smoke": args.smoke,
        "model": "FeatLSTM",
        "cell": CELL,
        "sensors": mask_label(GRU_MASK),
        "input_dim": input_dim,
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
