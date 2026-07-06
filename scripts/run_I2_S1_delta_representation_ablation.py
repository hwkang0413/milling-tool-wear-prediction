#!/usr/bin/env python3
"""I2_S1: Delta Representation Ablation — delta 정의 개선 (#1 rel, #2 robust-ref)

I1에서 Delta+Meta가 best임을 확인 → delta '정의' 자체를 개선해 0.091 벽 돌파 시도.
LOCV 일반화(절대 단위 → scale-invariant)와 Case 12 baseline 편이(E4)를 동시 타격.

Delta 변형 (2×2):
  baseline    : x(t) − x(ref1)                       (현행, ref1=첫 run)
  rel         : (x(t) − x(ref1)) / (|x(ref1)| + ε)   #1 스케일 정규화
  robust      : x(t) − median(초기 2 run)             #2 robust baseline
  rel_robust  : (x(t) − ref_rob) / (|ref_rob| + ε)    #1 ∘ #2

모델: FeatGRU/FeatLSTM(5-seed) + XGBoost(run-independent, 1-seed) — delta 개선이
모델 불문인지 확인. I class: 손실 MSE·A1·A2·A8 고정, feature(A5) 변동.
공통: 센서 AC+vT+vS+aS(mask=45), Delta+Meta 19-dim, Full, LOCV-15 observed-VB.

Output: experiments/executions/I2/S1/{timestamp}_delta_representation_ablation/
"""
from __future__ import annotations

import json
import sys
import time as time_mod
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _artifacts import collect, save_predictions, plot_case_trajectories  # noqa: E402

# ─── Constants (B1과 동일 통제) ────────────────────────────────────────────────
CASE_SCOPE    = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SENSORS       = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
SENSOR_ABBR   = {"smcAC": "AC", "smcDC": "DC", "vib_table": "vT",
                 "vib_spindle": "vS", "AE_table": "aT", "AE_spindle": "aS"}
EXCLUDED_RUNS = {(2, 1), (12, 1)}
NON_OBSERVED_RUNS = {
    (1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
    (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4),
}
META_FEATURES = ["DOC", "feed", "material"]
SEEDS         = [0, 1, 2, 3, 4]
THRESH        = 1e6
N_SENSORS     = len(SENSORS)
MASK          = 45    # AC+vT+vS+aS (Control Variable A3)
EPS           = 1e-8
ROBUST_K      = 2     # robust baseline: 초기 K run median
SEQ_MODELS    = ["FeatGRU", "FeatLSTM"]
VARIANTS      = ["baseline", "rel", "robust", "rel_robust"]

RNN_CFG = dict(hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
               lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0)
XGB_CFG = dict(learning_rate=0.03, n_estimators=600, max_depth=3, min_child_weight=8,
               subsample=0.8, colsample_bytree=0.9, gamma=0.0, reg_alpha=0.0,
               reg_lambda=1.0, n_jobs=4)


# ─── Utils ────────────────────────────────────────────────────────────────────
def parse_signal(v):
    arr = np.fromstring(str(v).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([np.mean(arr), np.sqrt(np.mean(arr ** 2)), np.std(arr), np.abs(arr).max()])


def preprocess(process):
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    m = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~m].reset_index(drop=True)


def mask_sensor_indices(mask):
    return [i * 4 + j for i in range(N_SENSORS) if (mask >> i) & 1 for j in range(4)]


def build_raw_cache(signal_df, proc_clean):
    sidx = mask_sensor_indices(MASK)
    cache = {}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        s0 = sr.iloc[0]
        arrays = {s: parse_signal(s0[s]) for s in SENSORS}
        if any(np.abs(a).max() > THRESH for a in arrays.values()):
            continue
        blen = min(len(a) for a in arrays.values())
        full = np.concatenate([extract_features(arrays[s][:blen]) for s in SENSORS])
        cache[(c, r)] = full[sidx]   # masked raw 4-stat (16-dim)
    return cache


def build_cases(raw_cache, proc_clean, variant):
    """variant별 (case → {runs, seq[delta+meta], vb}) 생성."""
    rows_by_case = {c: [] for c in CASE_SCOPE}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        if (c, r) in raw_cache:
            rows_by_case[c].append((r, raw_cache[(c, r)], float(row.VB),
                                    np.array([float(getattr(row, mf, 0.0)) for mf in META_FEATURES])))
    cases = {}
    for c, rows in rows_by_case.items():
        if not rows:
            continue
        rows.sort(key=lambda x: x[0])
        raws = np.stack([x[1] for x in rows])              # (n, 16)
        ref1 = raws[0]
        ref_rob = np.median(raws[:min(ROBUST_K, len(raws))], axis=0)
        feats = []
        for i in range(len(rows)):
            if variant == "baseline":
                d = raws[i] - ref1
            elif variant == "rel":
                d = (raws[i] - ref1) / (np.abs(ref1) + EPS)
            elif variant == "robust":
                d = raws[i] - ref_rob
            else:  # rel_robust
                d = (raws[i] - ref_rob) / (np.abs(ref_rob) + EPS)
            feats.append(np.concatenate([d, rows[i][3]]).astype(np.float32))
        cases[c] = {
            "runs": np.array([x[0] for x in rows], dtype=int),
            "seq": np.stack(feats),
            "vb": np.array([x[2] for x in rows], dtype=np.float32),
            "n_runs": len(rows),
        }
    return cases


def cases_to_flat(cases):
    rows = []
    for c, info in cases.items():
        for i in range(info["n_runs"]):
            rec = {"case_id": c, "run": int(info["runs"][i]), "VB": float(info["vb"][i])}
            for k, v in enumerate(info["seq"][i]):
                rec[f"f{k}"] = float(v)
            rows.append(rec)
    return pd.DataFrame(rows)


# ─── Sequence model ───────────────────────────────────────────────────────────
class DeltaMetaRNN(nn.Module):
    def __init__(self, input_dim, cell_type):
        super().__init__()
        cfg = RNN_CFG
        rnn = nn.GRU if cell_type == "FeatGRU" else nn.LSTM
        self.rnn = rnn(input_dim, cfg["hidden_size"], cfg["num_layers"], batch_first=True,
                       dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(cfg["hidden_size"], cfg["head_hidden"]),
                                  nn.ReLU(), nn.Linear(cfg["head_hidden"], 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


def fit_predict_rnn(train_cases, test_cases, input_dim, cell_type, device, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = DeltaMetaRNN(input_dim, cell_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RNN_CFG["lr"], weight_decay=RNN_CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RNN_CFG["epochs"])
    seqs = [info["seq"] for info in train_cases.values()]
    vbs  = [info["vb"] for info in train_cases.values()]
    allvb = np.concatenate(vbs); ymean = float(allvb.mean()); ystd = max(float(allvb.std()), 1e-8)
    tens = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    xtr = nn.utils.rnn.pad_sequence(tens, batch_first=True).to(device)
    tgt = [torch.tensor((t - ymean) / ystd, dtype=torch.float32) for t in vbs]
    ytr = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=float("nan")).to(device)
    mtr = ~torch.isnan(ytr)
    model.train()
    for _ in range(RNN_CFG["epochs"]):
        opt.zero_grad()
        pred = model(xtr, lengths)
        loss = ((pred[mtr] - ytr[mtr]) ** 2).mean()   # MSE
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), RNN_CFG["grad_clip"])
        opt.step(); sch.step()
    model.eval()
    with torch.no_grad():
        return {cid: (model(torch.tensor(info["seq"], dtype=torch.float32).unsqueeze(0).to(device),
                            torch.tensor([info["n_runs"]])).squeeze(0).cpu().numpy() * ystd + ymean)
                for cid, info in test_cases.items()}


def run_rnn_locv(cases, input_dim, cell_type, device, seed, collector, model_name):
    case_rmse = {}
    for tc in CASE_SCOPE:
        if tc not in cases:
            continue
        train = {c: cases[c] for c in CASE_SCOPE if c != tc and c in cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict_rnn(train, {tc: cases[tc]}, input_dim, cell_type, device, seed)
        runs = cases[tc]["runs"]
        collect(collector, model_name, seed, tc, runs, cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum():
            case_rmse[tc] = float(np.sqrt(mean_squared_error(cases[tc]["vb"][obs], preds[tc][obs])))
    return case_rmse


def run_xgb_locv(flat_df, feature_cols, seed, collector, model_name):
    case_rmse = {}
    for tc in CASE_SCOPE:
        te = flat_df[flat_df["case_id"] == tc].sort_values("run")
        tr = flat_df[flat_df["case_id"] != tc]
        if te.empty or tr.empty:
            continue
        m = XGBRegressor(**XGB_CFG, random_state=seed, verbosity=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(tr[feature_cols].values, tr["VB"].values)
            yp = m.predict(te[feature_cols].values)
        runs = te["run"].to_numpy(int)
        collect(collector, model_name, seed, tc, runs, te["VB"].to_numpy(float), yp, NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        if obs.sum():
            case_rmse[tc] = float(np.sqrt(mean_squared_error(te["VB"].to_numpy(float)[obs], yp[obs])))
    return case_rmse


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "executions" / "I2" / "S1" / f"{ts}_delta_representation_ablation"
    for sub in ["metrics", "figures", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []
    def log(m):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {m}"; print(line, flush=True); log_lines.append(line)

    log("=== I2_S1: Delta Representation Ablation ===")
    log(f"Variants={VARIANTS} | models=FeatGRU/FeatLSTM(5-seed)+XGBoost(1-seed) | mask={MASK} | loss=MSE | robust_K={ROBUST_K}")

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    raw_cache = build_raw_cache(signal_df, proc_clean)
    log(f"Clean runs: {len(proc_clean)}, cache: {len(raw_cache)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = bin(MASK).count("1") * 4 + len(META_FEATURES)
    feature_cols = [f"f{k}" for k in range(input_dim)]
    log(f"Device: {device}, input_dim={input_dim}")

    pred_rows = []
    agg_rows = []
    case_rows = []
    t_total = time_mod.time()

    for variant in VARIANTS:
        cases = build_cases(raw_cache, proc_clean, variant)
        flat = cases_to_flat(cases)
        for model in SEQ_MODELS + ["XGBoost"]:
            name = f"{model}::{variant}"
            t0 = time_mod.time()
            seeds = SEEDS if model in SEQ_MODELS else [0]
            seed_means, per_case_acc = [], {c: [] for c in CASE_SCOPE}
            for seed in seeds:
                if model in SEQ_MODELS:
                    cr = run_rnn_locv(cases, input_dim, model, device, seed, pred_rows, name)
                else:
                    cr = run_xgb_locv(flat, feature_cols, seed, pred_rows, name)
                if cr:
                    seed_means.append(float(np.mean(list(cr.values()))))
                    for c, v in cr.items():
                        per_case_acc[c].append(v)
            mean_, std_ = float(np.mean(seed_means)), float(np.std(seed_means))
            agg_rows.append({"model": model, "variant": variant, "mean": mean_, "std": std_, "n_seed": len(seeds)})
            for c in CASE_SCOPE:
                if per_case_acc[c]:
                    case_rows.append({"model": model, "variant": variant, "case": c,
                                      "rmse": float(np.mean(per_case_acc[c]))})
            log(f"  {name:<22} mean={mean_:.6f} std={std_:.6f} [{time_mod.time()-t0:.0f}s]")

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "metrics" / "aggregate.csv", index=False)
    case_df = pd.DataFrame(case_rows)
    case_df.to_csv(out_dir / "metrics" / "case_rmse.csv", index=False)
    pred_df = save_predictions(pred_rows, out_dir / "metrics")
    plot_case_trajectories(pred_df, out_dir / "figures",
                           title="I2_S1: Delta Representation Ablation — Case-wise VB Trajectory")

    # ── Summary: variant 효과 (model별) + Case 12 robust 검증 ──────────────────
    log("\n=== Aggregate RMSE (model × variant) ===")
    for model in SEQ_MODELS + ["XGBoost"]:
        sub = agg_df[agg_df["model"] == model].set_index("variant")["mean"]
        base = sub.get("baseline", float("nan"))
        cells = "  ".join(f"{v}={sub.get(v, float('nan')):.6f}({sub.get(v, float('nan'))-base:+.4f})" for v in VARIANTS)
        log(f"  {model:<10} {cells}")
    log("\n=== Case 12 RMSE (E4 baseline-bias 검증) ===")
    for model in SEQ_MODELS + ["XGBoost"]:
        sub = case_df[(case_df["model"] == model) & (case_df["case"] == 12)].set_index("variant")["rmse"]
        if len(sub):
            base = sub.get("baseline", float("nan"))
            cells = "  ".join(f"{v}={sub.get(v, float('nan')):.4f}({sub.get(v, float('nan'))-base:+.4f})" for v in VARIANTS)
            log(f"  {model:<10} Case12: {cells}")

    best = agg_df.loc[agg_df["mean"].idxmin()]
    log(f"\nBest: {best['model']}::{best['variant']} = {best['mean']:.6f}")

    summary = {
        "experiment": "I2_S1_delta_representation_ablation",
        "variants": VARIANTS, "robust_K": ROBUST_K, "mask": MASK, "seeds": SEEDS,
        "aggregate": agg_rows, "best": {"model": best["model"], "variant": best["variant"], "mean": float(best["mean"])},
        "execution_dir": str(out_dir), "total_elapsed_s": time_mod.time() - t_total,
    }
    (out_dir / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone in {time_mod.time()-t_total:.0f}s. Results in: {out_dir}")
    print(f"EXECUTION_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
