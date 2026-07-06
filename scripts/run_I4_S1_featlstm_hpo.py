#!/usr/bin/env python3
"""I4_S1: FeatLSTM Hyperparameter Optimization (staged coordinate search).

목표: 앙상블 prior가 0.5를 주는 지배적 base model FeatLSTM의 천장을 직접 올린다.
주가설: LOCV 학습 case 14개에 hidden=256×3layer는 과대용량 → 용량↓+정규화↑가 유망.

정책(2026-06-23, methods §13):
  - I-class: A3·A4·A5·A6·A7 변동 허용. 본 실험은 비교 격리를 위해 A3/A5/A7도 B1 baseline에
    고정(4센서 mask=45, Delta+Meta 19-dim, Full) → 순수 아키텍처/최적화 효과만 측정.
  - 고정: A1(LOCV-15·observed-VB macro RMSE·EXCLUDED_RUNS·NON_OBSERVED_RUNS),
          A2(데이터/라벨), A8(stochastic 5-seed mean±std, RMSE primary).
  - 데이터 파이프라인은 B1_S1 모듈을 그대로 import → baseline과 비트단위 동일.

전략: staged coordinate search (해석가능, ablation 스타일)
  Stage 0  baseline 재현 (sanity gate, ≈0.0959 기대)
  Stage 1  용량      hidden{64,128,256} × layers{1,2,3}
  Stage 2  정규화    dropout{0,0.1,0.2,0.3} × weight_decay{1e-4,1e-3}
  Stage 3  최적화    lr{5e-4,1e-3,2e-3} × epochs{150,200,300}
  Stage 4  head/bidir head_hidden{16,32,64} × bidirectional{F,T}
  각 stage 종료 시 best 고정 후 다음 stage.

채택 기준(누설 정직성): 선정 지표는 LOCV-15 5-seed macro RMSE(리더보드 동일, A1+A8).
  winner는 (a) 15 fold 중 과반에서 baseline 대비 개선, (b) Δ가 baseline seed-std 초과
  → 둘 다 만족해야 "진짜 개선"으로 인정. 미달이면 baseline 유지(중립)로 보고.

산출물(정책): metrics/hpo_results.csv, metrics/predictions.csv(winner),
  figures/(stage heatmaps, winner per-case RMSE, winner vb_trajectories), summary.json.

Output: experiments/executions/I4/S1/{timestamp}_featlstm_hpo/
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# B1_S1 데이터 파이프라인 재사용 (baseline과 동일 전처리/feature 보장)
import run_B1_S1_comparison_feature_based as b1            # noqa: E402
from _artifacts import collect, save_predictions, plot_case_trajectories  # noqa: E402

CASE_SCOPE        = b1.CASE_SCOPE
NON_OBSERVED_RUNS = b1.NON_OBSERVED_RUNS
META_FEATURES     = b1.META_FEATURES
SEEDS             = b1.SEEDS
MASK              = b1.MASK

BASELINE_REF = 0.095934   # B1 leaderboard FeatLSTM (5-seed mean)

BASE_CFG = dict(
    hidden_size=256, num_layers=3, dropout=0.1, head_hidden=32,
    lr=1e-3, weight_decay=1e-4, epochs=200, grad_clip=1.0, bidirectional=False,
)


# ─── Parameterized RNN (baseline과 동일 구조; bidir 옵션 추가) ────────────────
class ConfigLSTM(nn.Module):
    """B1_S1 DeltaMetaRNN의 LSTM 변형을 cfg로 파라미터화. bidir=False면 baseline과 동일."""

    def __init__(self, input_dim: int, cfg: dict) -> None:
        super().__init__()
        bidir = bool(cfg.get("bidirectional", False))
        self.rnn = nn.LSTM(
            input_dim, cfg["hidden_size"], cfg["num_layers"],
            batch_first=True,
            dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0,
            bidirectional=bidir,
        )
        out_dim = cfg["hidden_size"] * (2 if bidir else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, cfg["head_hidden"]), nn.ReLU(),
            nn.Linear(cfg["head_hidden"], 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        return self.head(out).squeeze(-1)


def fit_predict(train_cases, test_cases, input_dim, cfg, device, seed):
    """B1_S1.fit_predict_rnn과 동일 로직 + cfg 파라미터화."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model = ConfigLSTM(input_dim, cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                 weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    train_seqs = [info["seq"] for info in train_cases.values()]
    train_vbs  = [info["vb"]  for info in train_cases.values()]
    all_vb = np.concatenate(train_vbs)
    y_mean = float(all_vb.mean())
    y_std  = max(float(all_vb.std()), 1e-8)

    tensors = [torch.tensor(s, dtype=torch.float32) for s in train_seqs]
    lengths = torch.tensor([len(s) for s in train_seqs])
    x_train = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0).to(device)
    tgt     = [torch.tensor((t - y_mean) / y_std, dtype=torch.float32) for t in train_vbs]
    y_train = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=float("nan")).to(device)
    mask_tr = ~torch.isnan(y_train)

    model.train()
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad()
        pred = model(x_train, lengths)
        loss = ((pred[mask_tr] - y_train[mask_tr]) ** 2).mean()   # MSE 고정(A8)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        return {
            cid: (
                model(
                    torch.tensor(info["seq"], dtype=torch.float32).unsqueeze(0).to(device),
                    torch.tensor([info["n_runs"]]),
                ).squeeze(0).cpu().numpy() * y_std + y_mean
            )
            for cid, info in test_cases.items()
        }


def locv_seed(all_cases, input_dim, cfg, device, seed, collector=None):
    """1 seed LOCV-15 → (macro RMSE, per-fold rmse dict)."""
    per_fold: dict[int, float] = {}
    for tc in CASE_SCOPE:
        if tc not in all_cases:
            continue
        train = {c: all_cases[c] for c in CASE_SCOPE if c != tc and c in all_cases}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fit_predict(train, {tc: all_cases[tc]}, input_dim, cfg, device, seed)
        runs = all_cases[tc]["runs"]
        if collector is not None:
            collect(collector, "FeatLSTM_hpo", seed, tc, runs,
                    all_cases[tc]["vb"], preds[tc], NON_OBSERVED_RUNS)
        obs = np.array([(tc, int(r)) not in NON_OBSERVED_RUNS for r in runs])
        y_pred = preds[tc][obs]
        y_true = all_cases[tc]["vb"][obs]
        if len(y_true) == 0:
            continue
        per_fold[tc] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    macro = float(np.mean(list(per_fold.values()))) if per_fold else float("nan")
    return macro, per_fold


def eval_cfg(all_cases, input_dim, cfg, device, collector=None):
    """5-seed 평가 → dict(rmse_mean, rmse_std, seed_rmses, per_fold_mean)."""
    seed_rmses, fold_acc = [], {c: [] for c in CASE_SCOPE}
    for seed in SEEDS:
        macro, per_fold = locv_seed(all_cases, input_dim, cfg, device, seed, collector)
        seed_rmses.append(macro)
        for c, v in per_fold.items():
            fold_acc[c].append(v)
    per_fold_mean = {c: float(np.mean(v)) for c, v in fold_acc.items() if v}
    return {
        "rmse_mean": float(np.mean(seed_rmses)),
        "rmse_std": float(np.std(seed_rmses)),
        "seed_rmses": seed_rmses,
        "per_fold_mean": per_fold_mean,
    }


def cfg_label(cfg: dict) -> str:
    return (f"h{cfg['hidden_size']}_l{cfg['num_layers']}_d{cfg['dropout']}"
            f"_wd{cfg['weight_decay']:g}_lr{cfg['lr']:g}_e{cfg['epochs']}"
            f"_hh{cfg['head_hidden']}_bi{int(cfg['bidirectional'])}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/I4/S1" / f"{ts}_featlstm_hpo"
    for sub in ["metrics", "figures", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True); log_lines.append(line)

    log("=== I4_S1: FeatLSTM Hyperparameter Optimization ===")
    log("정책: A1/A2/A8 고정, A3/A5/A7도 B1 baseline 고정(4센서·19-dim·Full)")
    log(f"baseline ref(B1 FeatLSTM 5-seed) = {BASELINE_REF:.6f}")

    # ── Data (B1_S1 파이프라인 그대로) ────────────────────────────────────────
    log("\nLoading data (B1_S1 pipeline)...")
    signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                             usecols=["case", "run"] + b1.SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = b1.preprocess(process_df)
    raw_cache, first_run = b1.build_raw_cache(signal_df, proc_clean)
    all_cases  = b1.build_delta_meta(raw_cache, first_run, proc_clean)
    input_dim  = bin(MASK).count("1") * 4 + len(META_FEATURES)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | input_dim={input_dim} | cases={len(all_cases)} | seeds={SEEDS}")

    all_records: list[dict] = []
    eval_cache: dict[str, dict] = {}
    t_total = time_mod.time()

    def run_one(cfg: dict, stage: str) -> dict:
        lbl = cfg_label(cfg)
        if lbl in eval_cache:
            return eval_cache[lbl]
        t0 = time_mod.time()
        res = eval_cfg(all_cases, input_dim, cfg, device)
        res["elapsed"] = time_mod.time() - t0
        eval_cache[lbl] = res
        rec = {"stage": stage, "label": lbl, **{k: cfg[k] for k in cfg},
               "rmse_mean": res["rmse_mean"], "rmse_std": res["rmse_std"],
               "seed_rmses": res["seed_rmses"], "elapsed_s": res["elapsed"]}
        all_records.append(rec)
        flag = " <baseline" if res["rmse_mean"] < BASELINE_REF else ""
        log(f"  [{stage}] {lbl:<48} {res['rmse_mean']:.6f} ± {res['rmse_std']:.6f}"
            f"  [{res['elapsed']:.0f}s]{flag}")
        return res

    # ── Stage 0: baseline 재현 (sanity gate) ─────────────────────────────────
    log("\n── Stage 0: baseline 재현 (sanity gate) ──")
    base_res = run_one(dict(BASE_CFG), "S0_baseline")
    base_pf  = base_res["per_fold_mean"]
    base_std = base_res["rmse_std"]
    gate_ok  = abs(base_res["rmse_mean"] - BASELINE_REF) < 0.003
    log(f"  baseline 재현 {'OK' if gate_ok else 'MISMATCH'} "
        f"(Δ={base_res['rmse_mean']-BASELINE_REF:+.6f}, tol=0.003)")

    best_cfg = dict(BASE_CFG)
    best_res = base_res

    def adopt(cfg, res) -> None:
        nonlocal best_cfg, best_res
        if res["rmse_mean"] < best_res["rmse_mean"] - 1e-9:
            best_cfg, best_res = dict(cfg), res

    # ── Stage 1: 용량 ─────────────────────────────────────────────────────────
    log("\n── Stage 1: 용량 (hidden × layers) ──")
    s1_grid = {}
    for h in (64, 128, 256):
        for nl in (1, 2, 3):
            cfg = dict(best_cfg); cfg.update(hidden_size=h, num_layers=nl)
            s1_grid[(h, nl)] = run_one(cfg, "S1_capacity")["rmse_mean"]
            adopt(cfg, eval_cache[cfg_label(cfg)])
    log(f"  → best after S1: h{best_cfg['hidden_size']}_l{best_cfg['num_layers']} "
        f"({best_res['rmse_mean']:.6f})")

    # ── Stage 2: 정규화 ───────────────────────────────────────────────────────
    log("\n── Stage 2: 정규화 (dropout × weight_decay) ──")
    s2_grid = {}
    for dp in (0.0, 0.1, 0.2, 0.3):
        for wd in (1e-4, 1e-3):
            cfg = dict(best_cfg); cfg.update(dropout=dp, weight_decay=wd)
            s2_grid[(dp, wd)] = run_one(cfg, "S2_reg")["rmse_mean"]
            adopt(cfg, eval_cache[cfg_label(cfg)])
    log(f"  → best after S2: d{best_cfg['dropout']}_wd{best_cfg['weight_decay']:g} "
        f"({best_res['rmse_mean']:.6f})")

    # ── Stage 3: 최적화 ───────────────────────────────────────────────────────
    log("\n── Stage 3: 최적화 (lr × epochs) ──")
    s3_grid = {}
    for lr in (5e-4, 1e-3, 2e-3):
        for ep in (150, 200, 300):
            cfg = dict(best_cfg); cfg.update(lr=lr, epochs=ep)
            s3_grid[(lr, ep)] = run_one(cfg, "S3_optim")["rmse_mean"]
            adopt(cfg, eval_cache[cfg_label(cfg)])
    log(f"  → best after S3: lr{best_cfg['lr']:g}_e{best_cfg['epochs']} "
        f"({best_res['rmse_mean']:.6f})")

    # ── Stage 4: head_hidden × bidirectional ─────────────────────────────────
    log("\n── Stage 4: head_hidden × bidirectional ──")
    s4_grid = {}
    for hh in (16, 32, 64):
        for bi in (False, True):
            cfg = dict(best_cfg); cfg.update(head_hidden=hh, bidirectional=bi)
            s4_grid[(hh, int(bi))] = run_one(cfg, "S4_head")["rmse_mean"]
            adopt(cfg, eval_cache[cfg_label(cfg)])
    log(f"  → best after S4: hh{best_cfg['head_hidden']}_bi{int(best_cfg['bidirectional'])} "
        f"({best_res['rmse_mean']:.6f})")

    # ── 채택 판정 (robust) ────────────────────────────────────────────────────
    log("\n── 채택 판정 (robust) ──")
    win_pf = best_res["per_fold_mean"]
    common = [c for c in CASE_SCOPE if c in base_pf and c in win_pf]
    n_improved = sum(1 for c in common if win_pf[c] < base_pf[c])
    delta = best_res["rmse_mean"] - base_res["rmse_mean"]
    cond_majority = n_improved > len(common) / 2
    cond_signal   = (-delta) > base_std
    adopted = (best_cfg != dict(BASE_CFG)) and cond_majority and cond_signal
    log(f"  winner  = {cfg_label(best_cfg)}")
    log(f"  RMSE    = {best_res['rmse_mean']:.6f} ± {best_res['rmse_std']:.6f}")
    log(f"  Δ vs baseline = {delta:+.6f}  (baseline std={base_std:.6f})")
    log(f"  (a) fold 개선 {n_improved}/{len(common)} → 과반={'YES' if cond_majority else 'NO'}")
    log(f"  (b) |Δ| > baseline std → {'YES' if cond_signal else 'NO'}")
    log(f"  ⇒ 채택: {'ADOPT (진짜 개선)' if adopted else 'REJECT → baseline 유지(중립)'}")

    # ── winner 예측 재생성 (산출물 정책) ──────────────────────────────────────
    log("\nRegenerating winner predictions for artifacts...")
    pred_rows: list[dict] = []
    for seed in SEEDS:
        locv_seed(all_cases, input_dim, best_cfg, device, seed, collector=pred_rows)
    pred_df = save_predictions(pred_rows, out / "metrics")
    plot_case_trajectories(pred_df, out / "figures",
                           title=f"I4_S1 winner ({cfg_label(best_cfg)})")
    log(f"  predictions.csv ({len(pred_df)} rows) + vb_trajectories saved")

    # ── hpo_results.csv ───────────────────────────────────────────────────────
    pd.DataFrame(all_records).to_csv(out / "metrics" / "hpo_results.csv", index=False)

    # ── Figures: stage heatmaps ───────────────────────────────────────────────
    def heatmap(ax, grid, rows, cols, rlabel, clabel, title):
        M = np.array([[grid.get((r, c), np.nan) for c in cols] for r in rows])
        im = ax.imshow(M, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([str(c) for c in cols])
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([str(r) for r in rows])
        ax.set_xlabel(clabel); ax.set_ylabel(rlabel); ax.set_title(title)
        for i in range(len(rows)):
            for j in range(len(cols)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.4f}", ha="center", va="center",
                            fontsize=7, color="white")
        plt.colorbar(im, ax=ax, fraction=0.046)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    heatmap(axes[0,0], s1_grid, (64,128,256), (1,2,3),
            "hidden", "layers", "S1: capacity RMSE")
    heatmap(axes[0,1], s2_grid, (0.0,0.1,0.2,0.3), (1e-4,1e-3),
            "dropout", "weight_decay", "S2: regularization RMSE")
    heatmap(axes[1,0], s3_grid, (5e-4,1e-3,2e-3), (150,200,300),
            "lr", "epochs", "S3: optimization RMSE")
    heatmap(axes[1,1], s4_grid, (16,32,64), (0,1),
            "head_hidden", "bidirectional", "S4: head/bidir RMSE")
    fig.suptitle(f"I4_S1 FeatLSTM HPO — baseline={base_res['rmse_mean']:.6f}, "
                 f"winner={best_res['rmse_mean']:.6f}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / "figures" / "01_stage_heatmaps.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figures" / "01_stage_heatmaps.svg", bbox_inches="tight")
    plt.close(fig)

    # ── Figure: winner vs baseline per-case RMSE ──────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(common)); w = 0.4
    ax2.bar(x - w/2, [base_pf[c] for c in common], w, label="baseline", color="#888")
    ax2.bar(x + w/2, [win_pf[c] for c in common], w, label="winner", color="#1f77b4")
    ax2.set_xticks(x); ax2.set_xticklabels([str(c) for c in common])
    ax2.axhline(base_res["rmse_mean"], ls=":", color="gray", lw=1)
    ax2.axhline(best_res["rmse_mean"], ls="--", color="#1f77b4", lw=1.2)
    ax2.set_xlabel("Case"); ax2.set_ylabel("RMSE (5-seed mean)")
    ax2.set_title(f"I4_S1: per-case RMSE  baseline vs winner "
                  f"(improved {n_improved}/{len(common)})")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(out / "figures" / "02_per_case_rmse.png", dpi=150, bbox_inches="tight")
    fig2.savefig(out / "figures" / "02_per_case_rmse.svg", bbox_inches="tight")
    plt.close(fig2)

    # ── summary.json + log ────────────────────────────────────────────────────
    best_record = min(all_records, key=lambda r: r["rmse_mean"])
    sorted_top = sorted(all_records, key=lambda r: r["rmse_mean"])[:8]
    (out / "metrics" / "summary.json").write_text(json.dumps({
        "experiment": "I4_S1_featlstm_hpo",
        "baseline_ref": BASELINE_REF,
        "baseline_repro": base_res["rmse_mean"],
        "baseline_std": base_std,
        "sanity_gate_ok": gate_ok,
        "winner_cfg": best_cfg,
        "winner_rmse_mean": best_res["rmse_mean"],
        "winner_rmse_std": best_res["rmse_std"],
        "delta_vs_baseline": delta,
        "folds_improved": n_improved,
        "folds_common": len(common),
        "cond_majority": cond_majority,
        "cond_signal": cond_signal,
        "adopted": adopted,
        "n_configs": len(all_records),
        "top8": [{"label": r["label"], "rmse_mean": r["rmse_mean"],
                  "rmse_std": r["rmse_std"]} for r in sorted_top],
        "input_dim": input_dim, "mask": MASK, "seeds": SEEDS,
    }, indent=2, default=str), encoding="utf-8")

    log("\n=== SUMMARY ===")
    log(f"  configs evaluated: {len(all_records)}  [{time_mod.time()-t_total:.0f}s total]")
    log(f"  baseline(repro)  : {base_res['rmse_mean']:.6f} ± {base_std:.6f}")
    log(f"  winner           : {best_res['rmse_mean']:.6f} ± {best_res['rmse_std']:.6f}  "
        f"({cfg_label(best_cfg)})")
    log(f"  Δ                : {delta:+.6f}  ⇒ {'ADOPT' if adopted else 'REJECT(neutral)'}")
    log("  top-8 configs:")
    for r in sorted_top:
        log(f"    {r['rmse_mean']:.6f} ± {r['rmse_std']:.6f}  {r['label']}")

    (out / "logs" / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone → {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
