"""I22 진단: case별 게이트 가중치 구성 stacked-bar — 정적 MLP(I16_S1) vs causal GRU(I22_S1).

이전 라인 그래프(FeatLSTM/FeatGRU 두 모델만)를 넘어, 16개 base 모델 전체의 가중치
구성비가 run마다 어떻게 바뀌는지 stacked bar로 보여준다. 색상 폭주를 막기 위해
prior 상위 6개 DL 모델(FeatLSTM/FeatGRU/FeatTCN/ReprGRU/ReprLSTM/WDCNN)은 개별
색상으로, 나머지 10개 ML 모델(전부 prior<1%)은 "Other ML(10)"로 묶는다.
case마다 run 위치에 MLP bar와 GRU bar를 나란히(paired) 배치해 직접 비교한다.

Saved to: experiments/analysis/{ts}_i22_weight_stacked_bar_per_case/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import CASE_SCOPE, META_FEATURES, preprocess  # noqa: E402
from _i16_pool_cache import load_pool_df, ALL_MODELS  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    compute_prior, build_cache, make_feature as mlp_make_feature,
    train_gate as train_mlp_gate, predict_gate as predict_mlp_gate,
)
from run_I22_S1_seq_gating_full_pool import (  # noqa: E402
    build_case_sequence, train_seq_gate, predict_seq_gate, TAU_BEST,
)

VIZ_SEED = 0
LAMBDA_KL = 1.0

# prior 상위 6개 DL 모델만 개별 표시, 나머지 10개 ML 모델은 합산
DL_MODELS = ["FeatLSTM", "FeatGRU", "FeatTCN", "ReprGRU", "ReprLSTM", "WDCNN"]
OTHER_MODELS = [m for m in ALL_MODELS if m not in DL_MODELS]
STACK_ORDER = DL_MODELS + ["Other ML(10)"]
STACK_COLORS = {
    "FeatLSTM": "#2E86AB", "FeatGRU": "#E8A838", "FeatTCN": "#8E44AD",
    "ReprGRU": "#27AE60", "ReprLSTM": "#16A085", "WDCNN": "#C0392B",
    "Other ML(10)": "#BDC3C7",
}


def weight_bucket(w: np.ndarray) -> dict[str, float]:
    """16-모델 가중치 벡터 → 7-버킷(DL 6개 개별 + ML 10개 합산) dict."""
    d = {m: float(w[ALL_MODELS.index(m)]) for m in DL_MODELS}
    d["Other ML(10)"] = float(sum(w[ALL_MODELS.index(m)] for m in OTHER_MODELS))
    return d


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_i22_weight_stacked_bar_per_case"
    out_dir.mkdir(parents=True, exist_ok=True)

    pool_df = load_pool_df()
    cache = build_cache(pool_df)

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
               for r in proc_clean.itertuples(index=False)}
    runpos: dict[tuple[int, int], float] = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior_np = compute_prior(TAU_BEST)
    prior_t = torch.tensor(prior_np, dtype=torch.float32)
    prior_bucket = weight_bucket(prior_np)
    print("prior buckets:", {k: round(v, 3) for k, v in prior_bucket.items()})

    long_rows = []
    for tc in CASE_SCOPE:
        oof_train, test_pred = cache[(VIZ_SEED, tc)]
        train_ids = [c for c in CASE_SCOPE if c != tc]

        # ---- MLP gate (I16_S1) ----
        Xtr, Ptr, ytr = [], [], []
        common = set.intersection(*[set(oof_train[m].keys()) for m in ALL_MODELS])
        for (c, r) in sorted(common):
            if (c, r) not in vb_map:
                continue
            preds = np.array([oof_train[m][(c, r)] for m in ALL_MODELS], float)
            Xtr.append(mlp_make_feature(preds, runpos.get((c, r), 0.0), meta_map[c]))
            Ptr.append(preds); ytr.append(vb_map[(c, r)])
        mlp_net, mu_m, sd_m = train_mlp_gate(np.array(Xtr), np.array(Ptr), np.array(ytr),
                                             prior_t, device, VIZ_SEED)

        test_runs = sorted([r for r in test_pred[ALL_MODELS[0]] if all(r in test_pred[m] for m in ALL_MODELS)])
        Xte, Pte = [], []
        for r in test_runs:
            preds = np.array([test_pred[m][r] for m in ALL_MODELS], float)
            Xte.append(mlp_make_feature(preds, runpos.get((tc, r), 0.0), meta_map[tc]))
            Pte.append(preds)
        w_mlp, _ = predict_mlp_gate(mlp_net, mu_m, sd_m, np.array(Xte), np.array(Pte), device)

        # ---- Causal GRU gate (I22_S1) ----
        seqs_X, seqs_P, seqs_y = [], [], []
        for c in train_ids:
            seq = build_case_sequence(oof_train, c, vb_map, meta_map, runpos)
            if seq is not None:
                seqs_X.append(seq[0]); seqs_P.append(seq[1]); seqs_y.append(seq[2])
        gru_net, mu_g, sd_g = train_seq_gate(seqs_X, seqs_P, seqs_y, LAMBDA_KL, prior_np, device, VIZ_SEED)
        w_gru, _ = predict_seq_gate(gru_net, mu_g, sd_g, np.array(Xte), np.array(Pte), device)

        for i, r in enumerate(test_runs):
            mlp_b = weight_bucket(w_mlp[i]); gru_b = weight_bucket(w_gru[i])
            row = {"case": tc, "run": r}
            for k in STACK_ORDER:
                row[f"mlp_{k}"] = mlp_b[k]
                row[f"gru_{k}"] = gru_b[k]
            long_rows.append(row)
        print(f"  case={tc:2d} done ({len(test_runs)} runs)")

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_dir / "weight_bucket_long.csv", index=False)

    cases = sorted(long_df["case"].unique())
    ncol = 3
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.6 * ncol, 3.6 * nrow), squeeze=False)
    fig.suptitle(
        "Gate Weight Composition per Run — Stacked Bar (MLP vs Causal GRU, paired per run)\n"
        f"6 dominant DL models shown individually, remaining 10 ML models grouped  |  seed={VIZ_SEED}",
        fontsize=13, fontweight="bold", y=1.005,
    )

    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        g = long_df[long_df["case"] == c].sort_values("run")
        runs = g["run"].to_numpy()
        x = np.arange(len(runs))
        bw = 0.38

        bottom_mlp = np.zeros(len(runs))
        bottom_gru = np.zeros(len(runs))
        for k in STACK_ORDER:
            ax.bar(x - bw / 2 - 0.02, g[f"mlp_{k}"], width=bw, bottom=bottom_mlp,
                  color=STACK_COLORS[k], edgecolor="white", linewidth=0.3)
            ax.bar(x + bw / 2 + 0.02, g[f"gru_{k}"], width=bw, bottom=bottom_gru,
                  color=STACK_COLORS[k], edgecolor="white", linewidth=0.3)
            bottom_mlp += g[f"mlp_{k}"].to_numpy()
            bottom_gru += g[f"gru_{k}"].to_numpy()

        ax.set_xticks(x)
        ax.set_xticklabels(runs, fontsize=6.5)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Case {c}   (left=MLP, right=GRU)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Run", fontsize=8)
        ax.set_ylabel("Weight share", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, axis="y", ls=":", alpha=0.3)

    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    handles = [mpatches.Patch(color=STACK_COLORS[k], label=k) for k in STACK_ORDER]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
              ncol=len(STACK_ORDER), fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.035, 1, 0.97])
    out_png = out_dir / "weight_stacked_bar_grid.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"\nEXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
