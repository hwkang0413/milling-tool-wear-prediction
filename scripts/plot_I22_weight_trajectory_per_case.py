"""I22 진단: case별 게이트 가중치 trajectory — 정적 MLP(I16_S1) vs causal GRU(I22_S1).

I16_S1의 MLP 게이트(매 run을 독립 샘플로 취급)와 I22_S1의 GRU 게이트(run 1..t 이력
참조, causal)를 동일 fold(seed=0, held-out case별 재학습)에서 나란히 돌려, 각 case의
run별로 FeatLSTM/FeatGRU(합쳐 prior의 ~84%를 차지하는 지배적 duo)에 배정된 가중치가
어떻게 달라지는지 시각화한다. "GRU가 이력을 보고 가중치를 다르게 조정하는가"를
직접 눈으로 확인하기 위한 진단 자료(신규 실험 아님, I16_S1/I22_S1 재현·비교).

Saved to: experiments/analysis/{ts}_i22_weight_trajectory_per_case/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import CASE_SCOPE, META_FEATURES, preprocess  # noqa: E402
from _i16_pool_cache import load_pool_df, ALL_MODELS, N_BASE  # noqa: E402
from run_I16_S1_full_pool_gating import (  # noqa: E402
    compute_prior, build_cache, make_feature as mlp_make_feature,
    train_gate as train_mlp_gate, predict_gate as predict_mlp_gate,
)
from run_I22_S1_seq_gating_full_pool import (  # noqa: E402
    build_case_sequence, train_seq_gate, predict_seq_gate, TAU_BEST,
)

VIZ_SEED = 0
LAMBDA_KL = 1.0
FOCUS_MODELS = ["FeatLSTM", "FeatGRU"]
FOCUS_IDX = [ALL_MODELS.index(m) for m in FOCUS_MODELS]
COLORS = {"FeatLSTM": "#2E86AB", "FeatGRU": "#E8A838"}


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_i22_weight_trajectory_per_case"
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
    print(f"prior(FeatLSTM,FeatGRU)=({prior_np[FOCUS_IDX[0]]:.3f}, {prior_np[FOCUS_IDX[1]]:.3f})")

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
            row = {"case": tc, "run": r, "vb_true": vb_map[(tc, r)]}
            for m_idx, m_name in zip(FOCUS_IDX, FOCUS_MODELS):
                row[f"mlp_w_{m_name}"] = float(w_mlp[i][m_idx])
                row[f"gru_w_{m_name}"] = float(w_gru[i][m_idx])
            row["mlp_w_other"] = 1.0 - sum(row[f"mlp_w_{m}"] for m in FOCUS_MODELS)
            row["gru_w_other"] = 1.0 - sum(row[f"gru_w_{m}"] for m in FOCUS_MODELS)
            long_rows.append(row)
        print(f"  case={tc:2d} done ({len(test_runs)} runs)")

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_dir / "weight_trajectory_long.csv", index=False)

    cases = sorted(long_df["case"].unique())
    ncol = 4
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), squeeze=False)
    fig.suptitle(
        "Gate Weight Trajectory per Case — Static MLP (I16_S1, dashed) vs Causal GRU (I22_S1, solid)\n"
        f"prior(FeatLSTM,FeatGRU)=({prior_np[FOCUS_IDX[0]]:.2f}, {prior_np[FOCUS_IDX[1]]:.2f})  |  seed={VIZ_SEED}",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        g = long_df[long_df["case"] == c].sort_values("run")
        runs = g["run"].to_numpy()
        for m in FOCUS_MODELS:
            ax.plot(runs, g[f"mlp_w_{m}"], color=COLORS[m], lw=1.4, ls="--", alpha=0.75)
            ax.plot(runs, g[f"gru_w_{m}"], color=COLORS[m], lw=1.8, ls="-")
        ax.fill_between(runs, 0, g["mlp_w_other"], color="gray", alpha=0.10, step=None)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Case {c}", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Run", fontsize=8)
        ax.set_ylabel("Gate weight", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, ls=":", alpha=0.3)

    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    handles = [
        plt.Line2D([0], [0], color=COLORS["FeatLSTM"], lw=1.4, ls="--", label="MLP: FeatLSTM"),
        plt.Line2D([0], [0], color=COLORS["FeatLSTM"], lw=1.8, ls="-", label="GRU: FeatLSTM"),
        plt.Line2D([0], [0], color=COLORS["FeatGRU"], lw=1.4, ls="--", label="MLP: FeatGRU"),
        plt.Line2D([0], [0], color=COLORS["FeatGRU"], lw=1.8, ls="-", label="GRU: FeatGRU"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    out_png = out_dir / "weight_trajectory_grid.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")

    # case-level summary: mean |MLP - GRU| weight gap for the focus duo
    summary = (long_df.assign(
        gap_lstm=lambda d: (d["mlp_w_FeatLSTM"] - d["gru_w_FeatLSTM"]).abs(),
        gap_gru=lambda d: (d["mlp_w_FeatGRU"] - d["gru_w_FeatGRU"]).abs(),
    ).groupby("case")[["gap_lstm", "gap_gru"]].mean())
    summary["mean_gap"] = summary.mean(axis=1)
    summary = summary.sort_values("mean_gap", ascending=False)
    summary.to_csv(out_dir / "case_mean_weight_gap.csv")
    print("\nMean |MLP-GRU| weight gap per case (FeatLSTM/FeatGRU 평균):")
    print(summary.round(4).to_string())

    print(f"\nEXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
