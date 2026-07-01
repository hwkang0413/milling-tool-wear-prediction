#!/usr/bin/env python3
"""FeatLSTM/FeatGRU 예측 궤적 진화 overlay — class B + class I 전체에서 두 모델의
"현재까지 best" 체인을 뽑아 case별로 겹쳐 그린다(예측이 실측에 어떻게 가까워지는지 확인).

체인(각 단계 = 그 시점의 개선 지점, 사이드 축(feature/segment ablation 등)은 제외):
  B1_S1(4센서 baseline) -> I5_S1(feature noise aug best-alpha) -> I8_S4(HPO-best)
  -> I13(IMMD, NEGATIVE) -> I14(run-order MonoReg, 최신)

Output: experiments/analysis/{ts}_featlstm_featgru_progression_overlay/
  featlstm_overlay.{png,svg}, featgru_overlay.{png,svg}
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments" / "executions" / "class_I"
EXECB = ROOT / "experiments" / "executions" / "class_B"

# (stage label, predictions.csv path, model column value to select)
LSTM_CHAIN = [
    ("B1: baseline (0.0959)",
     EXECB / "B1/S1/2026-06-23_114012_comparison_feature_based/metrics/predictions.csv", "FeatLSTM"),
    ("I5: noise-aug a15 (0.0884)",
     EXEC / "I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "FeatLSTM::NoiseAug_a15"),
    ("I8: HPO-best (0.0879)",
     EXEC / "I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv", "FeatLSTM"),
    ("I13: IMMD (0.0914, NEGATIVE)",
     EXEC / "I13/S1/2026-07-01_093929_immd_featlstm/metrics/predictions.csv", "FeatLSTM"),
    ("I14: MonoReg (0.0859)",
     EXEC / "I14/S1/2026-07-01_100831_monoreg_featlstm/metrics/predictions.csv", "FeatLSTM"),
]

GRU_CHAIN = [
    ("B1: baseline (0.1035)",
     EXECB / "B1/S1/2026-06-23_114012_comparison_feature_based/metrics/predictions.csv", "FeatGRU"),
    ("I5: noise-aug a25 (0.0895)",
     EXEC / "I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv", "FeatGRU::NoiseAug_a25"),
    ("I8: HPO-best (0.0881)",
     EXEC / "I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv", "FeatGRU"),
    ("I13: IMMD (0.0912, NEGATIVE)",
     EXEC / "I13/S2/2026-07-01_094307_immd_featgru/metrics/predictions.csv", "FeatGRU"),
    ("I14: MonoReg (0.0827, NEW BEST)",
     EXEC / "I14/S2/2026-07-01_101109_monoreg_featgru/metrics/predictions.csv", "FeatGRU"),
]

_PALETTE = [plt.cm.viridis(x) for x in [0.05, 0.3, 0.55, 0.75, 0.95]]


def load_stage(path: Path, model_val: str, stage_label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    sub = df[df["model"] == model_val].copy()
    agg = (sub.groupby(["case", "run"], as_index=False)
             .agg(vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"),
                  observed=("observed", "first")))
    agg["stage"] = stage_label
    return agg


def overlay(chain: list[tuple[str, Path, str]], title: str, path: Path) -> None:
    frames = [load_stage(p, m, label) for label, p, m in chain]
    truth_src = max(frames, key=len)  # 가장 case/run 커버리지 넓은 stage를 실측선 기준으로 사용
    data = pd.concat(frames, ignore_index=True)

    cases = sorted(truth_src["case"].unique())
    ncol, nrow = 5, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    color = {label: _PALETTE[i] for i, (label, _, _) in enumerate(chain)}
    for i, c in enumerate(cases):
        ax = axes[i // ncol][i % ncol]
        truth = truth_src[truth_src["case"] == c].sort_values("run")
        runs, obs = truth["run"].to_numpy(), truth["observed"].to_numpy(bool)
        vt = truth["vb_true"].to_numpy()
        ax.plot(runs, vt, "k-", lw=1.4, zorder=5, label="VB true")
        ax.scatter(runs[obs], vt[obs], c="k", s=18, zorder=6)
        ax.scatter(runs[~obs], vt[~obs], facecolors="none", edgecolors="gray", s=26, zorder=6,
                   label="Interpolated VB")
        for label, _, _ in chain:
            sc = data[(data["case"] == c) & (data["stage"] == label)].sort_values("run")
            if not sc.empty:
                ax.plot(sc["run"], sc["vb_pred"], lw=1.3, alpha=0.85, color=color[label], label=label)
        ax.set_title(f"Case {c}", fontsize=9)
        ax.set_xlabel("run"); ax.set_ylabel("VB"); ax.tick_params(labelsize=8)
    for j in range(len(cases), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(labels), 4), fontsize=8, frameon=False)
    fig.suptitle(title, y=0.99, fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print("saved", path.with_suffix(".png"))


def main() -> None:
    out = ROOT / "experiments" / "analysis" / f"{datetime.now():%Y-%m-%d_%H%M%S}_featlstm_featgru_progression_overlay"
    out.mkdir(parents=True, exist_ok=True)
    overlay(LSTM_CHAIN, "FeatLSTM prediction trajectory progression (B1 -> I5 -> I8 -> I13 -> I14)",
            out / "featlstm_overlay")
    overlay(GRU_CHAIN, "FeatGRU prediction trajectory progression (B1 -> I5 -> I8 -> I13 -> I14)",
            out / "featgru_overlay")
    print("->", out)


if __name__ == "__main__":
    main()
