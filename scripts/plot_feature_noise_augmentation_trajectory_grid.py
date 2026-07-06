"""Feature Noise Augmentation trajectory illustration — per sensor x stat grid.

목적: 각 (sensor, stat) feature마다 noise augmentation 적용 시 trajectory가 어떻게
형성되는지 직접 보여주는 그림(개념도가 아니라 실제 데이터 기반).

원래는 LOCV-15 중 run 수가 가장 많은(가장 긴 trajectory) Case 11(23 runs) 1개만
그렸으나, 2026-07-02에 전체 15-case로 확장 — case별로 그 case를 held-out으로 뒀을 때
train-only 14-case에서 계산한 σ(LOCV 정합)를 사용해 동일한 grid를 case마다 별도 저장.
alpha=0.20(I8 HPO-best FeatLSTM 채택값) 고정, 매 epoch 재샘플링을 흉내내 여러 노이즈
샘플을 겹쳐 그린다(clean trajectory 위에 노이즈 구름으로 표시).

Saved to: 기존 experiments/analysis/2026-07-01_151835_feature_noise_augmentation_trajectory_grid/
(신규 실행 시 새 타임스탬프 디렉터리 대신 --out-dir로 기존 디렉터리를 지정해 추가 산출)
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_I5_S1_noise_aug_all_b1 import (  # noqa: E402
    CASE_SCOPE, SENSORS, MASK, N_SENSORS, N_STAT,
    parse_signal, extract_features, preprocess, compute_sigma,
)

STAT_NAMES = ["mean", "rms", "std", "absmax"]
SENSOR_ABBR_MAP = {"smcAC": "AC", "smcDC": "DC", "vib_table": "vT",
                   "vib_spindle": "vS", "AE_table": "aT", "AE_spindle": "aS"}
NOISE_ALPHA = 0.20     # I8 HPO-best FeatLSTM 채택값
N_EPOCH_SAMPLES = 40    # 매 training epoch 재샘플링을 흉내낸 샘플 수


def build_raw_cases() -> tuple[dict[int, dict], list[str]]:
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)

    sensor_bit_idx = [i for i in range(N_SENSORS) if (MASK >> i) & 1]
    active_flat_idx = [i * N_STAT + j for i in sensor_bit_idx for j in range(N_STAT)]
    active_sensor_abbr = [SENSOR_ABBR_MAP[SENSORS[i]] for i in sensor_bit_idx]

    raw_cache: dict[tuple, np.ndarray] = {}
    for row in proc_clean.itertuples(index=False):
        c, r = int(row.case), int(row.run)
        sr = signal_df[(signal_df["case"] == c) & (signal_df["run"] == r)]
        if sr.empty:
            continue
        sr = sr.iloc[0]
        arrays = {s: parse_signal(sr[s]) for s in SENSORS}
        base_len = min(len(a) for a in arrays.values())
        full = np.concatenate([extract_features(arrays[s][:base_len]) for s in SENSORS])
        raw_cache[(c, r)] = full[active_flat_idx].astype(np.float32)

    cases: dict[int, dict] = {}
    for c in CASE_SCOPE:
        rows = sorted([(int(row.run), raw_cache[(c, int(row.run))])
                      for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
                      if (c, int(row.run)) in raw_cache], key=lambda x: x[0])
        if not rows:
            continue
        runs = np.array([r for r, _ in rows], int)
        raw_mat = np.stack([m for _, m in rows])
        vb = proc_clean[proc_clean["case"] == c].set_index("run").reindex(runs)["VB"].to_numpy()
        cases[c] = {"raw": raw_mat, "runs": runs, "vb": vb}
    return cases, active_sensor_abbr


def plot_case(case_id: int, cases: dict[int, dict], sensor_abbr: list[str], out_dir: Path,
              run_counts: dict[int, int]) -> Path:
    """case_id를 held-out으로 둔 LOCV-정합 σ(train-only 14-case)로 grid 1장을 그려 저장."""
    train_cases = {c: v for c, v in cases.items() if c != case_id}
    sigma = compute_sigma(train_cases, NOISE_ALPHA)   # [16], train-only (LOCV)

    test = cases[case_id]
    raw_clean, runs, vb = test["raw"], test["runs"], test["vb"]
    x = runs.astype(float)
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(4, 4, figsize=(20, 14), sharex=False)
    fig.suptitle(
        f"Feature Noise Augmentation Trajectory — Case {case_id} (L={run_counts[case_id]} runs)\n"
        f"α={NOISE_ALPHA:.2f} (I8 HPO-best FeatLSTM value)  |  σ_f = α · std(train raw[:,f])  "
        f"(computed from the other 14 LOCV-train cases)  |  {N_EPOCH_SAMPLES} epoch-resamples overlaid per feature",
        fontsize=12.5, fontweight="bold", y=1.02,
    )

    for feat_idx in range(len(sensor_abbr) * N_STAT):
        s_idx, t_idx = divmod(feat_idx, N_STAT)
        ax = axes[s_idx][t_idx]

        y_clean = raw_clean[:, feat_idx]
        sigma_val = float(sigma[feat_idx])

        ax.fill_between(x, y_clean - sigma_val, y_clean + sigma_val,
                        color="#3498db", alpha=0.15, linewidth=0, label="±1σ band")
        for _ in range(N_EPOCH_SAMPLES):
            noise = rng.normal(0.0, sigma_val, len(x)).astype(np.float32)
            ax.plot(x, y_clean + noise, color="#3498db", lw=0.5, alpha=0.20, zorder=1)

        ax.plot(x, y_clean, color="black", lw=1.8, zorder=10, label="Clean")
        ax.scatter(x, y_clean, color="black", s=14, zorder=11)

        ax2 = ax.twinx()
        ax2.plot(x, vb, color="lightgray", lw=1.0, ls="--", alpha=0.7)
        ax2.set_ylabel("VB (mm)", fontsize=6, color="gray")
        ax2.tick_params(labelsize=5, colors="gray")
        ax2.spines["right"].set_color("lightgray")

        sensor_name = sensor_abbr[s_idx]
        stat_name = STAT_NAMES[t_idx]
        ax.set_title(f"{sensor_name} · {stat_name}   (σ={sigma_val:.4f})", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Run", fontsize=7)
        ax.set_ylabel("Feature value", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(True, ls=":", alpha=0.4)

    legend_els = [
        mpatches.Patch(facecolor="black", label="Clean trajectory (x_clean)"),
        mpatches.Patch(facecolor="#3498db", alpha=0.5,
                       label=f"{N_EPOCH_SAMPLES} epoch-resampled noisy traces (α={NOISE_ALPHA:.2f})"),
        mpatches.Patch(facecolor="lightgray", label="VB (secondary axis, dashed)"),
    ]
    fig.legend(handles=legend_els, loc="upper right", bbox_to_anchor=(1.0, 1.0),
              fontsize=9, framealpha=0.92)

    fig.tight_layout()
    out_png = out_dir / f"feature_noise_augmentation_trajectory_grid_case{case_id:02d}.png"
    out_svg = out_dir / f"feature_noise_augmentation_trajectory_grid_case{case_id:02d}.svg"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="산출물을 저장할 기존 디렉터리(기본: 2026-07-01_151835_feature_noise_augmentation_trajectory_grid, "
             "즉 원래 Case11 단독 그림이 저장된 디렉터리에 case별 파일을 추가 산출)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or (
        ROOT / "experiments" / "analysis" / "2026-07-01_151835_feature_noise_augmentation_trajectory_grid"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    cases, sensor_abbr = build_raw_cases()
    run_counts = {c: len(v["runs"]) for c, v in cases.items()}
    print(f"Run counts per case: {run_counts}")

    for case_id in sorted(cases):
        out_png = plot_case(case_id, cases, sensor_abbr, out_dir, run_counts)
        print(f"Saved: {out_png}")

    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
