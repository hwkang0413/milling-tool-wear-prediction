"""Feature Noise Augmentation method illustration (for ICTC2026 methodology figures).

Explains the noise augmentation mechanism shared across this project (I5~I17):
  1. sigma_f = max(alpha * std(train_raw_features[:, f]), eps)  -- computed from train
     cases only (per LOCV fold, no leakage)
  2. every training epoch: x_noisy = x_clean + N(0, sigma_f^2)  -- freshly resampled
  3. delta = x_noisy - x_noisy[first run]  -- delta computed on the noisy values
  4. concat(delta, meta) -> RNN input
  5. at test time: no noise, x_clean used deterministically

Output: left = conceptual flowchart, right = concrete numeric example (single feature,
epoch-resampled noise cloud).
Saved to: experiments/analysis/{ts}_feature_noise_augmentation_schematic/figures/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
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

NOISE_ALPHA_EXAMPLE = 0.20   # value actually adopted by I8 HPO-best FeatLSTM
FOCUS_SENSOR = "smcAC"
FOCUS_STAT_IDX = 0            # mean
FOCUS_CASE = 1
N_EPOCH_SAMPLES = 40          # number of resampled epochs shown in the cloud


def box(ax, xy, w, h, text, fc="#eaf2fb", ec="#2c3e50", fontsize=9.5, weight="normal"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                       linewidth=1.3, edgecolor=ec, facecolor=fc, mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
           fontsize=fontsize, fontweight=weight, wrap=True)
    return (x + w / 2, y), (x + w / 2, y + h), (x, y + h / 2), (x + w, y + h / 2)


def arrow(ax, p0, p1, color="#2c3e50", style="-|>", lw=1.4, ls="solid"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=14,
                        linewidth=lw, color=color, linestyle=ls)
    ax.add_patch(a)


def build_flowchart(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15.5)
    ax.axis("off")
    ax.set_title("Feature Noise Augmentation — Algorithm Flow", fontsize=13, fontweight="bold", pad=10)

    # 0. raw signal
    (b0, t0, l0, r0) = box(ax, (2.5, 13.7), 5, 1.3,
                           "Raw sensor signal (per run)\nAC · vT · vS · aS", fc="#f4f6f7")
    # 1. feature extraction
    (b1, t1, l1, r1) = box(ax, (2.5, 11.9), 5, 1.3,
                           "Feature extraction\nmean / rms / std / absmax (per sensor)", fc="#f4f6f7")
    arrow(ax, b0, t1)

    ax.text(5, 11.55, "LOCV: 1 of 15 cases held out (test), 14 used for train", ha="center",
           fontsize=8, style="italic", color="#555")

    # left = train branch, right = test branch
    (bt, tt, lt, rt) = box(ax, (0.3, 9.7), 4.0, 1.3,
                           "[TRAIN] 14-case raw features", fc="#eaf6ec", ec="#27ae60")
    (bs, ts, ls, rs) = box(ax, (5.7, 9.7), 4.0, 1.3,
                           "[TEST] held-out case raw features", fc="#fdecea", ec="#c0392b")
    arrow(ax, l1, tt, color="#27ae60")
    arrow(ax, r1, ts, color="#c0392b")

    # sigma computation (train only)
    (bsig, tsig, lsig, rsig) = box(ax, (0.3, 7.8), 4.0, 1.5,
                                   "σ_f = max(α·std(train raw[:,f]), ε)\n(per feature, train-only statistics)",
                                   fc="#eaf6ec", ec="#27ae60", fontsize=8.7)
    arrow(ax, bt, tsig, color="#27ae60")

    # noise injection (train only, every epoch)
    (bn, tn, ln, rn) = box(ax, (0.3, 5.8), 4.0, 1.5,
                           "Resampled every training epoch:\nx_noisy = x_clean + N(0, σ_f²)",
                           fc="#eaf6ec", ec="#27ae60", fontsize=8.7)
    arrow(ax, bsig, tn, color="#27ae60")
    ax.annotate("", xy=(0.32, 6.55), xytext=(2.3, 9.7),
               arrowprops=dict(arrowstyle="-|>", color="#27ae60", ls=(0, (3, 2)), lw=1.0,
                               connectionstyle="arc3,rad=-0.3"))

    # test: no noise
    (bnt, tnt, lnt, rnt) = box(ax, (5.7, 6.6), 4.0, 1.0,
                               "No noise (deterministic)\nx_clean used as-is", fc="#fdecea", ec="#c0392b",
                               fontsize=8.7)
    arrow(ax, bs, tnt, color="#c0392b")

    # delta transform (shared)
    (bd, td, ld, rd) = box(ax, (2.5, 3.9), 5, 1.3,
                           "Δ = x_(noisy or clean) − x[first run]\n(normalize as within-case relative change)",
                           fc="#f4f6f7")
    arrow(ax, bn, ld, color="#27ae60")
    arrow(ax, bnt, rd, color="#c0392b")

    # concat meta
    (bm, tm, lm, rm) = box(ax, (2.5, 2.1), 5, 1.3,
                           "concat(Δ, meta[DOC/feed/material])\n→ RNN input", fc="#f4f6f7")
    arrow(ax, bd, tm)

    # RNN
    (br, tr, lr, rr) = box(ax, (2.5, 0.3), 5, 1.3,
                           "FeatLSTM / GRU / TCN → VB prediction", fc="#eef2fb", ec="#2c3e50", weight="bold")
    arrow(ax, bm, tr)

    legend_els = [
        mpatches.Patch(facecolor="#eaf6ec", edgecolor="#27ae60", label="Train-only path (noise resampled every epoch)"),
        mpatches.Patch(facecolor="#fdecea", edgecolor="#c0392b", label="Test path (no noise, deterministic)"),
    ]
    ax.legend(handles=legend_els, loc="upper center", bbox_to_anchor=(0.5, -0.02),
             fontsize=8.3, framealpha=0.9, ncol=1)


def build_numeric_example(ax, feat_std: float, sigma_alpha: float, clean_vals: np.ndarray,
                          runs: np.ndarray, rng: np.random.Generator):
    ax.set_title(
        f"Concrete example — Case {FOCUS_CASE}, {FOCUS_SENSOR}·{STAT_NAMES[FOCUS_STAT_IDX]}\n"
        f"α={NOISE_ALPHA_EXAMPLE:.2f} (I8 HPO-best FeatLSTM value)  →  σ={sigma_alpha:.4f} "
        f"({NOISE_ALPHA_EXAMPLE*100:.0f}% of feature's natural σ={feat_std:.4f})",
        fontsize=10.5, fontweight="bold",
    )
    x = runs.astype(float)

    # per-epoch resampled cloud
    for _ in range(N_EPOCH_SAMPLES):
        noise = rng.normal(0.0, sigma_alpha, len(x))
        ax.plot(x, clean_vals + noise, color="#3498db", lw=0.6, alpha=0.18, zorder=1)

    ax.fill_between(x, clean_vals - sigma_alpha, clean_vals + sigma_alpha,
                    color="#3498db", alpha=0.15, label="±1σ band")
    ax.plot(x, clean_vals, color="black", lw=2.2, zorder=10, label="Clean feature (x_clean)")
    ax.scatter(x, clean_vals, color="black", s=26, zorder=11)

    ax.set_xlabel("Run", fontsize=10)
    ax.set_ylabel(f"{FOCUS_SENSOR}·{STAT_NAMES[FOCUS_STAT_IDX]} (raw)", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, ls=":", alpha=0.4)

    ax.annotate(
        f"Freshly sampled from N(0, σ²)\nat every training epoch\n"
        f"({N_EPOCH_SAMPLES} epochs overlaid = faint blue lines)\n\n"
        f"Purpose: regularize against feature-space\noverfitting on a small 15-case dataset",
        xy=(x[-1], clean_vals[-1]), xytext=(-150, 10), textcoords="offset points",
        fontsize=8.3, ha="left",
        bbox=dict(boxstyle="round,pad=0.4", fc="lightyellow", ec="gray", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="gray"),
    )


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / "experiments" / "analysis" / f"{ts}_feature_noise_augmentation_schematic"
    out_dir.mkdir(parents=True, exist_ok=True)

    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)

    sensor_idx_map = {s: i for i, s in enumerate(SENSORS)}
    focus_flat_idx = sensor_idx_map[FOCUS_SENSOR] * N_STAT + FOCUS_STAT_IDX
    sensor_bit_idx = [i for i in range(N_SENSORS) if (MASK >> i) & 1]
    active_flat_idx = [i * N_STAT + j for i in sensor_bit_idx for j in range(N_STAT)]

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
        raw_cache[(c, r)] = full.astype(np.float32)

    def case_matrix(c: int) -> tuple[np.ndarray, np.ndarray]:
        rows = sorted([(int(row.run), raw_cache[(c, int(row.run))])
                      for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
                      if (c, int(row.run)) in raw_cache], key=lambda x: x[0])
        runs = np.array([r for r, _ in rows], int)
        mat = np.stack([m for _, m in rows])
        return runs, mat

    train_cases = {}
    for c in CASE_SCOPE:
        if c == FOCUS_CASE:
            continue
        _, mat = case_matrix(c)
        train_cases[c] = {"raw": mat[:, active_flat_idx]}
    sigma_active = compute_sigma(train_cases, NOISE_ALPHA_EXAMPLE)
    active_pos = active_flat_idx.index(focus_flat_idx)
    sigma_focus = float(sigma_active[active_pos])
    feat_std_focus = sigma_focus / NOISE_ALPHA_EXAMPLE

    runs_focus, mat_focus = case_matrix(FOCUS_CASE)
    clean_focus = mat_focus[:, focus_flat_idx]

    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)
    ax_flow = fig.add_subplot(gs[0, 0])
    ax_num = fig.add_subplot(gs[0, 1])

    build_flowchart(ax_flow)
    build_numeric_example(ax_num, feat_std_focus, sigma_focus, clean_focus, runs_focus, rng)

    fig.suptitle("Feature Noise Augmentation Method (shared mechanism, I5~I17)",
                fontsize=15, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    out_png = out_dir / "feature_noise_augmentation_schematic.png"
    out_svg = out_dir / "feature_noise_augmentation_schematic.svg"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_png}")
    print(f"Saved: {out_svg}")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
