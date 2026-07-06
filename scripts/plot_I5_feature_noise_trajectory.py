"""
I5 Feature Noise Trajectory Visualization

목적: noise augmentation 적용 전후 raw feature 궤적 시각화
  - alpha는 noise_std / feature_std 비율 (분산 아님)
  - alpha=0.15 → noise σ = feature 자연 변동 σ의 15%

출력:
  1. i5_feature_noise_traj_case{N}.png   — 케이스별 4×4 feature grid, 클린 + α별 ±σ band
  2. i5_feature_noise_sigma_profile.png  — 16 feature dim별 σ magnitude (α별 bar)

저장: experiments/analysis/{timestamp}_feature_noise_trajectory/figures/
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── constants (I5_S1과 동일) ───────────────────────────────────────────────────
CASE_SCOPE    = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SENSORS       = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
SENSOR_ABBR   = ["AC", "DC", "vT", "vS", "aT", "aS"]
EXCLUDED_RUNS = {(2, 1), (12, 1)}
THRESH        = 1e6
MASK          = 45          # AC + vT + vS + aS  (binary 101101)
N_SENSORS     = len(SENSORS)
N_STAT        = 4
STAT_NAMES    = ["mean", "rms", "std", "absmax"]
META_FEATURES = ["DOC", "feed", "material"]

# MASK=45 → active sensor indices
ACTIVE_SENSOR_IDX = [i for i in range(N_SENSORS) if (MASK >> i) & 1]  # [0,2,3,5]
ACTIVE_SENSOR_ABBR = [SENSOR_ABBR[i] for i in ACTIVE_SENSOR_IDX]      # AC,vT,vS,aS
F_RAW = len(ACTIVE_SENSOR_IDX) * N_STAT                                 # 16

# feature dim labels: row=sensor, col=stat
FEAT_LABELS = [f"{s}·{t}" for s in ACTIVE_SENSOR_ABBR for t in STAT_NAMES]

# alpha conditions to visualize
ALPHAS = [0.10, 0.15, 0.20, 0.25, 0.30]
ALPHA_COLORS = {
    0.10: "#3498db",   # blue
    0.15: "#27ae60",   # green (FeatLSTM best)
    0.20: "#f39c12",   # orange
    0.25: "#e74c3c",   # red (FeatGRU best)
    0.30: "#9b59b6",   # purple (FeatTCN best)
}
# cases to visualize
VIZ_CASES = [1, 11]     # Case 1: easy(17 runs), Case 11: hard(23 runs)
N_SAMPLES  = 10          # noise realizations per alpha for trajectory overlay

# ── data loading helpers ───────────────────────────────────────────────────────
def parse_signal(value: object) -> np.ndarray:
    arr = np.fromstring(str(value).strip()[1:-1], sep=",", dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    return np.array([arr.mean(), np.sqrt((arr**2).mean()), arr.std(), np.abs(arr).max()])


def preprocess(process: pd.DataFrame) -> pd.DataFrame:
    df = process.copy().sort_values(["case", "run"]).reset_index(drop=True)
    min_run = df.groupby("case")["run"].transform("min")
    df.loc[(df["run"] == min_run) & df["VB"].isna(), "VB"] = 0.0
    df["VB"] = df.groupby("case")["VB"].transform(
        lambda s: s.interpolate(method="index", limit_area="inside"))
    df = df.dropna(subset=["VB"]).reset_index(drop=True)
    mask = df.apply(lambda r: (int(r["case"]), int(r["run"])) in EXCLUDED_RUNS, axis=1)
    return df[~mask].reset_index(drop=True)


def build_raw_cases(signal_df: pd.DataFrame, proc_clean: pd.DataFrame) -> dict:
    sensor_idx = [i * N_STAT + j
                  for i in range(N_SENSORS) if (MASK >> i) & 1
                  for j in range(N_STAT)]
    raw_cache: dict[tuple, np.ndarray] = {}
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
        raw_cache[(c, r)] = full[sensor_idx].astype(np.float32)

    cases: dict[int, dict] = {}
    for c in CASE_SCOPE:
        rows = sorted(
            [(int(row.run), float(row.VB),
              np.array([float(getattr(row, m, 0.0)) for m in META_FEATURES], np.float32))
             for row in proc_clean[proc_clean["case"] == c].itertuples(index=False)
             if (c, int(row.run)) in raw_cache],
            key=lambda x: x[0])
        if not rows:
            continue
        raw_mat = np.stack([raw_cache[(c, r)] for r, _, _ in rows])
        vbs     = np.array([vb for _, vb, _ in rows], np.float32)
        metas   = np.stack([m  for _, _, m in rows])
        run_ids = np.array([r  for r, _, _ in rows], int)
        cases[c] = {"raw": raw_mat, "meta": metas, "vb": vbs,
                    "runs": run_ids, "n_runs": len(rows)}
    return cases


def compute_sigma(train_cases: dict, alpha: float) -> np.ndarray:
    all_raw = np.concatenate([info["raw"] for info in train_cases.values()], axis=0)
    return np.maximum(alpha * np.std(all_raw, axis=0, ddof=1), 1e-8).astype(np.float32)


# ── output dir ────────────────────────────────────────────────────────────────
ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
OUT_DIR = ROOT / f"experiments/analysis/{ts}_feature_noise_trajectory" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output: {OUT_DIR}")

# ── load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
signal_df  = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv",
                         usecols=["case", "run"] + SENSORS)
process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
signal_df  = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
proc_clean = preprocess(process_df)
cases      = build_raw_cases(signal_df, proc_clean)
print(f"Cases built: {len(cases)}")

rng = np.random.default_rng(42)

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Per-case 4×4 feature trajectory with noise bands
# ─────────────────────────────────────────────────────────────────────────────
for viz_case in VIZ_CASES:
    train_cases = {c: v for c, v in cases.items() if c != viz_case}
    test_info   = cases[viz_case]
    raw_clean   = test_info["raw"]          # [L, 16]
    run_ids     = test_info["runs"]         # [L]
    vb          = test_info["vb"]           # [L]
    L           = len(run_ids)

    # compute sigma for each alpha (from leave-one-out train set)
    sigmas = {a: compute_sigma(train_cases, a) for a in ALPHAS}

    fig, axes = plt.subplots(4, 4, figsize=(20, 14), sharex=False)
    fig.suptitle(
        f"Feature Noise Trajectory — Case {viz_case} (L={L} runs)\n"
        f"Noise: ε ~ N(0, (α·σ_feat)²)  |  σ_feat = std of each feature across 14 train cases\n"
        f"α represents noise_std / feature_std ratio  (not variance)",
        fontsize=12, fontweight="bold", y=1.01,
    )

    x = run_ids.astype(float)

    for feat_idx in range(F_RAW):
        s_idx, t_idx = divmod(feat_idx, N_STAT)
        ax = axes[s_idx][t_idx]

        y_clean = raw_clean[:, feat_idx]

        # ── noise bands (±σ) and sample traces per alpha ──────────────────
        for alpha in ALPHAS:
            sigma_val = sigmas[alpha][feat_idx]   # scalar
            color     = ALPHA_COLORS[alpha]

            # ±1σ band around clean (where noise is applied)
            ax.fill_between(x, y_clean - sigma_val, y_clean + sigma_val,
                            alpha=0.12, color=color, linewidth=0)

            # N_SAMPLES individual noisy traces
            for _ in range(N_SAMPLES):
                noise  = rng.normal(0, sigma_val, L).astype(np.float32)
                y_noisy = y_clean + noise
                ax.plot(x, y_noisy, color=color, lw=0.4, alpha=0.25)

        # ── clean trajectory (on top) ──────────────────────────────────────
        ax.plot(x, y_clean, color="black", lw=1.8, zorder=10, label="Clean")
        ax.scatter(x, y_clean, color="black", s=14, zorder=11)

        # secondary y-axis: VB (light gray)
        ax2 = ax.twinx()
        ax2.plot(x, vb, color="lightgray", lw=1.0, ls="--", alpha=0.7)
        ax2.set_ylabel("VB (mm)", fontsize=6, color="gray")
        ax2.tick_params(labelsize=5, colors="gray")
        ax2.spines["right"].set_color("lightgray")

        sensor_name = ACTIVE_SENSOR_ABBR[s_idx]
        stat_name   = STAT_NAMES[t_idx]
        ax.set_title(f"{sensor_name} · {stat_name}", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Run", fontsize=7)
        ax.set_ylabel("Feature value", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(True, ls=":", alpha=0.4)

    # legend
    legend_els = [
        mpatches.Patch(facecolor="black",   label="Clean trajectory"),
        mpatches.Patch(facecolor="lightgray", label="VB (secondary axis, dashed)"),
    ]
    for alpha in ALPHAS:
        label = f"α={alpha:.2f}  (noise σ = {alpha*100:.0f}% of feature σ)"
        if alpha == 0.15:
            label += " ← FeatLSTM best"
        elif alpha == 0.25:
            label += " ← FeatGRU best"
        elif alpha == 0.30:
            label += " ← FeatTCN best"
        legend_els.append(mpatches.Patch(facecolor=ALPHA_COLORS[alpha], alpha=0.5, label=label))

    fig.legend(handles=legend_els, loc="upper right", bbox_to_anchor=(1.0, 1.0),
               fontsize=8, framealpha=0.92)

    fig.tight_layout()
    out_path = OUT_DIR / f"i5_feature_noise_traj_case{viz_case}.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: σ magnitude profile across 16 feature dims (using Case 1 train set)
# ─────────────────────────────────────────────────────────────────────────────
train_cases_c1 = {c: v for c, v in cases.items() if c != 1}
all_raw = np.concatenate([info["raw"] for info in train_cases_c1.values()], axis=0)
feat_std = np.std(all_raw, axis=0, ddof=1)   # [16] — natural variation per feature

fig, axes = plt.subplots(2, 1, figsize=(16, 10))
fig.suptitle(
    "Feature Noise σ Magnitude Profile  (leave-out Case 1 train set)\n"
    "σ_noise = α × σ_feature  |  α = noise_std / feature_std ratio",
    fontsize=12, fontweight="bold",
)

# ── top: absolute σ_noise per feature per alpha ───────────────────────────────
ax = axes[0]
x = np.arange(F_RAW)
bar_w = 0.14
for i, alpha in enumerate(ALPHAS):
    sigma_vals = alpha * feat_std
    offset = (i - len(ALPHAS) / 2 + 0.5) * bar_w
    ax.bar(x + offset, sigma_vals, bar_w,
           color=ALPHA_COLORS[alpha], alpha=0.8,
           label=f"α={alpha:.2f}  (σ_noise = α·σ_feat)")

ax.plot(x, feat_std, "k--o", lw=1.5, ms=4, label="σ_feature (natural variation)", zorder=10)
ax.set_xticks(x)
ax.set_xticklabels(FEAT_LABELS, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Noise σ magnitude (feature units)", fontsize=10)
ax.set_title("Absolute noise magnitude per feature dim", fontsize=11)
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, axis="y", ls=":", alpha=0.4)

# ── bottom: normalized: sigma_noise / sigma_feature = alpha (should all be alpha) ─
# More interesting: show feature_std itself (which determines relative impact of same alpha)
ax2 = axes[1]

# Coefficient of Variation proxy: lower σ_feature → higher relative impact of noise
rel_impact = 1.0 / (feat_std + 1e-8)   # inverse of feature std = relative noise impact
rel_impact_norm = rel_impact / rel_impact.max()

bar_colors = [plt.cm.RdYlGn_r(v) for v in rel_impact_norm]   # red = high relative impact
bars = ax2.bar(x, feat_std, color=bar_colors, alpha=0.85, edgecolor="none")
ax2.set_xticks(x)
ax2.set_xticklabels(FEAT_LABELS, rotation=45, ha="right", fontsize=8)
ax2.set_ylabel("Feature σ (natural variation)", fontsize=10)
ax2.set_title(
    "Natural variation (σ_feature) per dim\n"
    "Color: relative noise sensitivity — red = small σ_feature → noise relatively large",
    fontsize=10,
)
ax2.grid(True, axis="y", ls=":", alpha=0.4)

# colorbar proxy
sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn_r,
                            norm=plt.Normalize(vmin=0, vmax=1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax2, orientation="vertical", fraction=0.015, pad=0.01)
cbar.set_label("Relative noise sensitivity\n(high = feature has small natural variation)", fontsize=8)

fig.tight_layout()
out_path3 = OUT_DIR / "i5_feature_noise_sigma_profile.png"
fig.savefig(out_path3, dpi=140, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path3}")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: α 해석 요약 — 1개 feature 확대 (AC·mean, 가장 대표적)
# ─────────────────────────────────────────────────────────────────────────────
feat_idx_focus = 0   # AC·mean
train_cases_c1 = {c: v for c, v in cases.items() if c != 1}
sigmas_c1 = {a: compute_sigma(train_cases_c1, a) for a in ALPHAS}

raw_c1   = cases[1]["raw"][:, feat_idx_focus]
runs_c1  = cases[1]["runs"]
vb_c1    = cases[1]["vb"]
x_c1     = runs_c1.astype(float)

fig, ax = plt.subplots(figsize=(12, 5))
ax.set_title(
    f"Noise Augmentation 확대 — Case 1, AC·mean feature\n"
    f"α = noise σ / feature σ  (feature σ = {feat_std[feat_idx_focus]:.4f}  in raw units)",
    fontsize=12, fontweight="bold",
)

# bands largest to smallest so smaller bands appear on top
for alpha in reversed(ALPHAS):
    sigma_v = sigmas_c1[alpha][feat_idx_focus]
    color   = ALPHA_COLORS[alpha]
    ax.fill_between(x_c1, raw_c1 - sigma_v, raw_c1 + sigma_v,
                    alpha=0.18, color=color, linewidth=0,
                    label=f"α={alpha:.2f}  ±σ={sigma_v:.4f}  (noise σ/{feat_std[feat_idx_focus]:.4f}={alpha:.2f})")
    # 3 sample traces
    for _ in range(5):
        noise = rng.normal(0, sigma_v, len(x_c1)).astype(np.float32)
        ax.plot(x_c1, raw_c1 + noise, color=color, lw=0.7, alpha=0.4)

ax.plot(x_c1, raw_c1, color="black", lw=2.0, zorder=10, label="Clean feature")
ax.scatter(x_c1, raw_c1, color="black", s=30, zorder=11)

ax.set_xlabel("Run", fontsize=11)
ax.set_ylabel("AC · mean (raw feature value)", fontsize=11)
ax.legend(fontsize=8.5, loc="upper left")
ax.grid(True, ls=":", alpha=0.4)

# annotation: α = noise_std / feature_std
ax.annotate(
    f"α = σ_noise / σ_feature\n≠ variance (variance = α² × σ²_feature)\n"
    f"σ_feature = {feat_std[feat_idx_focus]:.4f}  (std of AC·mean\nacross all 14 train cases)",
    xy=(x_c1[-1], raw_c1[-1]),
    xytext=(-120, -50), textcoords="offset points",
    fontsize=8.5, ha="right",
    bbox=dict(boxstyle="round,pad=0.4", fc="lightyellow", ec="gray", alpha=0.9),
    arrowprops=dict(arrowstyle="->", color="gray"),
)

fig.tight_layout()
out_path4 = OUT_DIR / "i5_feature_noise_zoom_ac_mean.png"
fig.savefig(out_path4, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path4}")

print("\nDone.")
