"""
Per-case RMSE comparison: individual models vs FeatLSTM (B1 & I5)

출력:
  1. heatmap — Δ RMSE = model_rmse - FeatLSTM_rmse (음수=모델 우위, 양수=FeatLSTM 우위)
  2. winner map — 각 케이스에서 FeatLSTM을 이기는 모델 목록 (B1 vs I5 비교)
저장: experiments/analysis/{ts}_per_case_vs_featlstm/figures/
"""
from __future__ import annotations
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "experiments/executions/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"

MODEL_ORDER = [
    "Ridge", "Lasso", "ElasticNet", "PLSR",
    "RandomForest", "XGBoost", "SVR", "GPR",
    "FeatureMLP", "BNN",
    "FeatGRU", "FeatTCN",          # FeatLSTM 제외(기준선)
]
MODEL_TYPE = {
    "Ridge": "Linear", "Lasso": "Linear", "ElasticNet": "Linear", "PLSR": "Linear",
    "RandomForest": "Tree/Kernel", "XGBoost": "Tree/Kernel",
    "SVR": "Tree/Kernel", "GPR": "Tree/Kernel",
    "FeatureMLP": "DL-Tab", "BNN": "DL-Tab",
    "FeatGRU": "DL-Seq", "FeatTCN": "DL-Seq",
}
TYPE_COLORS = {
    "Linear": "#4C9BE8", "Tree/Kernel": "#E87B4C",
    "DL-Tab": "#9B59B6", "DL-Seq": "#27AE60",
}
BEST_ARM = {
    "Ridge": "NoiseAug_a25", "RandomForest": "NoiseAug_a10", "XGBoost": "NoiseAug_a20",
    "SVR": "Baseline", "Lasso": "NoiseAug_a30", "ElasticNet": "NoiseAug_a25",
    "PLSR": "NoiseAug_a30", "GPR": "NoiseAug_a10",
    "FeatureMLP": "NoiseAug_a20", "BNN": "NoiseAug_a25",
    "FeatGRU": "NoiseAug_a25", "FeatLSTM": "NoiseAug_a15", "FeatTCN": "NoiseAug_a30",
}
NON_OBS = {(1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
           (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4)}

# ── load & compute per-case RMSE ──────────────────────────────────────────────
df = pd.read_csv(PREDS)
df["model_name"] = df["model"].str.split("::").str[0]
df["arm"]        = df["model"].str.split("::").str[1]
df["obs"] = df.apply(lambda r: (int(r["case"]), int(r["run"])) not in NON_OBS, axis=1)

def case_rmse(sub):
    obs = sub[sub["obs"]]
    return np.sqrt(((obs["vb_pred"] - obs["vb_true"]) ** 2).mean()) if len(obs) else np.nan

grp = df.groupby(["model", "seed", "case"]).apply(case_rmse, include_groups=False).reset_index()
grp.columns = ["model", "seed", "case", "rmse"]
case_mean = grp.groupby(["model", "case"])["rmse"].mean().reset_index()
case_mean["model_name"] = case_mean["model"].str.split("::").str[0]
case_mean["arm"]        = case_mean["model"].str.split("::").str[1]

CASES = sorted(df["case"].unique())   # [1,2,3,4,5,7,8,9,10,11,12,13,14,15,16]

def get_per_case(model_arm_map: dict[str, str]) -> pd.DataFrame:
    """model → arm 매핑으로 per-case RMSE 피벗 테이블 반환."""
    rows = []
    for m, a in model_arm_map.items():
        sub = case_mean[(case_mean["model_name"] == m) & (case_mean["arm"] == a)]
        for _, r in sub.iterrows():
            rows.append({"model": m, "case": int(r["case"]), "rmse": r["rmse"]})
    return pd.DataFrame(rows).pivot(index="model", columns="case", values="rmse")

# B1 baseline: all models use "Baseline" arm
bl_map  = {m: "Baseline" for m in MODEL_ORDER + ["FeatLSTM"]}
i5_map  = BEST_ARM   # pre-defined best α per model

bl_pivot = get_per_case(bl_map)
i5_pivot = get_per_case(i5_map)

# Δ = model - FeatLSTM (negative = model wins)
def delta_pivot(pivot: pd.DataFrame, ref_model: str) -> pd.DataFrame:
    ref = pivot.loc[ref_model]
    return pivot.drop(index=ref_model) - ref

bl_delta = delta_pivot(bl_pivot, "FeatLSTM").reindex(MODEL_ORDER)
i5_delta = delta_pivot(i5_pivot, "FeatLSTM").reindex(MODEL_ORDER)

# ── output dir ────────────────────────────────────────────────────────────────
ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
OUT = ROOT / f"experiments/analysis/{ts}_per_case_vs_featlstm" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Dual heatmap  B1(Baseline) | I5(Best-α)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(22, 7), sharey=True)
fig.suptitle(
    "Per-case RMSE Δ = Model − FeatLSTM  (음수=모델 우위, 양수=FeatLSTM 우위)\n"
    "Left: B1 Baseline  |  Right: I5 Best-α",
    fontsize=13, fontweight="bold",
)

# symmetric colormap centered at 0
vmax = max(bl_delta.abs().max().max(), i5_delta.abs().max().max())
norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
cmap = plt.cm.RdYlGn_r   # green=model better(negative), red=FeatLSTM better(positive)

model_labels = [f"{m}\n[{MODEL_TYPE[m]}]" for m in MODEL_ORDER]
row_colors   = [TYPE_COLORS[MODEL_TYPE[m]] for m in MODEL_ORDER]

for ax, delta, title, ref_label in [
    (axes[0], bl_delta, "B1 — Baseline arms (FeatLSTM ref=0.0959)", "FeatLSTM BL: 0.0959"),
    (axes[1], i5_delta, "I5 — Best-α arms (FeatLSTM ref=0.0884)",   "FeatLSTM a15: 0.0884"),
]:
    im = ax.imshow(delta.values, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([f"C{c}" for c in CASES], fontsize=9)
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels(model_labels, fontsize=8.5)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Case", fontsize=10)

    # color model-type indicator bars on left
    for i, m in enumerate(MODEL_ORDER):
        ax.add_patch(plt.Rectangle((-0.55, i - 0.5), 0.5, 1.0,
                                   color=TYPE_COLORS[MODEL_TYPE[m]],
                                   transform=ax.transData, clip_on=False))

    # cell annotations
    for i, m in enumerate(MODEL_ORDER):
        for j, c in enumerate(CASES):
            val = delta.loc[m, c]
            if pd.isna(val):
                continue
            txt = f"{val:+.3f}"
            # bold if |delta| > 0.02
            fw = "bold" if abs(val) > 0.02 else "normal"
            # marker for "model wins" cells
            bg = "#00000020" if val < 0 else "none"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=6.5, fontweight=fw,
                    color="black" if abs(val) < vmax * 0.6 else "white")
            if val < 0:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                           fill=False, edgecolor="black",
                                           linewidth=0.8, zorder=5))

    # reference label
    ax.text(0.01, 0.01, ref_label, transform=ax.transAxes,
            fontsize=8, color="navy", ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="navy", alpha=0.8))

cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.015, pad=0.02)
cbar.set_label("ΔRMSE  (model − FeatLSTM)\nGreen=model 우위 / Red=FeatLSTM 우위", fontsize=9)

# type legend
from matplotlib.patches import Patch
leg = [Patch(facecolor=c, label=t) for t, c in TYPE_COLORS.items()]
fig.legend(handles=leg, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, -0.04), framealpha=0.9)

fig.tight_layout()
p = OUT / "per_case_delta_heatmap.png"
fig.savefig(p, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p}")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Win-count bar + Case difficulty overlay
# ─────────────────────────────────────────────────────────────────────────────
bl_wins = (bl_delta < 0).sum(axis=1)   # per model: how many cases beats FeatLSTM (B1)
i5_wins = (i5_delta < 0).sum(axis=1)   # same for I5

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("FeatLSTM을 이기는 케이스 수 & 케이스별 FeatLSTM RMSE", fontsize=13, fontweight="bold")

# ── left: win-count bar chart ─────────────────────────────────────────────────
ax = axes[0]
x = np.arange(len(MODEL_ORDER))
w = 0.38
bars1 = ax.bar(x - w/2, bl_wins.values, w, label="B1 Baseline",
               color=[TYPE_COLORS[MODEL_TYPE[m]] for m in MODEL_ORDER], alpha=0.6,
               edgecolor="gray")
bars2 = ax.bar(x + w/2, i5_wins.values, w, label="I5 Best-α",
               color=[TYPE_COLORS[MODEL_TYPE[m]] for m in MODEL_ORDER], alpha=1.0,
               edgecolor="black", linewidth=0.7)

for b, v in zip(bars1, bl_wins.values):
    if v > 0:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, str(v),
                ha="center", va="bottom", fontsize=8, color="gray")
for b, v in zip(bars2, i5_wins.values):
    if v > 0:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, str(v),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(MODEL_ORDER, rotation=40, ha="right", fontsize=9)
ax.set_ylabel("# Cases where model RMSE < FeatLSTM RMSE", fontsize=10)
ax.set_title("FeatLSTM을 이기는 케이스 수 (15 cases 중)", fontsize=11)
ax.set_ylim(0, 16)
ax.axhline(15, ls=":", color="gray", alpha=0.5)
ax.grid(True, axis="y", ls=":", alpha=0.4)
# legend: color=type, hatch=bl/i5
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
leg = ([Patch(facecolor=c, label=t) for t, c in TYPE_COLORS.items()] +
       [Patch(facecolor="gray",  alpha=0.6, label="B1 Baseline (faded)"),
        Patch(facecolor="black", alpha=0.8, label="I5 Best-α (solid)")])
ax.legend(handles=leg, fontsize=7.5, loc="upper right", ncol=2)

# ── right: per-case FeatLSTM RMSE + model count that beats it ────────────────
ax2 = axes[1]

lstm_bl   = bl_pivot.loc["FeatLSTM", CASES].values
lstm_i5   = i5_pivot.loc["FeatLSTM", CASES].values
n_bl_wins = (bl_delta < 0).sum(axis=0).reindex(CASES).values   # per case: how many models win
n_i5_wins = (i5_delta < 0).sum(axis=0).reindex(CASES).values

x2 = np.arange(len(CASES))
ax2.bar(x2 - 0.2, lstm_bl,  0.38, color="steelblue", alpha=0.6, label="FeatLSTM BL RMSE")
ax2.bar(x2 + 0.2, lstm_i5,  0.38, color="steelblue", alpha=1.0,
        edgecolor="black", linewidth=0.7, label="FeatLSTM a15 RMSE")

ax2b = ax2.twinx()
ax2b.plot(x2, n_bl_wins,  "o--", color="gray",  lw=1.5, ms=6, label="# models > BL")
ax2b.plot(x2, n_i5_wins,  "s-",  color="black", lw=1.5, ms=6, label="# models > I5")
ax2b.set_ylabel("# Models beating FeatLSTM", fontsize=9, color="black")
ax2b.tick_params(labelsize=8)
ax2b.set_ylim(-0.5, 13)

ax2.set_xticks(x2)
ax2.set_xticklabels([f"C{c}" for c in CASES], fontsize=9)
ax2.set_ylabel("FeatLSTM RMSE (per case)", fontsize=10)
ax2.set_title("케이스별 FeatLSTM RMSE & FeatLSTM을 이기는 모델 수", fontsize=11)
ax2.grid(True, axis="y", ls=":", alpha=0.3)

lines1, labs1 = ax2.get_legend_handles_labels()
lines2, labs2 = ax2b.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc="upper left")

fig.tight_layout()
p2 = OUT / "per_case_win_count.png"
fig.savefig(p2, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p2}")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: 케이스별 모든 모델 RMSE 분포 (B1 vs I5), FeatLSTM 강조
# ─────────────────────────────────────────────────────────────────────────────
hard_cases = [1, 8, 12]   # FeatLSTM RMSE ≥ 0.15 in B1

fig, axes = plt.subplots(1, len(hard_cases), figsize=(18, 6))
fig.suptitle("FeatLSTM 취약 케이스 — 전모델 RMSE 비교 (B1 vs I5 Best-α)",
             fontsize=13, fontweight="bold")

all_models_bl  = MODEL_ORDER + ["FeatLSTM"]
all_models_bl_labels = [f"{m}" for m in all_models_bl]

for ax, case in zip(axes, hard_cases):
    rmse_bl  = [bl_pivot.loc[m, case] for m in MODEL_ORDER]
    rmse_i5  = [i5_pivot.loc[m, case] for m in MODEL_ORDER]
    lstm_bl_v = bl_pivot.loc["FeatLSTM", case]
    lstm_i5_v = i5_pivot.loc["FeatLSTM", case]

    x3 = np.arange(len(MODEL_ORDER))
    w3 = 0.38
    colors3 = [TYPE_COLORS[MODEL_TYPE[m]] for m in MODEL_ORDER]
    ax.bar(x3 - w3/2, rmse_bl, w3, color=colors3, alpha=0.55, edgecolor="none",
           label="B1 Baseline")
    ax.bar(x3 + w3/2, rmse_i5, w3, color=colors3, alpha=1.0, edgecolor="black",
           linewidth=0.6, label="I5 Best-α")

    # FeatLSTM reference lines
    ax.axhline(lstm_bl_v, color="steelblue", ls="--", lw=1.8,
               label=f"FeatLSTM BL={lstm_bl_v:.3f}")
    ax.axhline(lstm_i5_v, color="steelblue", ls="-",  lw=1.8,
               label=f"FeatLSTM a15={lstm_i5_v:.3f}")

    # shade region below I5 FeatLSTM (models that win in I5)
    ax.fill_between([-0.6, len(MODEL_ORDER) - 0.4], 0, lstm_i5_v,
                    color="green", alpha=0.05, zorder=0)

    ax.set_xticks(x3)
    ax.set_xticklabels(MODEL_ORDER, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("RMSE (per-case, observed-VB)", fontsize=9)
    ax.set_title(f"Case {case}", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    ax.set_ylim(0, max(max(rmse_bl), lstm_bl_v) * 1.15)
    ax.legend(fontsize=7.5, loc="upper right")

fig.tight_layout()
p3 = OUT / "hard_cases_model_comparison.png"
fig.savefig(p3, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p3}")

# ── text summary ──────────────────────────────────────────────────────────────
print("\n=== 요약: B1 Baseline에서 FeatLSTM을 이기는 케이스 ===")
for m in MODEL_ORDER:
    cases_won = [c for c in CASES if bl_delta.loc[m, c] < 0]
    if cases_won:
        deltas = [f"C{c}({bl_delta.loc[m,c]:+.3f})" for c in cases_won]
        print(f"  {m:14s}: {len(cases_won)} cases — {', '.join(deltas)}")

print("\n=== 요약: I5 Best-α에서 FeatLSTM을 이기는 케이스 ===")
for m in MODEL_ORDER:
    cases_won = [c for c in CASES if i5_delta.loc[m, c] < 0]
    if cases_won:
        deltas = [f"C{c}({i5_delta.loc[m,c]:+.3f})" for c in cases_won]
        print(f"  {m:14s}: {len(cases_won)} cases — {', '.join(deltas)}")

print("\nDone.")
