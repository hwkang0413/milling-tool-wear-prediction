"""
I5_S1 Visualization:
  1. All-model Overlay: RMSE vs α curves (13 models on one canvas) + Baseline vs Best-α bar chart
  2. Per-model Trajectory: 15-case subplot grid, Baseline vs best-α predicted VB
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────
EXEC_DIR = Path(
    "/home/hwkang/manufacturing_data_exercise/02_milling_v2"
    "/experiments/executions/I5/S1/2026-06-26_105338_noise_all_b1"
)
FIG_DIR = EXEC_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

metrics = pd.read_csv(EXEC_DIR / "metrics" / "locv_metrics.csv")
preds   = pd.read_csv(EXEC_DIR / "metrics" / "predictions.csv")

# ── constants ─────────────────────────────────────────────────────────────────
ALPHA_LABELS = ["Baseline", "NoiseAug_a10", "NoiseAug_a15",
                "NoiseAug_a20", "NoiseAug_a25", "NoiseAug_a30"]
ALPHA_VALUES = {
    "Baseline":      0.00,
    "NoiseAug_a10":  0.10,
    "NoiseAug_a15":  0.15,
    "NoiseAug_a20":  0.20,
    "NoiseAug_a25":  0.25,
    "NoiseAug_a30":  0.30,
}

MODEL_ORDER = [
    "Ridge", "Lasso", "ElasticNet", "PLSR",
    "RandomForest", "XGBoost", "SVR", "GPR",
    "FeatureMLP", "BNN",
    "FeatGRU", "FeatLSTM", "FeatTCN",
]
MODEL_TYPE = {
    "Ridge": "Linear", "Lasso": "Linear", "ElasticNet": "Linear", "PLSR": "Linear",
    "RandomForest": "Tree/Kernel", "XGBoost": "Tree/Kernel",
    "SVR": "Tree/Kernel", "GPR": "Tree/Kernel",
    "FeatureMLP": "DL-Tab", "BNN": "DL-Tab",
    "FeatGRU": "DL-Seq", "FeatLSTM": "DL-Seq", "FeatTCN": "DL-Seq",
}
TYPE_COLORS = {
    "Linear":      "#4C9BE8",
    "Tree/Kernel": "#E87B4C",
    "DL-Tab":      "#9B59B6",
    "DL-Seq":      "#27AE60",
}

# ── parse metrics ─────────────────────────────────────────────────────────────
metrics[["model_name", "arm"]] = metrics["model"].str.split("::", expand=True)

def get_arm_row(model, arm):
    return metrics[(metrics["model_name"] == model) & (metrics["arm"] == arm)].iloc[0]

def best_arm(model):
    rows = metrics[metrics["model_name"] == model]
    return rows.loc[rows["rmse_mean"].idxmin(), "arm"]

BEST_ARM = {m: best_arm(m) for m in MODEL_ORDER}

# ─────────────────────────────────────────────────────────────────────────────
# 1.  ALL-MODEL OVERLAY
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle("I5_S1 — Feature Noise Augmentation: All B1 Statistical Models",
             fontsize=14, fontweight="bold", y=1.01)

# ── 1a. RMSE vs α line plot ───────────────────────────────────────────────────
ax = axes[0]
for model in MODEL_ORDER:
    mtype = MODEL_TYPE[model]
    base_color = TYPE_COLORS[mtype]
    xs, ys, es = [], [], []
    for arm in ALPHA_LABELS:
        row = get_arm_row(model, arm)
        xs.append(ALPHA_VALUES[arm])
        ys.append(row["rmse_mean"])
        es.append(row["rmse_std"])
    # use lighter shade for non-DL-Seq models so DL-Seq stands out
    lw = 2.0 if MODEL_TYPE[model] == "DL-Seq" else 1.2
    alpha_line = 1.0 if MODEL_TYPE[model] == "DL-Seq" else 0.6
    ax.plot(xs, ys, "o-", color=base_color, lw=lw, alpha=alpha_line,
            label=f"{model} [{mtype}]", markersize=4)

# legend by type only (deduplicate)
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], color=c, lw=2, label=t)
           for t, c in TYPE_COLORS.items()]
ax.legend(handles=handles, loc="upper right", fontsize=8, title="Model Type",
          title_fontsize=8)
# per-model legend as text annotation on right
for model in MODEL_ORDER:
    row = get_arm_row(model, BEST_ARM[model])
    ax.annotate(model, xy=(ALPHA_VALUES[BEST_ARM[model]], row["rmse_mean"]),
                xytext=(3, 0), textcoords="offset points",
                fontsize=6, color=TYPE_COLORS[MODEL_TYPE[model]], va="center")

ax.set_xlabel("Noise Level α", fontsize=11)
ax.set_ylabel("RMSE (observed-VB-only)", fontsize=11)
ax.set_title("RMSE vs α — All 13 Models", fontsize=12)
ax.set_xticks([0.00, 0.10, 0.15, 0.20, 0.25, 0.30])
ax.set_xticklabels(["BL\n(0)", "a10\n(0.10)", "a15\n(0.15)",
                     "a20\n(0.20)", "a25\n(0.25)", "a30\n(0.30)"])
ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
ax.grid(True, which="major", ls="--", alpha=0.4)
ax.grid(True, which="minor", ls=":", alpha=0.2)

# ── 1b. Baseline vs Best-α bar chart ─────────────────────────────────────────
ax2 = axes[1]
n = len(MODEL_ORDER)
x = np.arange(n)
w = 0.35

bl_rmse   = [get_arm_row(m, "Baseline")["rmse_mean"] for m in MODEL_ORDER]
bl_std    = [get_arm_row(m, "Baseline")["rmse_std"]  for m in MODEL_ORDER]
best_rmse = [get_arm_row(m, BEST_ARM[m])["rmse_mean"] for m in MODEL_ORDER]
best_std  = [get_arm_row(m, BEST_ARM[m])["rmse_std"]  for m in MODEL_ORDER]
bar_colors = [TYPE_COLORS[MODEL_TYPE[m]] for m in MODEL_ORDER]

b1 = ax2.bar(x - w/2, bl_rmse, w, yerr=bl_std, capsize=3,
             color="lightgray", edgecolor="gray", label="Baseline", zorder=3)
b2 = ax2.bar(x + w/2, best_rmse, w, yerr=best_std, capsize=3,
             color=bar_colors, edgecolor="none", label="Best-α", zorder=3, alpha=0.85)

# improvement % annotation
for i, (bl, best) in enumerate(zip(bl_rmse, best_rmse)):
    pct = (best - bl) / bl * 100
    col = "#c0392b" if pct > 0 else "#27ae60"
    ax2.text(x[i] + w/2, best + best_std[i] + 0.003,
             f"{pct:+.1f}%", ha="center", va="bottom",
             fontsize=6.5, color=col, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(MODEL_ORDER, rotation=40, ha="right", fontsize=8)
ax2.set_ylabel("RMSE (observed-VB-only)", fontsize=11)
ax2.set_title("Baseline vs Best-α RMSE (with Δ%)", fontsize=12)
ax2.grid(True, axis="y", ls="--", alpha=0.4, zorder=0)
ax2.set_ylim(0, max(bl_rmse) * 1.18)

# type color legend patches
from matplotlib.patches import Patch
legend_els = [Patch(facecolor="lightgray", edgecolor="gray", label="Baseline")]
legend_els += [Patch(facecolor=c, label=t) for t, c in TYPE_COLORS.items()]
ax2.legend(handles=legend_els, fontsize=8, loc="upper right")

fig.tight_layout()
out_path = FIG_DIR / "i5_s1_overlay_all_models.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  PER-MODEL TRAJECTORY PLOTS
# ─────────────────────────────────────────────────────────────────────────────
CASES = sorted(preds["case"].unique())   # [1,2,3,4,5,7,8,9,10,11,12,13,14,15,16]
N_CASES = len(CASES)                     # 15
NCOLS = 5
NROWS = 3                                # 15 cases = 3×5

def mean_pred(df_sub):
    """Average vb_pred across seeds for a (model, case, run) triple."""
    return df_sub.groupby(["case", "run"], sort=False).agg(
        vb_true=("vb_true", "first"),
        vb_pred=("vb_pred", "mean"),
        observed=("observed", "first"),
    ).reset_index()

for model in MODEL_ORDER:
    best = BEST_ARM[model]
    bl_key   = f"{model}::Baseline"
    best_key = f"{model}::{best}"

    df_bl   = mean_pred(preds[preds["model"] == bl_key])
    df_best = mean_pred(preds[preds["model"] == best_key])

    mtype = MODEL_TYPE[model]
    mc    = TYPE_COLORS[mtype]

    bl_rmse_val   = get_arm_row(model, "Baseline")["rmse_mean"]
    best_rmse_val = get_arm_row(model, best)["rmse_mean"]
    pct_imp = (best_rmse_val - bl_rmse_val) / bl_rmse_val * 100

    fig, axes = plt.subplots(NROWS, NCOLS,
                             figsize=(18, 10), sharey=False)
    fig.suptitle(
        f"{model}  [{mtype}] — VB Prediction Trajectory (I5_S1 Feature Noise Aug)\n"
        f"Baseline RMSE={bl_rmse_val:.4f}  →  Best ({best}) RMSE={best_rmse_val:.4f}"
        f"  ({pct_imp:+.1f}%)",
        fontsize=12, fontweight="bold", y=1.01,
    )

    for idx, case in enumerate(CASES):
        r, c = divmod(idx, NCOLS)
        ax = axes[r][c]

        sub_bl   = df_bl[df_bl["case"] == case].sort_values("run")
        sub_best = df_best[df_best["case"] == case].sort_values("run")

        runs = sub_bl["run"].values
        vb_true = sub_bl["vb_true"].values
        obs_mask = sub_bl["observed"].values

        # ground truth
        ax.plot(runs, vb_true, color="black", lw=1.5, zorder=5, label="Ground Truth")

        # Baseline prediction
        y_bl = sub_bl["vb_pred"].values
        # observed: solid filled; interpolated: open gray
        obs_r  = runs[obs_mask];   obs_y  = y_bl[obs_mask]
        int_r  = runs[~obs_mask];  int_y  = y_bl[~obs_mask]
        ax.plot(runs, y_bl, "--", color="steelblue", lw=1.0, alpha=0.7, zorder=3)
        ax.scatter(obs_r, obs_y, s=18, color="steelblue", zorder=4)
        if len(int_r):
            ax.scatter(int_r, int_y, s=18, facecolors="none",
                       edgecolors="steelblue", alpha=0.6, zorder=4)

        # Best-α prediction
        y_best = sub_best["vb_pred"].values
        obs_mask2 = sub_best["observed"].values
        obs_r2  = runs[obs_mask2];  obs_y2  = y_best[obs_mask2]
        int_r2  = runs[~obs_mask2]; int_y2  = y_best[~obs_mask2]
        ax.plot(runs, y_best, "-", color=mc, lw=1.5, alpha=0.9, zorder=3)
        ax.scatter(obs_r2, obs_y2, s=18, color=mc, zorder=4)
        if len(int_r2):
            ax.scatter(int_r2, int_y2, s=18, facecolors="none",
                       edgecolors=mc, alpha=0.6, zorder=4)

        # case-level RMSE per arm (observed only)
        def case_rmse(sub):
            obs = sub[sub["observed"]]
            if len(obs) == 0:
                return float("nan")
            return np.sqrt(np.mean((obs["vb_pred"].values - obs["vb_true"].values) ** 2))

        r_bl   = case_rmse(sub_bl)
        r_best = case_rmse(sub_best)
        ax.set_title(f"Case {case}  BL:{r_bl:.3f} → {best}:{r_best:.3f}",
                     fontsize=7.5)
        ax.set_xlabel("Run", fontsize=7)
        ax.set_ylabel("VB (mm)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(True, ls=":", alpha=0.4)

    # unified legend on last axes
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_els = [
        Line2D([0], [0], color="black",      lw=1.5, label="Ground Truth"),
        Line2D([0], [0], color="steelblue",  lw=1.0, ls="--", label="Baseline pred"),
        Line2D([0], [0], color=mc,           lw=1.5, label=f"Best ({best}) pred"),
        Line2D([0], [0], color="black", marker="o", ls="none", ms=5, label="Observed"),
        Line2D([0], [0], color="black", marker="o", ls="none", ms=5,
               mfc="none", label="Interpolated VB"),
    ]
    # place legend outside on top-right
    fig.legend(handles=legend_els, loc="upper right", bbox_to_anchor=(1.0, 1.0),
               fontsize=8, ncol=1, framealpha=0.9)

    fig.tight_layout()
    out_path2 = FIG_DIR / f"i5_s1_{model.lower()}_trajectories.png"
    fig.savefig(out_path2, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path2}")

print("\nAll figures done.")
