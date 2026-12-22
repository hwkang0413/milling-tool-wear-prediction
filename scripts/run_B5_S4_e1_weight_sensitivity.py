#!/usr/bin/env python3
"""B5_S4: E1 static-seq weight sensitivity analysis (post-hoc).

E1(w) = w * y_seq + (1 - w) * y_other_mean
  y_seq        = mean(FeatGRU, FeatLSTM)
  y_other_mean = mean(XGBoost, RandomForest, SVR)

B5_S1 seed-averaged predictions.csv를 재사용해 w_seq를 0.9→0.1 (step=0.1, 9점)로
바꾸며 observed-VB macro-RMSE 변화를 분석한다. 재학습 없이 사후 집계만 수행.

비교 기준:
  w=0.70 — B5_S1 현재 E1 (0.7/0.3)
  E0_mean — 5-model equal average (w=0.4, y_seq share = 2/5 = 0.40)
  E2_id_swe — adaptive ID-SWE (B5_S1 best)

산출물:
  sensitivity_table.csv       : w_seq / rmse / delta_vs_07 / per-case rmse
  01_sensitivity_curve.png    : w_seq vs RMSE (현재·최적 강조)
  02_percase_heatmap.png      : case별 RMSE × w_seq heatmap
  03_trajectory_compare.png   : best_w vs w=0.70 trajectory (3×5 grid)
  04_percase_bar.png          : 선택 w별 case별 RMSE 막대

Output: experiments/executions/B5/S4/{timestamp}_e1_weight_sensitivity/
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── 설정 ────────────────────────────────────────────────────────────────────
PRED_CSV = (ROOT / "experiments/executions/B5/S1"
            / "2026-06-23_150438_id_swe/metrics/predictions.csv")

W_GRID    = [round(w, 1) for w in np.arange(0.9, 0.09, -0.1)]  # [0.9, 0.8, ..., 0.1]
W_CURRENT = 0.7                                                   # B5_S1 현재값
NON_OBSERVED_RUNS = {
    (1,2),(1,3),(1,5),(1,16),(2,6),(8,4),(11,7),(11,14),(11,17),
    (12,4),(12,10),(13,1),(13,2),(14,1),(14,5),(15,1),(16,1),(16,2),(16,4),
}


# ── 평가 유틸 ──────────────────────────────────────────────────────────────
def macro_rmse_per_case(df: pd.DataFrame, pred_col: str) -> dict[int, float]:
    """observed-VB-only per-case RMSE."""
    obs = df[df["observed"]].copy()
    return {
        int(c): float(np.sqrt(np.mean((g["y_true"] - g[pred_col]) ** 2)))
        for c, g in obs.groupby("case") if len(g)
    }


def macro_rmse(per_case: dict[int, float]) -> float:
    return float(np.mean(list(per_case.values()))) if per_case else float("nan")


# ── 메인 ────────────────────────────────────────────────────────────────────
def main() -> None:
    ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/B5/S4" / f"{ts}_e1_weight_sensitivity"
    for sub in ["metrics", "figures"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PRED_CSV)
    # y_seq / y_other 계산
    df["y_seq"]   = (df["FeatGRU_pred"] + df["FeatLSTM_pred"]) / 2.0
    df["y_other"] = (df["XGBoost_pred"] + df["RandomForest_pred"] + df["SVR_pred"]) / 3.0

    # 각 w_seq별 E1(w) 컬럼 생성 + RMSE
    results: list[dict] = []
    per_case_rmse: dict[float, dict[int, float]] = {}

    for w in W_GRID:
        col = f"E1_w{int(round(w*10))}"
        df[col] = w * df["y_seq"] + (1.0 - w) * df["y_other"]
        pc = macro_rmse_per_case(df, col)
        per_case_rmse[w] = pc
        results.append({"w_seq": w, "rmse": macro_rmse(pc), **{f"case_{c}": v for c, v in pc.items()}})

    res_df = pd.DataFrame(results).sort_values("w_seq")
    res_df["delta_vs_07"] = res_df["rmse"] - res_df.loc[res_df["w_seq"] == W_CURRENT, "rmse"].iloc[0]
    res_df.to_csv(out / "metrics" / "sensitivity_table.csv", index=False)

    # 기준값 RMSE
    rmse_07  = float(res_df.loc[res_df["w_seq"] == W_CURRENT, "rmse"].iloc[0])
    best_w   = float(res_df.loc[res_df["rmse"].idxmin(), "w_seq"])
    rmse_best = float(res_df["rmse"].min())

    # E0 mean / E2 ID-SWE baseline
    pc_e0 = macro_rmse_per_case(df, "E0_mean_pred")
    pc_e2 = macro_rmse_per_case(df, "E2_id_swe_mean_pred")
    rmse_e0 = macro_rmse(pc_e0)
    rmse_e2 = macro_rmse(pc_e2)

    print("=" * 55)
    print(f"  E1 static-seq weight sensitivity (post-hoc)")
    print(f"  source: {PRED_CSV.relative_to(ROOT)}")
    print("=" * 55)
    print(f"{'w_seq':>6}  {'RMSE':>10}  {'Δ vs 0.7':>10}")
    print("-" * 32)
    for _, row in res_df.sort_values("w_seq", ascending=False).iterrows():
        marker = " ◀ current" if row["w_seq"] == W_CURRENT else (" ★ best" if row["w_seq"] == best_w else "")
        print(f"  {row['w_seq']:.1f}    {row['rmse']:.6f}   {row['delta_vs_07']:+.6f}{marker}")
    print("-" * 32)
    print(f"  E0_mean          {rmse_e0:.6f}   {rmse_e0 - rmse_07:+.6f}  (equal-weight)")
    print(f"  E2_id_swe        {rmse_e2:.6f}   {rmse_e2 - rmse_07:+.6f}  (adaptive)")
    print(f"\n  best: w_seq={best_w:.1f}  RMSE={rmse_best:.6f}  Δ={rmse_best - rmse_07:+.6f} vs 0.7")

    cases = sorted(per_case_rmse[W_GRID[0]].keys())

    # ── Fig 1: sensitivity curve ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ws = res_df["w_seq"].tolist()
    rm = res_df["rmse"].tolist()
    ax.plot(ws, rm, "-o", color="#1f77b4", lw=2, markersize=7, zorder=4, label="E1(w) RMSE")
    ax.axhline(rmse_e0, ls="--", color="#2ca02c", lw=1.4, label=f"E0_mean  {rmse_e0:.4f}")
    ax.axhline(rmse_e2, ls=":",  color="#9467bd", lw=1.5, label=f"E2_id_swe  {rmse_e2:.4f}")
    ax.axvline(W_CURRENT, ls="-", color="gray", lw=1.0, alpha=0.7, label=f"current w={W_CURRENT}")
    # best w marker
    ax.scatter([best_w], [rmse_best], s=120, zorder=6, color="#d62728",
               marker="*", label=f"best w={best_w:.1f}  {rmse_best:.4f}")
    # annotate each point
    for w_v, r_v in zip(ws, rm):
        ax.text(w_v, r_v + 0.0008, f"{r_v:.4f}", ha="center", fontsize=7.5, color="#1f77b4")
    ax.set_xlabel("w_seq  (E1 = w·y_seq + (1-w)·y_other)", fontsize=11)
    ax.set_ylabel("Observed-VB macro RMSE", fontsize=11)
    ax.set_title("B5_S4: E1 static-seq weight sensitivity", fontsize=13)
    ax.set_xticks(W_GRID)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_sensitivity_curve.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figures" / "01_sensitivity_curve.svg", bbox_inches="tight")
    plt.close(fig)

    # ── Fig 2: per-case RMSE heatmap (case × w_seq) ───────────────────────
    case_mat = np.array([[per_case_rmse[w].get(c, np.nan) for w in W_GRID] for c in cases])
    fig2, ax2 = plt.subplots(figsize=(11, 6))
    im = ax2.imshow(case_mat, aspect="auto", cmap="RdYlGn_r", vmin=0.0)
    ax2.set_xticks(range(len(W_GRID))); ax2.set_xticklabels([f"{w:.1f}" for w in W_GRID])
    ax2.set_yticks(range(len(cases))); ax2.set_yticklabels([f"Case {c}" for c in cases])
    ax2.set_xlabel("w_seq"); ax2.set_title("B5_S4: Per-case RMSE × w_seq (RdYlGn_r: red=high RMSE)", fontsize=12)
    for i, c in enumerate(cases):
        for j, w in enumerate(W_GRID):
            v = case_mat[i, j]
            if not np.isnan(v):
                ax2.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                         color="white" if v > 0.18 else "black")
    fig2.colorbar(im, ax=ax2, shrink=0.8, label="RMSE")
    # highlight current & best w columns
    cur_idx  = W_GRID.index(W_CURRENT)
    best_idx = W_GRID.index(best_w)
    for idx, col_label, c in [(cur_idx, f"w={W_CURRENT}", "steelblue"),
                               (best_idx, f"best w={best_w}", "crimson")]:
        ax2.axvline(idx, color=c, lw=2.5, alpha=0.6, label=col_label)
    ax2.legend(loc="upper right", fontsize=9)
    fig2.tight_layout()
    fig2.savefig(out / "figures" / "02_percase_heatmap.png", dpi=150, bbox_inches="tight")
    fig2.savefig(out / "figures" / "02_percase_heatmap.svg", bbox_inches="tight")
    plt.close(fig2)

    # ── Fig 3: trajectory compare — best_w vs w=0.7 (3×5 grid) ───────────
    col_best = f"E1_w{int(round(best_w*10))}"
    col_07   = f"E1_w{int(round(W_CURRENT*10))}"
    ncols, nrows = 5, 3
    fig3, axes3 = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), squeeze=False)
    for idx, c in enumerate(cases):
        ax = axes3[idx // ncols][idx % ncols]
        d  = df[df["case"] == c].sort_values("run")
        runs = d["run"].to_numpy(int)
        obs  = d["observed"].to_numpy(bool)
        yt   = d["y_true"].to_numpy(float)
        ax.plot(runs, d[col_best], "-", color="#d62728", lw=1.4, label=f"w={best_w:.1f} (best)", zorder=4)
        ax.plot(runs, d[col_07],   "--", color="#1f77b4", lw=1.2, alpha=0.85, label=f"w=0.7 (cur)", zorder=3)
        ax.plot(runs[obs],  yt[obs],  "k-", lw=1.0, marker="o", ms=4, zorder=5, label="VB true")
        ax.scatter(runs[~obs], yt[~obs], facecolors="none", edgecolors="gray", s=22, zorder=5,
                   label="Interpolated VB")
        r_best = per_case_rmse[best_w].get(c, np.nan)
        r_07   = per_case_rmse[W_CURRENT].get(c, np.nan)
        ax.set_title(f"Case {c}  Δ={r_best-r_07:+.3f}", fontsize=9)
        ax.set_xlabel("run"); ax.set_ylabel("VB"); ax.tick_params(labelsize=8)
    for j in range(len(cases), nrows * ncols):
        axes3[j // ncols][j % ncols].axis("off")
    h, l = axes3[0][0].get_legend_handles_labels()
    fig3.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, frameon=False)
    fig3.suptitle(f"B5_S4: trajectory — best w={best_w:.1f} vs current w=0.7  (title: ΔRMSE)", y=0.99, fontsize=12)
    fig3.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig3.savefig(out / "figures" / "03_trajectory_compare.png", dpi=140, bbox_inches="tight")
    fig3.savefig(out / "figures" / "03_trajectory_compare.svg", bbox_inches="tight")
    plt.close(fig3)

    # ── Fig 4: per-case bar — highlight 3 selected w values ───────────────
    sel_ws = sorted({0.9, W_CURRENT, best_w, 0.5, 0.1} & set(W_GRID))
    x = np.arange(len(cases))
    width = 0.8 / len(sel_ws)
    tab_colors = plt.cm.tab10(np.linspace(0, 0.5, len(sel_ws)))
    fig4, ax4 = plt.subplots(figsize=(13, 5))
    for i, w in enumerate(sel_ws):
        vals = [per_case_rmse[w].get(c, np.nan) for c in cases]
        style = dict(lw=2 if w == best_w else 0.8, edgecolor="black" if w == best_w else "none")
        ax4.bar(x + i*width, vals, width, color=tab_colors[i],
                label=f"w={w:.1f}" + (" ★" if w == best_w else (" ◀cur" if w == W_CURRENT else "")),
                **style, alpha=0.85)
    ax4.set_xticks(x + width * (len(sel_ws)-1) / 2)
    ax4.set_xticklabels([f"Case {c}" for c in cases], rotation=30, ha="right")
    ax4.set_ylabel("Observed-VB RMSE"); ax4.set_title("B5_S4: Per-case RMSE for selected w_seq values")
    ax4.legend(fontsize=9); ax4.grid(axis="y", alpha=0.3)
    fig4.tight_layout()
    fig4.savefig(out / "figures" / "04_percase_bar.png", dpi=150, bbox_inches="tight")
    fig4.savefig(out / "figures" / "04_percase_bar.svg", bbox_inches="tight")
    plt.close(fig4)

    summary = {
        "experiment": "B5_S4_e1_weight_sensitivity",
        "source_predictions": str(PRED_CSV),
        "w_grid": W_GRID,
        "w_current": W_CURRENT,
        "rmse_current": rmse_07,
        "best_w": best_w,
        "rmse_best": rmse_best,
        "delta_best_vs_current": rmse_best - rmse_07,
        "rmse_e0_mean": rmse_e0,
        "rmse_e2_id_swe": rmse_e2,
        "sensitivity": res_df[["w_seq", "rmse", "delta_vs_07"]].to_dict("records"),
        "execution_dir": str(out),
    }
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
