#!/usr/bin/env python3
"""Create explanation-ready B4 ordered-vs-shuffled feature trajectory plots.

Reads a B4 shuffled-ablation predictions.csv and renders seed-averaged case-wise
VB trajectories. The default source is the latest non-smoke B4/S3 run, i.e. the
current 3-stat Delta+Meta protocol.

Outputs:
  experiments/analysis/{timestamp}_b4_shuffled_feature_trajectory/
    data/trajectory_seed_mean.csv
    data/metrics_focus.csv
    figures/featlstm_ordered_vs_shuffled_trajectory.{png,svg}
    figures/feat_models_ordered_vs_shuffled_trajectory.{png,svg}
    figures/shuffled_input_order_example.{png,svg}

Usage:
  venv312/bin/python scripts/plot_b4_shuffled_feature_trajectory.py
  venv312/bin/python scripts/plot_b4_shuffled_feature_trajectory.py <B4 execution dir>
"""
from __future__ import annotations

import sys
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _artifacts import locv_metrics_from_predictions  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE,
    SENSORS,
    SENSORS_4,
    SENSOR_ABBR,
    N_STAT,
    STAT_NAMES,
    preprocess,
    build_raw_cache,
    build_delta_meta,
)

FOCUS_MODEL = "FeatLSTM"
MODEL_ORDER = ["FeatGRU", "FeatLSTM", "FeatTCN"]
COLORS = {
    "true": "#111111",
    "ordered": "#2f6fbb",
    "shuffled": "#d04e3f",
}
SENSOR_COLORS = ["#2f6fbb", "#d17a22", "#2f8f5b", "#7a5ab5"]


def default_exec_dir() -> Path:
    root = ROOT / "experiments/executions/class_B/B4/S3"
    candidates = sorted(
        p for p in root.glob("*_shuffled_ablation_3stat")
        if p.is_dir() and "smoke" not in p.name and (p / "metrics/predictions.csv").exists()
    )
    if not candidates:
        raise FileNotFoundError(f"No B4/S3 execution with predictions.csv under {root}")
    return candidates[-1]


def parse_model_condition(model_name: str) -> tuple[str, str]:
    for suffix in ("_ordered", "_shuffled"):
        if model_name.endswith(suffix):
            return model_name[: -len(suffix)], suffix[1:]
    return model_name, "unknown"


def load_predictions(exec_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = pd.read_csv(exec_dir / "metrics/predictions.csv")
    parsed = pred["model"].map(parse_model_condition)
    pred["base_model"] = [x[0] for x in parsed]
    pred["condition"] = [x[1] for x in parsed]

    seed_mean = (
        pred.groupby(["base_model", "condition", "case", "run"], as_index=False)
        .agg(vb_true=("vb_true", "first"), vb_pred=("vb_pred", "mean"), observed=("observed", "first"))
        .sort_values(["base_model", "condition", "case", "run"])
    )
    return pred, seed_mean


def add_true_line(ax, case_df: pd.DataFrame) -> None:
    base = case_df.drop_duplicates("run").sort_values("run")
    runs = base["run"].to_numpy(int)
    y = base["vb_true"].to_numpy(float)
    obs = base["observed"].to_numpy(bool)
    ax.plot(runs, y, "-", color=COLORS["true"], lw=1.35, label="VB true", zorder=5)
    ax.scatter(runs[obs], y[obs], c=COLORS["true"], s=17, zorder=6)
    if (~obs).any():
        ax.scatter(
            runs[~obs],
            y[~obs],
            facecolors="none",
            edgecolors="#888888",
            s=25,
            zorder=6,
            label="Interpolated VB",
        )


def setup_case_grid(cases: list[int], ncol: int = 5):
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.75 * ncol, 2.55 * nrow), squeeze=False)
    return fig, axes, nrow, ncol


def plot_focus_trajectory(seed_mean: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path) -> None:
    focus = seed_mean[seed_mean["base_model"] == FOCUS_MODEL].copy()
    cases = sorted(focus["case"].unique())
    fig, axes, nrow, ncol = setup_case_grid(cases)
    for idx, case_id in enumerate(cases):
        ax = axes[idx // ncol][idx % ncol]
        case_df = focus[focus["case"] == case_id]
        add_true_line(ax, case_df)
        for condition in ("ordered", "shuffled"):
            d = case_df[case_df["condition"] == condition].sort_values("run")
            ax.plot(
                d["run"],
                d["vb_pred"],
                "-",
                color=COLORS[condition],
                lw=1.35 if condition == "ordered" else 1.15,
                alpha=0.92 if condition == "ordered" else 0.84,
                label=f"{FOCUS_MODEL} {condition}",
            )
        ax.set_title(f"Case {case_id}", fontsize=9)
        ax.set_xlabel("run", fontsize=8)
        ax.set_ylabel("VB [mm]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)
    for idx in range(len(cases), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")

    met = metrics.set_index("model")
    ordered_rmse = met.loc[f"{FOCUS_MODEL}_ordered", "rmse_mean"]
    shuffled_rmse = met.loc[f"{FOCUS_MODEL}_shuffled", "rmse_mean"]
    delta = shuffled_rmse - ordered_rmse
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), fontsize=9, frameon=False)
    fig.suptitle(
        f"B4 feature-vector order shuffle: {FOCUS_MODEL} trajectory "
        f"(ordered {ordered_rmse:.4f} -> shuffled {shuffled_rmse:.4f}, delta {delta:+.4f} RMSE)",
        y=0.995,
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.965])
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"featlstm_ordered_vs_shuffled_trajectory.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_all_feat_models(seed_mean: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(len(MODEL_ORDER), 5, figsize=(19, 7.8), squeeze=False)
    focus_cases = [1, 5, 7, 12, 16]
    met = metrics.set_index("model")
    for row_idx, base_model in enumerate(MODEL_ORDER):
        model_df = seed_mean[seed_mean["base_model"] == base_model]
        for col_idx, case_id in enumerate(focus_cases):
            ax = axes[row_idx][col_idx]
            case_df = model_df[model_df["case"] == case_id]
            add_true_line(ax, case_df)
            for condition in ("ordered", "shuffled"):
                d = case_df[case_df["condition"] == condition].sort_values("run")
                ax.plot(
                    d["run"],
                    d["vb_pred"],
                    "-",
                    color=COLORS[condition],
                    lw=1.15,
                    alpha=0.9,
                    label=condition,
                )
            if row_idx == 0:
                ax.set_title(f"Case {case_id}", fontsize=10)
            if col_idx == 0:
                ord_rmse = met.loc[f"{base_model}_ordered", "rmse_mean"]
                shuf_rmse = met.loc[f"{base_model}_shuffled", "rmse_mean"]
                ax.set_ylabel(f"{base_model}\nVB [mm]\n{ord_rmse:.3f}->{shuf_rmse:.3f}", fontsize=8)
            ax.set_xlabel("run", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.22)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), fontsize=9, frameon=False)
    fig.suptitle("B4 ordered vs shuffled feature sequence - representative cases", y=0.995, fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.965])
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"feat_models_ordered_vs_shuffled_trajectory.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_input_order_example(pred: pd.DataFrame, out_dir: Path, case_id: int = 12, seed: int = 0) -> None:
    """Show how the shuffled sequence destroys natural run order for one case."""
    rows = pred[
        (pred["base_model"] == FOCUS_MODEL)
        & (pred["condition"].isin(["ordered", "shuffled"]))
        & (pred["case"] == case_id)
        & (pred["seed"] == seed)
    ].copy()
    if rows.empty:
        return
    rows["input_position"] = rows.groupby("condition").cumcount() + 1

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, condition in zip(axes, ("ordered", "shuffled")):
        d = rows[rows["condition"] == condition].copy()
        ax.plot(d["input_position"], d["run"], "-o", color=COLORS[condition], lw=1.5, markersize=4)
        for _, r in d.iterrows():
            ax.text(
                r["input_position"],
                r["run"] + 0.18,
                str(int(r["run"])),
                fontsize=7,
                ha="center",
                va="bottom",
            )
        ax.set_title(f"{condition}: feature vector input order", fontsize=11)
        ax.set_xlabel("sequence position fed to RNN")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("natural run id")
    fig.suptitle(f"B4 shuffle mechanism example ({FOCUS_MODEL}, seed {seed}, Case {case_id})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"shuffled_input_order_example.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def shuffle_delta_cases(cases: dict, rng: np.random.Generator) -> dict:
    """Match B4_S3 shuffle logic: jointly permute feature, VB, and natural run id per case."""
    out = {}
    for cid, info in cases.items():
        n = info["n_runs"]
        perm = rng.permutation(n)
        out[cid] = {
            "seq": info["seq"][perm],
            "vb": info["vb"][perm],
            "runs": info["runs"][perm],
            "n_runs": n,
        }
    return out


def load_ordered_and_shuffled_cases() -> tuple[dict, dict]:
    signal_df = pd.read_csv(ROOT / "datasets/nasa/raw_signal.csv", usecols=["case", "run"] + SENSORS)
    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    signal_df = signal_df[signal_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    raw_cache, first_run = build_raw_cache(signal_df, proc_clean)
    ordered_cases = build_delta_meta(raw_cache, first_run, proc_clean)
    shuffled_cases = shuffle_delta_cases(ordered_cases, np.random.default_rng(0))
    return ordered_cases, shuffled_cases


def build_rms_feature_long(ordered_cases: dict, shuffled_cases: dict) -> pd.DataFrame:
    rms_idx = STAT_NAMES.index("rms")
    rows = []
    for condition, cases in (("ordered", ordered_cases), ("shuffled", shuffled_cases)):
        for case_id in sorted(cases):
            info = cases[case_id]
            for input_pos, (run_id, feat) in enumerate(zip(info["runs"], info["seq"]), start=1):
                for sensor_i, sensor in enumerate(SENSORS_4):
                    rows.append(
                        {
                            "condition": condition,
                            "case": int(case_id),
                            "input_position": int(input_pos),
                            "run": int(run_id),
                            "sensor": sensor,
                            "sensor_label": SENSOR_ABBR.get(sensor, sensor),
                            "rms_delta": float(feat[sensor_i * N_STAT + rms_idx]),
                        }
                    )
    return pd.DataFrame(rows)


def plot_rms_feature_trajectory(
    feature_long: pd.DataFrame,
    out_dir: Path,
    *,
    case_id: int = 12,
) -> None:
    rows = feature_long[feature_long["case"] == case_id].copy()
    if rows.empty:
        return
    sensor_labels = rows[["sensor", "sensor_label"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(1, len(sensor_labels), figsize=(4.1 * len(sensor_labels), 3.6), sharey=False)
    if len(sensor_labels) == 1:
        axes = [axes]

    for ax, (sensor, sensor_label), color in zip(axes, sensor_labels, SENSOR_COLORS):
        srows = rows[rows["sensor"] == sensor].copy()
        ordered = srows[srows["condition"] == "ordered"].sort_values("input_position")
        shuffled = srows[srows["condition"] == "shuffled"].sort_values("input_position")
        ax.plot(
            ordered["input_position"],
            ordered["rms_delta"],
            "-o",
            color=color,
            lw=1.45,
            ms=3.6,
            label="ordered",
        )
        ax.plot(
            shuffled["input_position"],
            shuffled["rms_delta"],
            "--s",
            color="#d04e3f",
            lw=1.15,
            ms=3.1,
            alpha=0.88,
            label="shuffled input",
        )
        for _, r in shuffled.iterrows():
            ax.text(
                r["input_position"],
                r["rms_delta"],
                str(int(r["run"])),
                fontsize=6.4,
                color="#8a2f28",
                ha="center",
                va="bottom",
            )
        ax.axhline(0.0, color="#777777", lw=0.7, alpha=0.45)
        ax.set_title(f"{sensor_label} RMS", fontsize=10)
        ax.set_xlabel("sequence position fed to model", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)

    axes[0].set_ylabel("Delta RMS from first run", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle(
        f"B4 shuffled feature-vector trajectory: RMS only, Case {case_id}",
        y=0.985,
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"rms_feature_trajectory_case{case_id:02d}_1x4.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("exec_dir", nargs="?", type=Path, help="B4 execution directory")
    ap.add_argument("--analysis-dir", type=Path, help="Existing or new analysis output directory")
    ap.add_argument("--feature-case", type=int, default=12, help="Case id for RMS feature trajectory plot")
    ap.add_argument("--all-feature-cases", action="store_true", help="Generate RMS feature plots for all cases")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    exec_dir = args.exec_dir.resolve() if args.exec_dir else default_exec_dir()
    pred_path = exec_dir / "metrics/predictions.csv"
    if not pred_path.exists():
        print(f"Missing predictions.csv: {pred_path}", file=sys.stderr)
        return 2

    if args.analysis_dir:
        out_root = args.analysis_dir.resolve()
    else:
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_root = ROOT / "experiments/analysis" / f"{ts}_b4_shuffled_feature_trajectory"
    data_dir = out_root / "data"
    fig_dir = out_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pred, seed_mean = load_predictions(exec_dir)
    metrics = locv_metrics_from_predictions(pred[pred["base_model"].isin(MODEL_ORDER)].copy())

    seed_mean.to_csv(data_dir / "trajectory_seed_mean.csv", index=False)
    metrics.to_csv(data_dir / "metrics_focus.csv", index=False)

    plot_focus_trajectory(seed_mean, metrics, fig_dir)
    plot_all_feat_models(seed_mean, metrics, fig_dir)
    plot_input_order_example(pred, fig_dir)
    ordered_cases, shuffled_cases = load_ordered_and_shuffled_cases()
    feature_long = build_rms_feature_long(ordered_cases, shuffled_cases)
    feature_long.to_csv(data_dir / "rms_feature_trajectory_long.csv", index=False)
    feature_cases = sorted(feature_long["case"].unique()) if args.all_feature_cases else [args.feature_case]
    for case_id in feature_cases:
        plot_rms_feature_trajectory(feature_long, fig_dir, case_id=int(case_id))
    feature_pattern = (
        "figures/rms_feature_trajectory_caseXX_1x4.{png,svg}"
        if args.all_feature_cases
        else f"figures/rms_feature_trajectory_case{args.feature_case:02d}_1x4.{{png,svg}}"
    )

    (out_root / "README.md").write_text(
        "\n".join(
            [
                "# B4 Shuffled Feature Trajectory",
                "",
                f"Source execution: `{exec_dir}`",
                "",
                "Generated figures:",
                "",
                "- `figures/featlstm_ordered_vs_shuffled_trajectory.{png,svg}`",
                "- `figures/feat_models_ordered_vs_shuffled_trajectory.{png,svg}`",
                "- `figures/shuffled_input_order_example.{png,svg}`",
                f"- `{feature_pattern}`",
                "",
                "Interpretation: ordered and shuffled arms use the same run-level feature vectors,",
                "but the shuffled arm permutes their temporal order inside each case before feeding",
                "the sequence model. The plot is sorted back by natural run id to show how the",
                "prediction trajectory degrades when chronological context is removed.",
                "",
                "RMS feature trajectory: the 1x4 panel uses only the RMS delta feature for the",
                "four official sensors. Shuffled labels annotate the natural run id at each",
                "sequence position, making the temporal-order destruction explicit.",
                "",
            ]
        ), encoding="utf-8"
    )

    print(f"source={exec_dir}")
    print(f"output={out_root}")
    print(metrics.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
