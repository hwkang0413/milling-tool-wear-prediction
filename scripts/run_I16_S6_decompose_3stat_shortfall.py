#!/usr/bin/env python3
"""I16_S6: Diagnostic — decompose I16_S5's shortfall vs I16_S1 (0.083029 vs 0.080965).

User question: is the shortfall because the ML/DL-Tab models (not Feat*) got worse
under 3-stat? Tests it directly with two mixed pools at the single best tau from each
of S1/S5 (0.007 and 0.005) plus the shared arm set, using ONLY the arm that won for
each of S1(tau=0.007)/S5(tau=0.005) — actually runs the full 5-tau sweep for both mixed
pools so the comparison isn't tau-cherry-picked.

Pool_A ("new Feat*, old ML/DL-Tab"): FeatLSTM/FeatGRU/FeatTCN from I15_S5 (3-stat+C7R8),
  ML/DL-Tab 10 models from I5_S1 (old 4-stat, no C7R8), ReprGRU/ReprLSTM/WDCNN unchanged
  (identical in both S1 and S5 already).
Pool_B ("old Feat*, new ML/DL-Tab"): FeatLSTM/FeatGRU/FeatTCN from the original honest
  sources (I15_S3/I14_S3/I8_S4, old protocol), ML/DL-Tab 10 models from I5_S2 (3-stat+
  C7R8), ReprGRU/ReprLSTM/WDCNN unchanged.

If Pool_A's RMSE is close to S1 (0.080965) and Pool_B's is close to S5 (0.083029),
the ML/DL-Tab 3-stat change is the driver. If the reverse, Feat* is the driver.

Output: experiments/executions/class_I/I16/S6/{timestamp}_decompose_3stat_shortfall/
"""
from __future__ import annotations

import json
import sys
import time as time_mod
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _artifacts import plot_case_trajectories  # noqa: E402
from run_B1_S12_all16_3stat_official_baseline import (  # noqa: E402
    CASE_SCOPE, NON_OBSERVED_RUNS, META_FEATURES, preprocess,
)
from run_I16_S1_full_pool_gating import (  # noqa: E402
    GatingNet, GATE_CFG, LAMBDA_KL, PRIOR_ARMS, SEEDS, I11_RMSE, ORACLE_16,
    make_feature, train_gate, predict_gate, build_cache, run_locv, macro_rmse_df,
)

# --- shared (unchanged between S1 and S5) ---
UNCHANGED_SOURCES = {
    "ReprGRU": ("experiments/executions/class_I/I3/S2/2026-06-24_100441_repr_gru_forecast_pretrain/metrics/predictions.csv", "ReprGRU_pretrained"),
    "ReprLSTM": ("experiments/executions/class_I/I3/S6/2026-06-24_121936_repr_lstm_forecast_pretrain/metrics/predictions.csv", "ReprLSTM_pretrained"),
    "WDCNN": ("experiments/executions/class_I/I3/S8/2026-06-26_170619_wdcnn_vb_pretrain/metrics/predictions.csv", "WDCNN_GRU_scratch"),
}
FAMILY_RMSE_SHARED = {"ReprGRU": 0.099082, "ReprLSTM": 0.105428, "WDCNN": 0.108735}

# --- old-protocol (4-stat, no/partial C7R8) sources ---
OLD_FEAT_SOURCES = {
    "FeatLSTM": ("experiments/executions/class_I/I15/S3/2026-07-01_105942_immd_monoreg_featlstm_honest/metrics/predictions.csv", "FeatLSTM"),
    "FeatGRU": ("experiments/executions/class_I/I14/S3/2026-07-01_105107_monoreg_featgru_case1_included/metrics/predictions.csv", "FeatGRU"),
    "FeatTCN": ("experiments/executions/class_I/I8/S4/2026-06-30_121525_best_confirm/metrics/predictions.csv", "FeatTCN"),
}
OLD_FEAT_RMSE = {"FeatLSTM": 0.084666, "FeatGRU": 0.085404, "FeatTCN": 0.102023}

OLD_ML_PATH = "experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv"
OLD_ML_COL = {
    "BNN": "BNN::NoiseAug_a25", "XGBoost": "XGBoost::NoiseAug_a20", "SVR": "SVR::Baseline",
    "RandomForest": "RandomForest::NoiseAug_a10", "GPR": "GPR::NoiseAug_a10",
    "ElasticNet": "ElasticNet::NoiseAug_a25", "Lasso": "Lasso::NoiseAug_a30",
    "Ridge": "Ridge::NoiseAug_a25", "FeatureMLP": "FeatureMLP::NoiseAug_a20", "PLSR": "PLSR::NoiseAug_a30",
}
OLD_ML_RMSE = {
    "BNN": 0.112254, "XGBoost": 0.113932, "SVR": 0.117887, "RandomForest": 0.118689,
    "GPR": 0.118872, "ElasticNet": 0.119995, "Lasso": 0.120053, "Ridge": 0.124368,
    "FeatureMLP": 0.125037, "PLSR": 0.128167,
}

# --- new (3-stat + C7R8) sources ---
NEW_FEAT_PATH = "experiments/executions/class_I/I15/S5/2026-07-07_122810_immd_monoreg_3models_3stat/metrics/predictions.csv"
NEW_FEAT_COL = {"FeatLSTM": "FeatLSTM", "FeatGRU": "FeatGRU", "FeatTCN": "FeatTCN"}
NEW_FEAT_RMSE = {"FeatLSTM": 0.084566, "FeatGRU": 0.086302, "FeatTCN": 0.091663}

NEW_ML_PATH = "experiments/executions/class_I/I5/S2/2026-07-07_112455_noise_all_b1_3stat/metrics/predictions.csv"
NEW_ML_COL = {
    "BNN": "BNN::NoiseAug_a25", "XGBoost": "XGBoost::NoiseAug_a20", "SVR": "SVR::Baseline",
    "RandomForest": "RandomForest::NoiseAug_a10", "GPR": "GPR::NoiseAug_a10",
    "ElasticNet": "ElasticNet::NoiseAug_a25", "Lasso": "Lasso::NoiseAug_a30",
    "Ridge": "Ridge::NoiseAug_a25", "FeatureMLP": "FeatureMLP::NoiseAug_a20", "PLSR": "PLSR::NoiseAug_a30",
}
NEW_ML_RMSE = {
    "BNN": 0.114289, "XGBoost": 0.119769, "SVR": 0.116892, "RandomForest": 0.121294,
    "GPR": 0.121048, "ElasticNet": 0.126343, "Lasso": 0.128450, "Ridge": 0.127526,
    "FeatureMLP": 0.120150, "PLSR": 0.131942,
}

ALL_MODELS = list(NEW_FEAT_COL) + list(NEW_ML_COL) + list(UNCHANGED_SOURCES)
N_BASE = len(ALL_MODELS)


def load_pool(feat_path, feat_col, feat_rmse, ml_path, ml_col, ml_rmse):
    frames = []
    fdf = pd.read_csv(ROOT / feat_path)
    for fam, col in feat_col.items():
        sub = fdf[fdf["model"] == col].copy(); sub["model"] = fam
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    mdf = pd.read_csv(ROOT / ml_path)
    for fam, col in ml_col.items():
        sub = mdf[mdf["model"] == col].copy(); sub["model"] = fam
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    for fam, (relpath, col) in UNCHANGED_SOURCES.items():
        df = pd.read_csv(ROOT / relpath)
        sub = df[df["model"] == col].copy(); sub["model"] = fam
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    pool_df = pd.concat(frames, ignore_index=True)
    family_rmse = {**feat_rmse, **ml_rmse, **FAMILY_RMSE_SHARED}
    return pool_df, family_rmse


def compute_prior(family_rmse: dict, tau: float) -> np.ndarray:
    rmse = np.array([family_rmse[m] for m in ALL_MODELS])
    z = -rmse / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


def run_pool(name, pool_df, family_rmse, vb_map, meta_map, runpos, device, log):
    cache = build_cache(pool_df)
    log(f"\n--- {name} --- FAMILY_RMSE={family_rmse}")
    results = {}
    for arm_name, tau in PRIOR_ARMS.items():
        prior_np = compute_prior(family_rmse, tau)
        prior = torch.tensor(prior_np, dtype=torch.float32)
        t0 = time_mod.time()
        seed_frames = run_locv(cache, vb_map, meta_map, runpos, prior, device)
        seed_rmses = [macro_rmse_df(seed_frames[s]) for s in SEEDS]
        mu, sd = float(np.mean(seed_rmses)), float(np.std(seed_rmses))
        log(f"  [{name}] {arm_name:16s} tau={tau:.3f}  RMSE={mu:.6f}±{sd:.6f}  [{time_mod.time()-t0:.0f}s]")
        results[arm_name] = {"tau": tau, "rmse_mean": mu, "rmse_std": sd}
    best_arm = min(results, key=lambda k: results[k]["rmse_mean"])
    log(f"  [{name}] best = {best_arm} RMSE={results[best_arm]['rmse_mean']:.6f}")
    return results, best_arm


def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "experiments/executions/class_I/I16/S6" / f"{ts}_decompose_3stat_shortfall"
    for sub in ["metrics", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m):
        line = f"[{datetime.now():%H:%M:%S}] {m}"
        print(line, flush=True); log_lines.append(line)

    log("=== I16_S6: decompose S5 shortfall — Feat* change vs ML/DL-Tab change ===")
    log(f"Reference: S1(old pool)=0.080965(tau=0.007)  S5(new pool)=0.083029(tau=0.005)")

    process_df = pd.read_csv(ROOT / "datasets/nasa/process_info.csv")
    process_df = process_df[process_df["case"].isin(CASE_SCOPE)].copy()
    proc_clean = preprocess(process_df)
    vb_map = {(int(r.case), int(r.run)): float(r.VB) for r in proc_clean.itertuples(index=False)}
    meta_map = {int(r.case): np.array([float(getattr(r, mf, 0.0)) for mf in META_FEATURES])
                for r in proc_clean.itertuples(index=False)}
    runpos = {}
    for c in CASE_SCOPE:
        rs = sorted(int(r) for (cc, r) in vb_map if cc == c)
        for i, r in enumerate(rs):
            runpos[(c, r)] = i / (len(rs) - 1) if len(rs) > 1 else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    t_total = time_mod.time()

    pool_a_df, fam_a = load_pool(NEW_FEAT_PATH, NEW_FEAT_COL, NEW_FEAT_RMSE, OLD_ML_PATH, OLD_ML_COL, OLD_ML_RMSE)
    results_a, best_a = run_pool("Pool_A(new_Feat+old_ML)", pool_a_df, fam_a, vb_map, meta_map, runpos, device, log)

    pool_b_df, fam_b = load_pool(list(OLD_FEAT_SOURCES.values())[0][0], {}, {}, "", {}, {})  # placeholder, rebuilt below
    # Pool_B needs old Feat* sourced per-model (different files), build manually:
    frames = []
    for fam, (relpath, col) in OLD_FEAT_SOURCES.items():
        df = pd.read_csv(ROOT / relpath)
        sub = df[df["model"] == col].copy(); sub["model"] = fam
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    mdf = pd.read_csv(ROOT / NEW_ML_PATH)
    for fam, col in NEW_ML_COL.items():
        sub = mdf[mdf["model"] == col].copy(); sub["model"] = fam
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    for fam, (relpath, col) in UNCHANGED_SOURCES.items():
        df = pd.read_csv(ROOT / relpath)
        sub = df[df["model"] == col].copy(); sub["model"] = fam
        frames.append(sub[["model", "seed", "case", "run", "vb_true", "vb_pred", "observed"]])
    pool_b_df = pd.concat(frames, ignore_index=True)
    fam_b = {**OLD_FEAT_RMSE, **NEW_ML_RMSE, **FAMILY_RMSE_SHARED}
    results_b, best_b = run_pool("Pool_B(old_Feat+new_ML)", pool_b_df, fam_b, vb_map, meta_map, runpos, device, log)

    log("\n=== SUMMARY ===")
    log(f"  S1 (all old)          = 0.080965 (tau=0.007)")
    log(f"  Pool_A (new Feat, old ML) best = {results_a[best_a]['rmse_mean']:.6f} ({best_a})")
    log(f"  Pool_B (old Feat, new ML) best = {results_b[best_b]['rmse_mean']:.6f} ({best_b})")
    log(f"  S5 (all new)          = 0.083029 (tau=0.005)")

    dist_a_to_s1 = abs(results_a[best_a]["rmse_mean"] - 0.080965)
    dist_a_to_s5 = abs(results_a[best_a]["rmse_mean"] - 0.083029)
    dist_b_to_s1 = abs(results_b[best_b]["rmse_mean"] - 0.080965)
    dist_b_to_s5 = abs(results_b[best_b]["rmse_mean"] - 0.083029)
    log(f"\n  Pool_A closer to: {'S1' if dist_a_to_s1 < dist_a_to_s5 else 'S5'} "
        f"(|A-S1|={dist_a_to_s1:.6f}, |A-S5|={dist_a_to_s5:.6f})")
    log(f"  Pool_B closer to: {'S1' if dist_b_to_s1 < dist_b_to_s5 else 'S5'} "
        f"(|B-S1|={dist_b_to_s1:.6f}, |B-S5|={dist_b_to_s5:.6f})")

    summary = {
        "experiment": "I16_S6_decompose_3stat_shortfall",
        "s1_ref": 0.080965, "s5_ref": 0.083029,
        "pool_a_results": results_a, "pool_a_best": best_a,
        "pool_b_results": results_b, "pool_b_best": best_b,
        "elapsed_s": time_mod.time() - t_total, "execution_dir": str(out),
    }
    (out / "logs" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "logs" / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nResults in: {out}")
    print(f"EXECUTION_DIR={out}", flush=True)


if __name__ == "__main__":
    main()
