#!/usr/bin/env python3
"""
I12_S1: Oracle Combinatorial Model Pool Search

80 candidate models (I5_S1 78 variants + I8_S4 HPO-best 2종)에서
가능한 모든 3-모델 조합 C(80,3) ≈ 82,160개에 대해 oracle RMSE를 계산해
최적 앙상블 pool을 식별한다.

Oracle 정의:
  oracle_RMSE(case) = min over 3 models of seed-averaged per-case RMSE
  overall oracle   = mean over 15 cases of oracle_RMSE(case)

평가 기준: LOCV-15 / observed-VB only / NON_OBSERVED_RUNS 제외 (정책 A1)

Outputs (OUT_DIR/):
  individual_rmse.csv     : 80개 후보 모델 각각의 개별 RMSE (기준선)
  top{K}_triplets.csv     : 상위 K 조합 (oracle_rmse 오름차순)
  all_triplets.csv        : 전수 조합 결과 (대용량, 필요 시 참조)
  per_case_breakdown.csv  : 상위 N 조합의 case별 oracle 우승 모델
  comparison.txt          : 현 I11 pool 대비 요약

Usage:
  python scripts/run_I12_S1_oracle_combo_search.py [--top-k 20] [--top-n 5]
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# ── 예측 소스 ─────────────────────────────────────────────────────────────────
I5_PREDS = (ROOT / "experiments/executions/I5/S1"
            / "2026-06-26_105338_noise_all_b1/metrics/predictions.csv")
I8_PREDS = (ROOT / "experiments/executions/I8/S4"
            / "2026-06-30_121525_best_confirm/metrics/predictions.csv")

# I8 모델명 → I5 convention 통합 시 사용할 alias
I8_ALIASES = {"FeatLSTM": "FeatLSTM::I8HPO", "FeatGRU": "FeatGRU::I8HPO"}

# ── 현재 I11 best pool (비교 기준) ─────────────────────────────────────────────
I11_POOL = ["FeatLSTM::I8HPO", "FeatGRU::I8HPO", "GPR::NoiseAug_a10"]

# ── 평가 정책 ─────────────────────────────────────────────────────────────────
NON_OBSERVED_RUNS = {
    (1, 6), (1, 14), (2, 6), (2, 12), (3, 14), (4, 14), (5, 14),
    (6, 14), (7, 14), (8, 14), (9, 14), (10, 14), (11, 14),
    (12, 14), (13, 14), (14, 14), (15, 14),
}


# ─────────────────────────────────────────────────────────────────────────────
# 데이터 로드 & per-case RMSE 계산
# ─────────────────────────────────────────────────────────────────────────────

def load_predictions() -> pd.DataFrame:
    """I5(78 variants) + I8(2 HPO-best)를 단일 DataFrame으로 병합."""
    i5 = pd.read_csv(I5_PREDS)

    i8 = pd.read_csv(I8_PREDS)
    i8["model"] = i8["model"].map(I8_ALIASES).fillna(i8["model"])

    df = pd.concat([i5, i8], ignore_index=True)

    # observed 필터
    df = df[df["observed"]].copy()

    # NON_OBSERVED_RUNS 제외
    key = list(zip(df["case"].astype(int), df["run"].astype(int)))
    df = df[[k not in NON_OBSERVED_RUNS for k in key]].copy()

    return df


def build_case_rmse_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str], list[int]]:
    """
    Returns:
      matrix : shape (n_models, n_cases) — seed-averaged per-case RMSE
      models : sorted model name list (length n_models)
      cases  : sorted case id list (length n_cases)
    """
    # per (model, seed, case) → RMSE
    grp = df.groupby(["model", "seed", "case"])
    seed_case_rmse = grp.apply(
        lambda g: np.sqrt(np.mean((g["vb_pred"].values - g["vb_true"].values) ** 2))
    ).reset_index(name="rmse")

    # seed 평균 → (model, case)
    case_rmse = seed_case_rmse.groupby(["model", "case"])["rmse"].mean().unstack("case")

    models = list(case_rmse.index)
    cases  = list(case_rmse.columns)
    matrix = case_rmse.values  # (n_models, n_cases)

    return matrix, models, cases


# ─────────────────────────────────────────────────────────────────────────────
# Oracle 계산
# ─────────────────────────────────────────────────────────────────────────────

def compute_triplet_oracles(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    C(n, 3)개 조합에 대해 oracle RMSE를 벡터화 계산.

    Returns:
      idx_arr   : shape (n_combos, 3) — model index triplets
      oracle_arr: shape (n_combos,)   — oracle RMSE per triplet
    """
    n = matrix.shape[0]
    idx_list = list(combinations(range(n), 3))
    idx_arr = np.array(idx_list, dtype=np.int32)   # (n_combos, 3)

    # 각 조합의 case별 oracle = min over 3 models
    # matrix shape: (n_models, n_cases)
    m0 = matrix[idx_arr[:, 0], :]   # (n_combos, n_cases)
    m1 = matrix[idx_arr[:, 1], :]
    m2 = matrix[idx_arr[:, 2], :]

    oracle_per_case = np.minimum(np.minimum(m0, m1), m2)  # (n_combos, n_cases)
    oracle_arr = oracle_per_case.mean(axis=1)              # (n_combos,)

    return idx_arr, oracle_arr


# ─────────────────────────────────────────────────────────────────────────────
# 결과 포매팅
# ─────────────────────────────────────────────────────────────────────────────

def build_combo_df(idx_arr: np.ndarray, oracle_arr: np.ndarray,
                   models: list[str]) -> pd.DataFrame:
    df = pd.DataFrame({
        "m0": [models[i] for i in idx_arr[:, 0]],
        "m1": [models[i] for i in idx_arr[:, 1]],
        "m2": [models[i] for i in idx_arr[:, 2]],
        "oracle_rmse": oracle_arr,
    })
    return df.sort_values("oracle_rmse").reset_index(drop=True)


def per_case_breakdown(combo_df: pd.DataFrame, matrix: np.ndarray,
                       models: list[str], cases: list[int],
                       top_n: int) -> pd.DataFrame:
    """상위 top_n 조합의 case별 oracle 우승 모델을 DataFrame으로 반환."""
    model_idx = {m: i for i, m in enumerate(models)}
    rows = []
    for rank, row in combo_df.head(top_n).iterrows():
        pool = [row["m0"], row["m1"], row["m2"]]
        for ci, case in enumerate(cases):
            rmses = {m: matrix[model_idx[m], ci] for m in pool}
            winner = min(rmses, key=rmses.get)
            rows.append({
                "rank": rank,
                "pool": f"{pool[0]} | {pool[1]} | {pool[2]}",
                "case": case,
                "oracle_model": winner,
                "oracle_rmse_case": rmses[winner],
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=20,
                        help="상위 K 조합 출력 (default: 20)")
    parser.add_argument("--top-n", type=int, default=5,
                        help="per-case breakdown 출력 수 (default: 5)")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = ROOT / f"experiments/executions/I12/S1/{ts}_oracle_combo_search"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[I12_S1] Oracle Combinatorial Model Pool Search")
    print(f"  Output: {out_dir}")

    # ── 로드 ─────────────────────────────────────────────────────────────────
    print("\n[1/4] Loading predictions...")
    df = load_predictions()
    n_models_raw = df["model"].nunique()
    print(f"  Rows (obs, non-interp): {len(df):,}")
    print(f"  Candidate model variants: {n_models_raw}")

    # ── per-case RMSE 행렬 ────────────────────────────────────────────────────
    print("\n[2/4] Building per-case RMSE matrix (seed-averaged)...")
    matrix, models, cases = build_case_rmse_matrix(df)
    n, c = matrix.shape
    print(f"  Matrix shape: {n} models × {c} cases")

    # 개별 모델 RMSE 저장
    indiv = matrix.mean(axis=1)
    indiv_df = pd.DataFrame({"model": models, "rmse": indiv}).sort_values("rmse")
    indiv_df.to_csv(out_dir / "individual_rmse.csv", index=False)
    print(f"  Best individual: {indiv_df.iloc[0]['model']} = {indiv_df.iloc[0]['rmse']:.6f}")

    # ── 전수 oracle 계산 ──────────────────────────────────────────────────────
    n_combos = n * (n - 1) * (n - 2) // 6
    print(f"\n[3/4] Computing C({n}, 3) = {n_combos:,} triplet oracles (vectorized)...")
    idx_arr, oracle_arr = compute_triplet_oracles(matrix)
    print(f"  Done.")

    # ── 결과 저장 ─────────────────────────────────────────────────────────────
    print(f"\n[4/4] Saving results...")
    combo_df = build_combo_df(idx_arr, oracle_arr, models)
    combo_df.to_csv(out_dir / "all_triplets.csv", index=False)

    top_df = combo_df.head(args.top_k)
    top_df.to_csv(out_dir / f"top{args.top_k}_triplets.csv", index=False)

    breakdown = per_case_breakdown(combo_df, matrix, models, cases, args.top_n)
    breakdown.to_csv(out_dir / "per_case_breakdown.csv", index=False)

    # ── I11 풀 비교 ───────────────────────────────────────────────────────────
    i11_idx = [models.index(m) for m in I11_POOL]
    i11_oracle = float(np.minimum(
        np.minimum(matrix[i11_idx[0], :], matrix[i11_idx[1], :]),
        matrix[i11_idx[2], :]
    ).mean())
    i11_rank = int((combo_df["oracle_rmse"] <= i11_oracle).sum())

    comparison_lines = [
        "=== I12_S1 Oracle Combinatorial Search — Summary ===",
        "",
        f"Candidate models : {n}",
        f"Total triplets   : {n_combos:,}",
        "",
        "--- Current I11 pool ---",
        f"  Pool : {I11_POOL}",
        f"  Oracle RMSE : {i11_oracle:.6f}",
        f"  Rank (by oracle): #{i11_rank} / {n_combos:,}",
        "",
        f"--- Best triplet ---",
    ]
    for col in ["m0", "m1", "m2", "oracle_rmse"]:
        comparison_lines.append(f"  {col}: {combo_df.iloc[0][col]}")
    comparison_lines += [
        "",
        f"  Δ (best − I11) : {combo_df.iloc[0]['oracle_rmse'] - i11_oracle:+.6f}",
        "",
        f"--- Top {args.top_k} triplets ---",
        top_df.to_string(index=True),
        "",
        f"--- per-case breakdown (top {args.top_n}) ---",
        breakdown.to_string(index=False),
    ]
    comparison_text = "\n".join(comparison_lines)
    (out_dir / "comparison.txt").write_text(comparison_text, encoding="utf-8")

    # ── 콘솔 출력 ─────────────────────────────────────────────────────────────
    print()
    print(comparison_text)
    print(f"\n[I12_S1] Done.")
    print(f"EXECUTION_DIR={out_dir}")


if __name__ == "__main__":
    main()
