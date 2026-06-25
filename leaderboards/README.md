# Leaderboards

Experiment leaderboard artifacts are grouped by experiment family and comparison type.

## Structure

- `bie/leaderboard.{csv,md}`: **정책준수 B/I/E 리더보드** (현행). `experiments/ledger.yaml`의
  `status: active` 항목만 등재하고, 각 항목의 `leaderboard:` 블록이 가리키는 predictions.csv에서
  RMSE/R²/MAE를 **계산**한다(전사 없음). 비통제/구정책 결과는 *Excluded* 섹션으로 분리.
  생성: `python scripts/gen_leaderboard.py` — 디렉토리 스캔 금지, ledger가 단일 권위.
- `h4/overall/leaderboard.csv`: aggregate H4 leaderboard across model/input settings.
- `h4/per_case/`: case-wise H4 rankings and winner summaries.
- `h4/per_case/figures/`: figures derived from per-case rankings.
- `h4/input_ratio/`: model x input-ratio best-RMSE matrix and heatmap sources.
- `h4/input_ratio/figures/`: heatmap image exports.
- `h12/s1/`: H12 S1 input ratio sweep results for H11 top-1 sensor subset configs.
- `archive/`: legacy backups retained for reference.

## Naming

Files inside each category use short, local names such as `top5.csv`,
`winners.csv`, and `best_rmse_matrix.csv`. The experiment family and category are
encoded by the directory path instead of repeated in every filename.
