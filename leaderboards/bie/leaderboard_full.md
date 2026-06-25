# B/I/E Full Leaderboard (notion_id별 전 모델)

- Metric: LOCV-15 observed-VB · per-case→mean · 5-seed (RMSE/R²/MAE)
- Source: `experiments/ledger.yaml` (status=active only) · best 1줄 요약은 `leaderboard.md`
- 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard_full.py`).

## B5: ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble  ·  `experiments/executions/B5/S5/2026-06-24_165347_gating_with_lstm_prior/metrics/predictions_kl_1.0.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `kl_1.0` | 0.088358 ± 0.0000 | +0.663 | 0.072295 | 1 |

## I1: Ablation: Feature component  ·  `experiments/executions/I1/S1/2026-06-23_142935_feature_component_ablation/metrics/predictions.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `Delta+Meta` | 0.095122 ± 0.0016 | +0.634 | 0.080454 | 5 |
| 2 | `Raw+Delta+Meta` | 0.097013 ± 0.0031 | +0.600 | 0.080558 | 5 |
| 3 | `Raw+Delta` | 0.104629 ± 0.0028 | +0.599 | 0.087336 | 5 |
| 4 | `Delta` | 0.109367 ± 0.0012 | +0.587 | 0.090279 | 5 |
| 5 | `Raw+Meta` | 0.121192 ± 0.0024 | -0.245 | 0.101684 | 5 |
| 6 | `Raw` | 0.143955 ± 0.0032 | -0.653 | 0.117916 | 5 |

## B1: Comparison: Feature-based Model  ·  `experiments/executions/B1/S1/2026-06-23_114012_comparison_feature_based/metrics/predictions.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `FeatLSTM` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| 2 | `CarryForward` | 0.096361 ± 0.0000 | +0.741 | 0.083703 | 1 |
| 3 | `FeatGRU` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 4 | `XGBoost` | 0.114232 ± 0.0000 | +0.640 | 0.087469 | 1 |
| 5 | `SVR` | 0.117887 ± 0.0000 | +0.617 | 0.098532 | 1 |
| 6 | `RandomForest` | 0.122419 ± 0.0006 | +0.618 | 0.099361 | 5 |
| 7 | `FeatureMLP` | 0.126352 ± 0.0069 | +0.523 | 0.104980 | 5 |
| 8 | `Ridge` | 0.138453 ± 0.0000 | +0.479 | 0.116613 | 1 |

## B2: Ablation: Segment  ·  `experiments/executions/B2/S1/2026-06-23_173526_segment_ablation/metrics/predictions.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `FeatLSTM::Full` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| 2 | `FeatLSTM::Exclude_exit` | 0.097713 ± 0.0028 | +0.588 | 0.083517 | 5 |
| 3 | `FeatGRU::Full` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 4 | `FeatGRU::Exclude_exit` | 0.112530 ± 0.0038 | +0.468 | 0.097194 | 5 |
| 5 | `XGBoost::Full` | 0.114232 ± 0.0000 | +0.640 | 0.087469 | 1 |
| 6 | `XGBoost::Exclude_exit` | 0.114537 ± 0.0000 | +0.669 | 0.088812 | 1 |
| 7 | `RandomForest::Full` | 0.122419 ± 0.0006 | +0.618 | 0.099361 | 5 |
| 8 | `RandomForest::Exclude_exit` | 0.123666 ± 0.0012 | +0.598 | 0.101974 | 5 |

## I2: Delta Representation Ablation  ·  `experiments/executions/I2/S1/2026-06-23_171620_delta_representation_ablation/metrics/predictions.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `FeatLSTM::baseline` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| 2 | `FeatLSTM::robust` | 0.100100 ± 0.0025 | +0.657 | 0.086167 | 5 |
| 3 | `FeatGRU::robust` | 0.102881 ± 0.0034 | +0.614 | 0.089325 | 5 |
| 4 | `FeatGRU::baseline` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 5 | `FeatLSTM::rel` | 0.105166 ± 0.0022 | +0.631 | 0.086609 | 5 |
| 6 | `FeatGRU::rel` | 0.109232 ± 0.0055 | +0.588 | 0.090582 | 5 |
| 7 | `XGBoost::baseline` | 0.114232 ± 0.0000 | +0.640 | 0.087469 | 1 |
| 8 | `XGBoost::rel_robust` | 0.120469 ± 0.0000 | +0.623 | 0.093196 | 1 |
| 9 | `FeatLSTM::rel_robust` | 0.121281 ± 0.0046 | +0.231 | 0.103280 | 5 |
| 10 | `XGBoost::rel` | 0.124301 ± 0.0000 | +0.573 | 0.093725 | 1 |
| 11 | `XGBoost::robust` | 0.124406 ± 0.0000 | +0.599 | 0.098982 | 1 |
| 12 | `FeatGRU::rel_robust` | 0.133664 ± 0.0019 | +0.166 | 0.115434 | 5 |

## I3: Learned Representation: TCN-GRU  ·  `experiments/executions/I3/S2/2026-06-24_100441_repr_gru_forecast_pretrain/metrics/predictions.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `ReprGRU_pretrained` | 0.099082 ± 0.0076 | +0.621 | 0.079028 | 5 |
| 2 | `ReprGRU_scratch` | 0.123975 ± 0.0095 | -0.458 | 0.103028 | 5 |

## B4: Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가  ·  `experiments/executions/B4/S1/2026-06-23_121057_shuffled_ablation/metrics/predictions.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `GRU_ordered` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 2 | `GRU_shuffled` | 0.130415 ± 0.0105 | +0.547 | 0.107114 | 5 |

## E1: Sequence Length Sensitivity — 이전 N run 이력 의존성  ·  `experiments/executions/E1/S1/2026-06-23_122740_sequence_length_sensitivity/metrics/predictions.csv`

| # | Model | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| 1 🏆 | `N=all` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 2 | `N=5` | 0.159363 ± 0.0052 | -5.491 | 0.139522 | 5 |
| 3 | `N=10` | 0.160976 ± 0.0054 | -2.257 | 0.139230 | 5 |
| 4 | `N=3` | 0.187086 ± 0.0101 | -6.949 | 0.178656 | 5 |
| 5 | `N=2` | 0.192569 ± 0.0111 | -14.664 | 0.187463 | 5 |
| 6 | `N=1` | 0.277772 ± 0.0167 | +nan | 0.277772 | 5 |
