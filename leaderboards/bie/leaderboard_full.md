# B/I/E Full Leaderboard (notion_id별 전 모델)

- Metric: LOCV-15 observed-VB · per-case→mean · 5-seed (RMSE/R²/MAE)
- Source: `experiments/ledger.yaml` (status=active only) · best 1줄 요약은 `leaderboard.md`
- `model_family`/`model_variant`는 `scripts/_model_taxonomy.py`로 분해(계열별 뷰는 `leaderboard_by_family.md`).
- 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard_full.py`).

## I23: Run-Position Dependent Weight Flattening  ·  `experiments/executions/class_I/I23/S1/2026-07-02_110250_runpos_weight_flattening/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | Ensemble | `flatten_a0.1` | 0.080857 ± 0.0022 | +0.775 | 0.066865 | 5 |
| 2 | Ensemble | `flatten_a0.2` | 0.080874 ± 0.0021 | +0.782 | 0.066788 | 5 |
| 3 | Ensemble | `flatten_a0.0` | 0.080965 ± 0.0022 | +0.767 | 0.067016 | 5 |
| 4 | Ensemble | `flatten_a0.3` | 0.081025 ± 0.0020 | +0.787 | 0.066748 | 5 |
| 5 | Ensemble | `flatten_a0.4` | 0.081318 ± 0.0020 | +0.792 | 0.066736 | 5 |

## I16: Full-Pool Prior-KL GatingNet Ensemble (16 models, CarryForward 제외)  ·  `experiments/executions/class_I/I16/S1/2026-07-01_114220_full_pool_gating/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | Ensemble | `prior_E_sharper` | 0.080965 ± 0.0022 | +0.767 | 0.067016 | 5 |
| 2 | Ensemble | `prior_A_sharp` | 0.081333 ± 0.0022 | +0.791 | 0.067154 | 5 |
| 3 | Ensemble | `prior_D_supersharp` | 0.082185 ± 0.0021 | +0.751 | 0.068093 | 5 |
| 4 | Ensemble | `prior_B_medium` | 0.082436 ± 0.0023 | +0.810 | 0.067377 | 5 |
| 5 | Ensemble | `prior_C_flat` | 0.085870 ± 0.0020 | +0.808 | 0.069763 | 5 |

## I22: Sequence GatingNet (causal GRU) on I16 Full-Pool  ·  `experiments/executions/class_I/I22/S1/2026-07-02_103907_seq_gating_full_pool/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | Ensemble | `SeqGate_kl1.0` | 0.081766 ± 0.0022 | +0.766 | 0.067671 | 5 |
| 2 | Ensemble | `SeqGate_kl0.5` | 0.081800 ± 0.0022 | +0.766 | 0.067691 | 5 |
| 3 | Ensemble | `SeqGate_kl0.3` | 0.081841 ± 0.0022 | +0.766 | 0.067717 | 5 |

## I11: HPO-best + GatingNet KL Ensemble (I8 base 교체)  ·  `experiments/executions/class_I/I11/S1/2026-06-30_161214_hpo_kl_ensemble/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | Ensemble | `S3_Both_I8/prior_A` | 0.083059 ± 0.0025 | +0.745 | 0.068254 | 5 |
| 2 | Ensemble | `S3_Both_I8/prior_C` | 0.083303 ± 0.0027 | +0.728 | 0.068647 | 5 |
| 3 | Ensemble | `S1_LSTM_I8/prior_A` | 0.083349 ± 0.0020 | +0.717 | 0.068341 | 5 |
| 4 | Ensemble | `S1_LSTM_I8/prior_C` | 0.083662 ± 0.0022 | +0.702 | 0.068902 | 5 |
| 5 | Ensemble | `S3_Both_I8/prior_B` | 0.083749 ± 0.0023 | +0.754 | 0.068671 | 5 |
| 6 | Ensemble | `S1_LSTM_I8/prior_B` | 0.083886 ± 0.0019 | +0.737 | 0.068536 | 5 |
| 7 | Ensemble | `S2_GRU_I8/prior_A` | 0.084052 ± 0.0008 | +0.742 | 0.068724 | 5 |
| 8 | Ensemble | `S2_GRU_I8/prior_C` | 0.084241 ± 0.0005 | +0.725 | 0.069156 | 5 |
| 9 | Ensemble | `S2_GRU_I8/prior_B` | 0.084955 ± 0.0007 | +0.750 | 0.069283 | 5 |

## I6: KL Ensemble: Noise-Aug FeatLSTM + FeatGRU + GPR  ·  `experiments/executions/class_I/I6/S1/2026-06-26_125946_noise_aug_kl_ensemble/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | Ensemble | `prior_A` | 0.084386 ± 0.0008 | +0.713 | 0.069036 | 5 |
| 2 | Ensemble | `prior_C` | 0.084672 ± 0.0006 | +0.699 | 0.069620 | 5 |
| 3 | Ensemble | `prior_B` | 0.085106 ± 0.0009 | +0.733 | 0.069274 | 5 |

## I15: IMMD + MonoReg 결합 (3-way DWA, FeatLSTM/FeatGRU)  ·  `experiments/executions/class_I/I15/S3/2026-07-01_105942_immd_monoreg_featlstm_honest/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `Baseline` | 0.084666 ± 0.0023 | +0.740 | 0.071112 | 5 |

## I14: Run-order Monotonicity-Consistency Regularization (PLPR 변형, FeatLSTM/FeatGRU)  ·  `experiments/executions/class_I/I14/S3/2026-07-01_105107_monoreg_featgru_case1_included/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatGRU | `Baseline` | 0.085404 ± 0.0024 | +0.730 | 0.069925 | 5 |

## B5: ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble  ·  `experiments/executions/class_B/B5/S5/2026-06-24_165347_gating_with_lstm_prior/metrics/predictions_kl_1.0.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | Ensemble | `kl_1.0` | 0.088358 ± 0.0000 | +0.663 | 0.072295 | 1 |

## I5: Feature Noise Augmentation — All B1 Statistical Models  ·  `experiments/executions/class_I/I5/S1/2026-06-26_105338_noise_all_b1/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `NoiseAug_a15` | 0.088379 ± 0.0007 | +0.634 | 0.074409 | 5 |
| 2 | FeatLSTM | `NoiseAug_a25` | 0.088555 ± 0.0018 | +0.624 | 0.074660 | 5 |
| 3 | FeatLSTM | `NoiseAug_a20` | 0.088645 ± 0.0014 | +0.625 | 0.074615 | 5 |
| 4 | FeatGRU | `NoiseAug_a25` | 0.089471 ± 0.0014 | +0.651 | 0.075289 | 5 |
| 5 | FeatGRU | `NoiseAug_a20` | 0.089978 ± 0.0011 | +0.665 | 0.075958 | 5 |
| 6 | FeatLSTM | `NoiseAug_a10` | 0.090038 ± 0.0012 | +0.613 | 0.075967 | 5 |
| 7 | FeatLSTM | `NoiseAug_a30` | 0.090924 ± 0.0012 | +0.567 | 0.076541 | 5 |
| 8 | FeatGRU | `NoiseAug_a30` | 0.090930 ± 0.0011 | +0.605 | 0.076430 | 5 |
| 9 | FeatGRU | `NoiseAug_a15` | 0.091615 ± 0.0005 | +0.653 | 0.077060 | 5 |
| 10 | FeatGRU | `NoiseAug_a10` | 0.094355 ± 0.0009 | +0.620 | 0.079515 | 5 |
| 11 | FeatLSTM | `Baseline` | 0.095941 ± 0.0015 | +0.494 | 0.080787 | 5 |
| 12 | FeatTCN | `NoiseAug_a30` | 0.102154 ± 0.0027 | +0.664 | 0.084820 | 5 |
| 13 | FeatTCN | `NoiseAug_a25` | 0.102272 ± 0.0022 | +0.665 | 0.084752 | 5 |
| 14 | FeatTCN | `NoiseAug_a20` | 0.102662 ± 0.0025 | +0.657 | 0.085181 | 5 |
| 15 | FeatGRU | `Baseline` | 0.103401 ± 0.0024 | +0.473 | 0.087309 | 5 |
| 16 | FeatTCN | `NoiseAug_a15` | 0.104541 ± 0.0020 | +0.639 | 0.086515 | 5 |
| 17 | FeatTCN | `NoiseAug_a10` | 0.107243 ± 0.0016 | +0.610 | 0.088494 | 5 |
| 18 | BNN | `NoiseAug_a25` | 0.112254 ± 0.0019 | +0.676 | 0.092604 | 5 |
| 19 | BNN | `NoiseAug_a20` | 0.112532 ± 0.0017 | +0.676 | 0.092699 | 5 |
| 20 | BNN | `NoiseAug_a30` | 0.112566 ± 0.0023 | +0.672 | 0.092541 | 5 |
| 21 | FeatTCN | `Baseline` | 0.112844 ± 0.0016 | +0.547 | 0.092967 | 5 |
| 22 | BNN | `NoiseAug_a15` | 0.113239 ± 0.0019 | +0.673 | 0.093353 | 5 |
| 23 | XGBoost | `NoiseAug_a20` | 0.113932 ± 0.0031 | +0.671 | 0.089725 | 5 |
| 24 | XGBoost | `NoiseAug_a10` | 0.114040 ± 0.0052 | +0.648 | 0.088055 | 5 |
| 25 | XGBoost | `NoiseAug_a25` | 0.114254 ± 0.0049 | +0.674 | 0.089802 | 5 |
| 26 | BNN | `NoiseAug_a10` | 0.114383 ± 0.0026 | +0.666 | 0.094675 | 5 |
| 27 | XGBoost | `Baseline` | 0.114486 ± 0.0010 | +0.643 | 0.087490 | 5 |
| 28 | XGBoost | `NoiseAug_a15` | 0.114796 ± 0.0047 | +0.658 | 0.089691 | 5 |
| 29 | XGBoost | `NoiseAug_a30` | 0.116585 ± 0.0010 | +0.654 | 0.092128 | 5 |
| 30 | BNN | `Baseline` | 0.116715 ± 0.0046 | +0.648 | 0.097021 | 5 |
| 31 | SVR | `Baseline` | 0.117887 ± 0.0000 | +0.617 | 0.098532 | 5 |
| 32 | SVR | `NoiseAug_a10` | 0.118196 ± 0.0016 | +0.624 | 0.098549 | 5 |
| 33 | RandomForest | `NoiseAug_a10` | 0.118689 ± 0.0032 | +0.639 | 0.095144 | 5 |
| 34 | GPR | `NoiseAug_a10` | 0.118872 ± 0.0019 | +0.623 | 0.095449 | 5 |
| 35 | SVR | `NoiseAug_a15` | 0.118943 ± 0.0015 | +0.621 | 0.099079 | 5 |
| 36 | GPR | `NoiseAug_a15` | 0.119285 ± 0.0019 | +0.623 | 0.096381 | 5 |
| 37 | RandomForest | `NoiseAug_a25` | 0.119453 ± 0.0049 | +0.646 | 0.095119 | 5 |
| 38 | SVR | `NoiseAug_a20` | 0.119849 ± 0.0010 | +0.619 | 0.099656 | 5 |
| 39 | ElasticNet | `NoiseAug_a25` | 0.119995 ± 0.0040 | +0.658 | 0.099067 | 5 |
| 40 | Lasso | `NoiseAug_a30` | 0.120053 ± 0.0048 | +0.658 | 0.098570 | 5 |
| 41 | RandomForest | `NoiseAug_a15` | 0.120281 ± 0.0023 | +0.638 | 0.096888 | 5 |
| 42 | GPR | `NoiseAug_a20` | 0.120348 ± 0.0023 | +0.619 | 0.097888 | 5 |
| 43 | ElasticNet | `NoiseAug_a30` | 0.120441 ± 0.0057 | +0.659 | 0.098855 | 5 |
| 44 | SVR | `NoiseAug_a25` | 0.120611 ± 0.0012 | +0.618 | 0.099924 | 5 |
| 45 | GPR | `Baseline` | 0.120632 ± 0.0000 | +0.594 | 0.095671 | 5 |
| 46 | RandomForest | `NoiseAug_a20` | 0.120872 ± 0.0036 | +0.636 | 0.096550 | 5 |
| 47 | SVR | `NoiseAug_a30` | 0.120976 ± 0.0016 | +0.620 | 0.099635 | 5 |
| 48 | ElasticNet | `NoiseAug_a20` | 0.121651 ± 0.0035 | +0.642 | 0.100963 | 5 |
| 49 | RandomForest | `NoiseAug_a30` | 0.121652 ± 0.0036 | +0.631 | 0.096682 | 5 |
| 50 | GPR | `NoiseAug_a25` | 0.121673 ± 0.0029 | +0.613 | 0.099391 | 5 |
| 51 | Lasso | `NoiseAug_a25` | 0.121715 ± 0.0048 | +0.643 | 0.100390 | 5 |
| 52 | RandomForest | `Baseline` | 0.122419 ± 0.0006 | +0.618 | 0.099361 | 5 |
| 53 | GPR | `NoiseAug_a30` | 0.123047 ± 0.0034 | +0.608 | 0.100829 | 5 |
| 54 | Lasso | `NoiseAug_a20` | 0.123540 ± 0.0046 | +0.621 | 0.102420 | 5 |
| 55 | ElasticNet | `NoiseAug_a15` | 0.123611 ± 0.0038 | +0.618 | 0.103078 | 5 |
| 56 | Ridge | `NoiseAug_a25` | 0.124368 ± 0.0047 | +0.604 | 0.102991 | 5 |
| 57 | ElasticNet | `Baseline` | 0.124436 ± 0.0000 | +0.585 | 0.103164 | 5 |
| 58 | ElasticNet | `NoiseAug_a10` | 0.124448 ± 0.0032 | +0.603 | 0.103418 | 5 |
| 59 | Ridge | `NoiseAug_a30` | 0.124502 ± 0.0056 | +0.606 | 0.102801 | 5 |
| 60 | Ridge | `NoiseAug_a20` | 0.125003 ± 0.0036 | +0.596 | 0.103832 | 5 |
| 61 | FeatureMLP | `NoiseAug_a20` | 0.125037 ± 0.0065 | +0.543 | 0.104664 | 5 |
| 62 | FeatureMLP | `NoiseAug_a15` | 0.125285 ± 0.0065 | +0.535 | 0.104728 | 5 |
| 63 | FeatureMLP | `NoiseAug_a10` | 0.125332 ± 0.0069 | +0.533 | 0.104541 | 5 |
| 64 | FeatureMLP | `NoiseAug_a25` | 0.125395 ± 0.0062 | +0.547 | 0.104978 | 5 |
| 65 | Lasso | `NoiseAug_a15` | 0.125754 ± 0.0044 | +0.593 | 0.104818 | 5 |
| 66 | Ridge | `NoiseAug_a15` | 0.125801 ± 0.0035 | +0.587 | 0.105096 | 5 |
| 67 | FeatureMLP | `NoiseAug_a30` | 0.126285 ± 0.0062 | +0.548 | 0.105514 | 5 |
| 68 | FeatureMLP | `Baseline` | 0.126352 ± 0.0069 | +0.523 | 0.104980 | 5 |
| 69 | Lasso | `Baseline` | 0.127551 ± 0.0000 | +0.562 | 0.105496 | 5 |
| 70 | Lasso | `NoiseAug_a10` | 0.128118 ± 0.0029 | +0.567 | 0.106602 | 5 |
| 71 | PLSR | `NoiseAug_a30` | 0.128167 ± 0.0053 | +0.570 | 0.106669 | 5 |
| 72 | PLSR | `NoiseAug_a25` | 0.128674 ± 0.0044 | +0.562 | 0.107486 | 5 |
| 73 | Ridge | `NoiseAug_a10` | 0.129051 ± 0.0025 | +0.559 | 0.108497 | 5 |
| 74 | PLSR | `NoiseAug_a20` | 0.129839 ± 0.0036 | +0.549 | 0.109169 | 5 |
| 75 | PLSR | `NoiseAug_a15` | 0.131466 ± 0.0027 | +0.533 | 0.111114 | 5 |
| 76 | PLSR | `NoiseAug_a10` | 0.133467 ± 0.0023 | +0.513 | 0.113221 | 5 |
| 77 | PLSR | `Baseline` | 0.134729 ± 0.0000 | +0.497 | 0.114003 | 5 |
| 78 | Ridge | `Baseline` | 0.138453 ± 0.0000 | +0.479 | 0.116613 | 5 |

## I1: Ablation: Feature component  ·  `experiments/executions/class_I/I1/S6/2026-07-06_140551_feature_component_3stat/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `Delta+Meta` | 0.093037 ± 0.0015 | +0.530 | 0.078090 | 5 |
| 2 | FeatGRU | `Raw+Delta+Meta` | 0.096094 ± 0.0036 | +0.583 | 0.079380 | 5 |
| 3 | FeatGRU | `Delta+Meta` | 0.096631 ± 0.0006 | +0.574 | 0.080306 | 5 |
| 4 | FeatLSTM | `Raw+Delta+Meta` | 0.100552 ± 0.0022 | +0.302 | 0.082813 | 5 |
| 5 | FeatGRU | `Raw+Delta` | 0.104348 ± 0.0038 | +0.520 | 0.087820 | 5 |
| 6 | FeatLSTM | `Raw+Delta` | 0.108302 ± 0.0057 | +0.332 | 0.089735 | 5 |
| 7 | XGBoost | `Delta+Meta` | 0.115984 ± 0.0000 | +0.633 | 0.090503 | 1 |
| 8 | RandomForest | `Raw+Delta+Meta` | 0.119409 ± 0.0009 | +0.619 | 0.098319 | 5 |
| 9 | XGBoost | `Delta` | 0.119859 ± 0.0000 | +0.612 | 0.093207 | 1 |
| 10 | RandomForest | `Raw+Delta` | 0.120046 ± 0.0009 | +0.614 | 0.098857 | 5 |
| 11 | XGBoost | `Raw+Delta` | 0.121227 ± 0.0000 | +0.576 | 0.096173 | 1 |
| 12 | FeatGRU | `Raw+Meta` | 0.121504 ± 0.0037 | -0.279 | 0.102469 | 5 |
| 13 | FeatGRU | `Delta` | 0.121640 ± 0.0024 | +0.288 | 0.099794 | 5 |
| 14 | XGBoost | `Raw+Delta+Meta` | 0.121839 ± 0.0000 | +0.586 | 0.096553 | 1 |
| 15 | RandomForest | `Delta+Meta` | 0.121971 ± 0.0004 | +0.621 | 0.099459 | 5 |
| 16 | FeatLSTM | `Delta` | 0.122259 ± 0.0022 | +0.465 | 0.100545 | 5 |
| 17 | RandomForest | `Delta` | 0.122403 ± 0.0004 | +0.614 | 0.100498 | 5 |
| 18 | FeatLSTM | `Raw+Meta` | 0.133209 ± 0.0019 | -0.763 | 0.110489 | 5 |
| 19 | FeatGRU | `Raw` | 0.137343 ± 0.0038 | -0.700 | 0.113415 | 5 |
| 20 | FeatLSTM | `Raw` | 0.140940 ± 0.0028 | -0.849 | 0.117147 | 5 |
| 21 | XGBoost | `Raw+Meta` | 0.144886 ± 0.0000 | +0.431 | 0.115323 | 1 |
| 22 | RandomForest | `Raw+Meta` | 0.157540 ± 0.0013 | +0.365 | 0.126535 | 5 |
| 23 | RandomForest | `Raw` | 0.159260 ± 0.0012 | +0.358 | 0.127995 | 5 |
| 24 | XGBoost | `Raw` | 0.166615 ± 0.0000 | +0.261 | 0.136597 | 1 |

## B1: Comparison: Feature-based Model  ·  `experiments/executions/class_B/B1/S10/2026-07-06_115904_final_all_models/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `Baseline` | 0.094252 ± 0.0018 | +0.493 | 0.079453 | 5 |
| 2 | CarryForward | `Baseline` | 0.096361 ± 0.0000 | +0.741 | 0.083703 | 1 |
| 3 | FeatGRU | `Baseline` | 0.100995 ± 0.0014 | +0.458 | 0.084687 | 5 |
| 4 | ReprTCN | `Baseline` | 0.105975 ± 0.0084 | +0.299 | 0.088796 | 5 |
| 5 | WDCNN | `Baseline` | 0.108799 ± 0.0060 | +0.689 | 0.088684 | 5 |
| 6 | FeatTCN | `Baseline` | 0.112825 ± 0.0020 | +0.542 | 0.092626 | 5 |
| 7 | XGBoost | `Baseline` | 0.115710 ± 0.0000 | +0.637 | 0.088764 | 1 |
| 8 | BNN | `Baseline` | 0.115958 ± 0.0032 | +0.655 | 0.096539 | 5 |
| 9 | SVR | `Baseline` | 0.117829 ± 0.0000 | +0.618 | 0.098473 | 1 |
| 10 | GPR | `Baseline` | 0.120439 ± 0.0000 | +0.596 | 0.095381 | 1 |
| 11 | RandomForest | `Baseline` | 0.122061 ± 0.0006 | +0.620 | 0.099320 | 5 |
| 12 | ReprGRU | `Baseline` | 0.122137 ± 0.0142 | -0.287 | 0.101304 | 5 |
| 13 | ElasticNet | `Baseline` | 0.123367 ± 0.0000 | +0.588 | 0.102160 | 1 |
| 14 | Lasso | `Baseline` | 0.126718 ± 0.0000 | +0.564 | 0.104504 | 1 |
| 15 | ReprLSTM | `Baseline` | 0.126920 ± 0.0100 | -0.267 | 0.106952 | 5 |
| 16 | FeatureMLP | `Baseline` | 0.127014 ± 0.0076 | +0.515 | 0.105450 | 5 |
| 17 | PLSR | `Baseline` | 0.134185 ± 0.0000 | +0.500 | 0.113503 | 1 |
| 18 | Ridge | `Baseline` | 0.138250 ± 0.0000 | +0.479 | 0.116443 | 1 |
| 19 | Unknown | `SignalCNN` | 0.181807 ± 0.0036 | +0.170 | 0.139669 | 5 |
| 20 | Unknown | `han2025_symbolicRegression_initA` | 0.230787 ± 0.0219 | -0.467 | 0.185236 | 5 |
| 21 | Unknown | `han2025_symbolicRegression_initB` | 0.232292 ± 0.0258 | -0.544 | 0.185892 | 5 |
| 22 | Unknown | `han2025_symbolicRegression_initC` | 0.236965 ± 0.0333 | -0.606 | 0.191949 | 5 |
| 23 | Unknown | `SignalLSTM` | 0.240321 ± 0.0160 | -0.730 | 0.193241 | 5 |
| 24 | Unknown | `SignalGRU` | 0.253634 ± 0.0122 | -1.306 | 0.201989 | 5 |

## B4: Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가  ·  `experiments/executions/class_B/B4/S2/2026-07-03_101420_shuffled_ablation_repr/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `ordered` | 0.094252 ± 0.0018 | +0.493 | 0.079453 | 5 |
| 2 | FeatGRU | `ordered` | 0.100995 ± 0.0014 | +0.458 | 0.084687 | 5 |
| 3 | ReprTCN | `ordered` | 0.105975 ± 0.0084 | +0.299 | 0.088796 | 5 |
| 4 | FeatTCN | `ordered` | 0.112825 ± 0.0020 | +0.542 | 0.092626 | 5 |
| 5 | ReprGRU | `ordered` | 0.120578 ± 0.0132 | -0.257 | 0.099973 | 5 |
| 6 | ReprLSTM | `ordered` | 0.126583 ± 0.0104 | -0.290 | 0.106355 | 5 |
| 7 | FeatTCN | `shuffled` | 0.127582 ± 0.0063 | +0.514 | 0.104731 | 5 |
| 8 | FeatLSTM | `shuffled` | 0.131994 ± 0.0147 | +0.504 | 0.108484 | 5 |
| 9 | FeatGRU | `shuffled` | 0.140106 ± 0.0138 | +0.443 | 0.114037 | 5 |
| 10 | ReprTCN | `shuffled` | 0.151164 ± 0.0070 | +0.379 | 0.120337 | 5 |
| 11 | ReprGRU | `shuffled` | 0.161237 ± 0.0134 | -0.053 | 0.125574 | 5 |
| 12 | ReprLSTM | `shuffled` | 0.172953 ± 0.0204 | -0.065 | 0.136785 | 5 |

## B2: Ablation: Segment  ·  `experiments/executions/class_B/B2/S1/2026-06-23_173526_segment_ablation/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `Full` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| 2 | FeatLSTM | `Exclude_exit` | 0.097713 ± 0.0028 | +0.588 | 0.083517 | 5 |
| 3 | FeatGRU | `Full` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 4 | FeatGRU | `Exclude_exit` | 0.112530 ± 0.0038 | +0.468 | 0.097194 | 5 |
| 5 | XGBoost | `Full` | 0.114232 ± 0.0000 | +0.640 | 0.087469 | 1 |
| 6 | XGBoost | `Exclude_exit` | 0.114537 ± 0.0000 | +0.669 | 0.088812 | 1 |
| 7 | RandomForest | `Full` | 0.122419 ± 0.0006 | +0.618 | 0.099361 | 5 |
| 8 | RandomForest | `Exclude_exit` | 0.123666 ± 0.0012 | +0.598 | 0.101974 | 5 |

## I2: Delta Representation Ablation  ·  `experiments/executions/class_I/I2/S1/2026-06-23_171620_delta_representation_ablation/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `baseline` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| 2 | FeatLSTM | `robust` | 0.100100 ± 0.0025 | +0.657 | 0.086167 | 5 |
| 3 | FeatGRU | `robust` | 0.102881 ± 0.0034 | +0.614 | 0.089325 | 5 |
| 4 | FeatGRU | `baseline` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 5 | FeatLSTM | `rel` | 0.105166 ± 0.0022 | +0.631 | 0.086609 | 5 |
| 6 | FeatGRU | `rel` | 0.109232 ± 0.0055 | +0.588 | 0.090582 | 5 |
| 7 | XGBoost | `baseline` | 0.114232 ± 0.0000 | +0.640 | 0.087469 | 1 |
| 8 | XGBoost | `rel_robust` | 0.120469 ± 0.0000 | +0.623 | 0.093196 | 1 |
| 9 | FeatLSTM | `rel_robust` | 0.121281 ± 0.0046 | +0.231 | 0.103280 | 5 |
| 10 | XGBoost | `rel` | 0.124301 ± 0.0000 | +0.573 | 0.093725 | 1 |
| 11 | XGBoost | `robust` | 0.124406 ± 0.0000 | +0.599 | 0.098982 | 1 |
| 12 | FeatGRU | `rel_robust` | 0.133664 ± 0.0019 | +0.166 | 0.115434 | 5 |

## I3: Learned Representation: CNN Encoder x Cell x Pretrain Grid  ·  `experiments/executions/class_I/I3/S2/2026-06-24_100441_repr_gru_forecast_pretrain/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | ReprGRU | `pretrained` | 0.099082 ± 0.0076 | +0.621 | 0.079028 | 5 |
| 2 | ReprGRU | `scratch` | 0.123975 ± 0.0095 | -0.458 | 0.103028 | 5 |

## E1: Sequence Length Sensitivity — 이전 N run 이력 의존성  ·  `experiments/executions/class_E/E1/S1/2026-06-23_122740_sequence_length_sensitivity/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatGRU | `N=all` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 2 | FeatGRU | `N=5` | 0.159363 ± 0.0052 | -5.491 | 0.139522 | 5 |
| 3 | FeatGRU | `N=10` | 0.160976 ± 0.0054 | -2.257 | 0.139230 | 5 |
| 4 | FeatGRU | `N=3` | 0.187086 ± 0.0101 | -6.949 | 0.178656 | 5 |
| 5 | FeatGRU | `N=2` | 0.192569 ± 0.0111 | -14.664 | 0.187463 | 5 |
| 6 | FeatGRU | `N=1` | 0.277772 ± 0.0167 | +nan | 0.277772 | 5 |

## I21: Material-Conditioned Training  ·  `experiments/executions/class_I/I21/S1/2026-07-02_090155_material_conditioned_locv/metrics/predictions.csv`

| # | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|
| 1 🏆 | FeatLSTM | `FeatLSTM` | 0.117770 ± 0.0010 | +0.462 | 0.101302 | 5 |
