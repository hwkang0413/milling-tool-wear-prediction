# B/I/E Leaderboard — grouped by model family

- Metric: LOCV-15 observed-VB · per-case→mean · 5-seed (RMSE/R²/MAE)
- 같은 `model_family` 내에서 RMSE 오름차순. Ensemble 항목은 family=`Ensemble`로 별도 묶음.
- 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard.py`).

## Ensemble  (best=0.080965)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| I16: Full-Pool Prior-KL GatingNet Ensemble (16 models, CarryForward 제외) | `prior_E_sharper` | 0.080965 ± 0.0022 | +0.767 | 0.067016 | 5 |
| I11: HPO-best + GatingNet KL Ensemble (I8 base 교체) | `S3_Both_I8/prior_A` | 0.083059 ± 0.0025 | +0.745 | 0.068254 | 5 |
| I6: KL Ensemble: Noise-Aug FeatLSTM + FeatGRU + GPR | `prior_A` | 0.084386 ± 0.0008 | +0.713 | 0.069036 | 5 |
| B5: ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble | `kl_1.0` | 0.088358 ± 0.0000 | +0.663 | 0.072295 | 1 |

## FeatLSTM  (best=0.084666)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| I15: IMMD + MonoReg 결합 (3-way DWA, FeatLSTM/FeatGRU) | `Baseline` | 0.084666 ± 0.0023 | +0.740 | 0.071112 | 5 |
| I5: Feature Noise Augmentation — All B1 Statistical Models | `NoiseAug_a15` | 0.088379 ± 0.0007 | +0.634 | 0.074409 | 5 |
| B1: Comparison: Feature-based Model | `Baseline` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| B2: Ablation: Segment | `Full` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| I2: Delta Representation Ablation | `baseline` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |

## FeatGRU  (best=0.085404)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| I14: Run-order Monotonicity-Consistency Regularization (PLPR 변형, FeatLSTM/FeatGRU) | `Baseline` | 0.085404 ± 0.0024 | +0.730 | 0.069925 | 5 |
| I1: Ablation: Feature component | `Delta+Meta` | 0.095122 ± 0.0016 | +0.634 | 0.080454 | 5 |
| B4: Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가 | `GRU_ordered` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| E1: Sequence Length Sensitivity — 이전 N run 이력 의존성 | `N=all` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |

## ReprGRU  (best=0.099082)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| I3: Learned Representation: TCN-GRU | `pretrained` | 0.099082 ± 0.0076 | +0.621 | 0.079028 | 5 |
