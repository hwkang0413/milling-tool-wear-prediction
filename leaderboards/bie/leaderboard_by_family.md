# B/I/E Leaderboard — grouped by model family

- Metric: LOCV-15 observed-VB · per-case→mean · 5-seed (RMSE/R²/MAE)
- 같은 `model_family` 내에서 RMSE 오름차순. Ensemble 항목은 family=`Ensemble`로 별도 묶음.
- 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard.py`).

## Ensemble  (best=0.081763)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| I22: Sequence GatingNet (causal GRU) on I16 Full-Pool | `SeqGate_kl1.0` | 0.081763 ± 0.0021 | +0.766 | 0.067671 | 5 |
| I11: HPO-best + GatingNet KL Ensemble (I8 base 교체) | `S3_Both_I8/prior_A` | 0.083099 ± 0.0026 | +0.744 | 0.068262 | 5 |
| I6: KL Ensemble: Noise-Aug FeatLSTM + FeatGRU + GPR | `prior_A` | 0.084417 ± 0.0008 | +0.713 | 0.069057 | 5 |
| I23: Run-Position Dependent Weight Flattening | `flatten_a0.0` | 0.085197 ± 0.0011 | +0.738 | 0.070271 | 5 |
| B5: ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble | `kl_0.01` | 0.087902 ± 0.0000 | +0.676 | 0.072310 | 1 |
| I16: Full-Pool Prior-KL GatingNet Ensemble (16 models, CarryForward 제외) | `prior_D_supersharp` | 0.088743 ± 0.0012 | +0.679 | 0.072532 | 5 |

## FeatLSTM  (best=0.084566)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| I15: IMMD + MonoReg 결합 (3-way DWA, FeatLSTM/FeatGRU/FeatTCN) | `Baseline` | 0.084566 ± 0.0011 | +0.732 | 0.070676 | 5 |
| I14: Run-order Monotonicity-Consistency Regularization (PLPR 변형, FeatLSTM/FeatGRU/FeatTCN) | `Baseline` | 0.086352 ± 0.0020 | +0.623 | 0.071310 | 5 |
| I5: Feature Noise Augmentation — All B1 Statistical Models | `NoiseAug_a20` | 0.087677 ± 0.0015 | +0.629 | 0.073668 | 5 |
| B1: Comparison: Feature-based Model | `Baseline` | 0.093037 ± 0.0015 | +0.530 | 0.078090 | 5 |
| B4: Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가 | `ordered` | 0.093037 ± 0.0015 | +0.530 | 0.078090 | 5 |
| I1: Ablation: Feature component | `Delta+Meta` | 0.093037 ± 0.0015 | +0.530 | 0.078090 | 5 |
| B2: Ablation: Segment | `Full` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| I2: Delta Representation Ablation | `baseline` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| I21: Material-Conditioned Training | `FeatLSTM` | 0.117770 ± 0.0010 | +0.462 | 0.101302 | 5 |

## ReprGRU  (best=0.099082)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| E4: Learned Representation: CNN Encoder x Cell x Pretrain Grid | `pretrained` | 0.099082 ± 0.0076 | +0.621 | 0.079028 | 5 |

## FeatGRU  (best=0.103496)

| Exp | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|
| E1: Sequence Length Sensitivity — 이전 N run 이력 의존성 | `N=all` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
