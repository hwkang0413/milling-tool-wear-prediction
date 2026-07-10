# B/I/E Leaderboard (policy-compliant)

- Metric: LOCV-15 observed-VB · per-case→mean · 5-seed (RMSE/R²/MAE)
- Source: `experiments/ledger.yaml` (status=active only)
- `model_family`/`model_variant`/`is_ensemble`은 `scripts/_model_taxonomy.py`로 분해(계열별로 묶어 보려면 `leaderboard_by_family.md` 참고).
- 비통제/구정책 결과는 아래 *Excluded*로 분리. 자동 생성 — 수정 금지(생성기: `scripts/gen_leaderboard.py`).

| # | Class | Exp | Family | Variant | RMSE | R² | MAE | seeds |
|---|---|---|---|---|---|---|---|---|
| 1 🏆 | I | I22: Sequence GatingNet (causal GRU) on I16 Full-Pool | **Ensemble** | `SeqGate_kl1.0` | 0.081763 ± 0.0021 | +0.766 | 0.067671 | 5 |
| 2 | I | I11: HPO-best + GatingNet KL Ensemble (I8 base 교체) | **Ensemble** | `S3_Both_I8/prior_A` | 0.083099 ± 0.0026 | +0.744 | 0.068262 | 5 |
| 3 | I | I6: KL Ensemble: Noise-Aug FeatLSTM + FeatGRU + GPR | **Ensemble** | `prior_A` | 0.084417 ± 0.0008 | +0.713 | 0.069057 | 5 |
| 4 | I | I15: IMMD + MonoReg 결합 (3-way DWA, FeatLSTM/FeatGRU/FeatTCN) | FeatLSTM | `Baseline` | 0.084566 ± 0.0011 | +0.732 | 0.070676 | 5 |
| 5 | I | I23: Run-Position Dependent Weight Flattening | **Ensemble** | `flatten_a0.0` | 0.085197 ± 0.0011 | +0.738 | 0.070271 | 5 |
| 6 | I | I14: Run-order Monotonicity-Consistency Regularization (PLPR 변형, FeatLSTM/FeatGRU/FeatTCN) | FeatLSTM | `Baseline` | 0.086352 ± 0.0020 | +0.623 | 0.071310 | 5 |
| 7 | I | I5: Feature Noise Augmentation — All B1 Statistical Models | FeatLSTM | `NoiseAug_a20` | 0.087677 ± 0.0015 | +0.629 | 0.073668 | 5 |
| 8 | B | B5: ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble | **Ensemble** | `kl_0.01` | 0.087902 ± 0.0000 | +0.676 | 0.072310 | 1 |
| 9 | I | I16: Full-Pool Prior-KL GatingNet Ensemble (16 models, CarryForward 제외) | **Ensemble** | `prior_D_supersharp` | 0.088743 ± 0.0012 | +0.679 | 0.072532 | 5 |
| 10 | B | B1: Comparison: Feature-based Model | FeatLSTM | `Baseline` | 0.093037 ± 0.0015 | +0.530 | 0.078090 | 5 |
| 11 | B | B4: Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가 | FeatLSTM | `ordered` | 0.093037 ± 0.0015 | +0.530 | 0.078090 | 5 |
| 12 | I | I1: Ablation: Feature component | FeatLSTM | `Delta+Meta` | 0.093037 ± 0.0015 | +0.530 | 0.078090 | 5 |
| 13 | B | B2: Ablation: Segment | FeatLSTM | `Full` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| 14 | I | I2: Delta Representation Ablation | FeatLSTM | `baseline` | 0.095934 ± 0.0014 | +0.496 | 0.080759 | 5 |
| 15 | E | E4: Learned Representation: CNN Encoder x Cell x Pretrain Grid | ReprGRU | `pretrained` | 0.099082 ± 0.0076 | +0.621 | 0.079028 | 5 |
| 16 | E | E1: Sequence Length Sensitivity — 이전 N run 이력 의존성 | FeatGRU | `N=all` | 0.103496 ± 0.0021 | +0.469 | 0.087392 | 5 |
| 17 | I | I21: Material-Conditioned Training | FeatLSTM | `FeatLSTM` | 0.117770 ± 0.0010 | +0.462 | 0.101302 | 5 |

## Excluded (non-policy / 구 정책 — 비교 제외)

| Exp | Status | Reason |
|---|---|---|
| I17: FeatLSTM Feature Pool 확장 + 상관계수 중복 식별 | discarded |  |
| B7: 고정 센서(AC+vT+vS+aS) 개별 모델 평가 | superseded | Notion 폐기. 4센서(A3 준수)지만 ε-RMSE loss 미준수. 직전 잠정 best의 근거였음.
 |
| B5-old: Sensor Subset Search per Model | superseded | Notion 폐기. 고정 센서 정책 채택으로 own-best subset 탐색 폐지. |
| E3: Case 1 Non-Monotone VB 분석 | superseded | Notion 폐기(분석 페이지). 진단 내용은 methods §8에 보존. |
| E4: Case 12 Delta Baseline 편이 분석 | superseded | Notion 폐기(분석 페이지). 진단 내용은 methods §8에 보존. |
| E5: PHM2010 Feature-GRU LOCV baseline | superseded | 후속연구. Notion 미등록. |
| E6: PHM2010 Delta-feature 비대칭 해소 | superseded | 후속연구. Notion 미등록. |
| ?: Prefix 비율 고정값 접근 (H12~H16) | discarded | GRU prefix=80%→0.081977이나 인접 비율과 단절된 단일 지점, 일반화 보장 없음 + A7(입력길이 Full) 정책 위배 → 배제.
 |
| ?: Cai2020 hybrid LSTM 재현 | discarded | 0.0626이나 test 시점 이전 run 실측 VB를 입력으로 사용(비현실적 leakage) → 배제.
 |
