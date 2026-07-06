# Raw feature vs Delta feature 비교

생성: `scripts/analyze_raw_vs_delta_feature.py` (B2/B1과 동일 추출 파이프라인)

## 정의
- **센서/stat**: 4센서 AC+vT+vS+aS × 4-stat(mean, rms, std, absmax) = 16 feature, segment=Full
- **raw**: 각 run에서 추출한 절대 feature 값
- **delta**: `raw − (해당 case 첫 run의 raw)` — 모델 입력으로 실제 쓰는 표현(+meta 3 = 19-dim)

## 산출물
- `figures/raw_features_by_case.{png,svg}` — 16패널(4센서×4stat), case별 trajectory (x=run progress)
- `figures/delta_features_by_case.{png,svg}` — 동일, delta. 모든 case가 0에서 출발
- `figures/raw_vs_delta_quant.{png,svg}` — (1) pooled VB |Spearman| (2) between-case baseline 분산
- `data/raw_delta_features_long.csv` — case×run별 raw__/delta__ 16열 + VB + observed + progress
- `data/raw_vs_delta_quant.csv` — feature별 정량 지표

## 핵심 결과
| 지표 | raw | delta |
|---|--:|--:|
| pooled \|Spearman(feat, VB)\| (16 feat 평균) | 0.507 | **0.560** |
| within-case \|Spearman\| (참고) | 0.760 | 0.760 (동일) |
| between-case baseline 분산 (평균) | 0.853 | **0.000** |

- **within-case 상관은 raw=delta로 수학적으로 동일**(delta=raw−상수 → 순위 불변). 따라서 delta의 이점은 case 내부가 아니라 **case 간 정렬**에 있다.
- delta는 case별 baseline 오프셋(raw 분산 0.85)을 제거 → 모든 case를 한데 모았을 때(pooled) VB와의 단조 관계가 강해짐(0.51→0.56). 모델은 case identity 없이 LOCV로 학습하므로 이 pooled 신호가 곧 학습 가능한 신호.
- feature별 이득은 **AC·rms/std/absmax, aS·mean/rms에서 큼**(+0.13~+0.24), vT·*·vS는 미미하거나 소폭 감소 → delta의 이점은 센서/stat에 따라 다르다.
