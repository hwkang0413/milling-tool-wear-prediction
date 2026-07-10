# E7 외부 논문 4편 재구현 — 누락 파라미터 보완 상세 기록

작성일: 2026-07-10
대상 실험: E7(Computational Efficiency Analysis), `experiments/ledger.yaml` id=`hardware-performance-analysis`

이 문서는 E7_S2~S5에서 재구현한 4개 외부 논문 각각에 대해, (1) 논문이 실제로 명시한 값,
(2) 논문에 없는(또는 불충분한) 값, (3) 우리가 채운 대체값과 그 근거를 파라미터 단위로
정리한다. 각 항목의 요약본은 `configs/techniques/*.yaml`의 `hyperparameters`/
`deviations_from_paper` 필드에도 있으나, 이 문서는 그 근거를 더 상세히 서술한다.

원칙: **논문에 없는 값은 이 프로젝트의 표준 학습 관행(Adam, MSE, 200 epoch, LOCV-15,
observed-VB-only, 5-seed)을 기본값으로 채택**하고, 논문이 실제로 명시한 값이 있으면
그 값을 우선 채택한다. 아키텍처 구조 자체(셀 종류, 레이어 배치 등)는 논문 원안을 따르되,
채널 수/차원처럼 논문 미기재인 경우 이 프로젝트의 대응 공식 아키텍처(FeatLSTM/FeatTCN 등)
값을 재사용한다(원 논문에도 없고 이 프로젝트에도 없는 값을 임의로 새로 만들지 않기 위함).

---

## 1. Otic et al. (2025) — Factored-LSTM

논문: "Optimized LSTM neural networks for material damage predictions", Nuclear Engineering
and Design. 소스: `docs/papers/2025_Optimized LSTM neural networks for material damage predictions.pdf`
구현: `scripts/_otic2025_factored_lstm.py`, `configs/techniques/otic2025_factored_lstm.yaml`

### 논문이 명시한 것
- 아키텍처: 표준 LSTM의 4개 게이트+candidate cell 가중치를 하나의 결합 행렬로 합친 뒤(Eq.1),
  그 결합 행렬을 저랭크 인수분해(Eq.4-6, Kuchaiev & Ginsburg 2018 인용)
- 손실: MSE (모니터링 지표는 MAE)
- 논문 자체 실험: 2-layer, 16-unit LSTM(표준·factored 양쪽), window=34(ACF/PACF로 결정),
  Case6 제외, 파라미터 4305→2713(약 40% 절감)

### 논문에 없는 것 → 우리가 채운 값

| 파라미터 | 논문 상태 | 우리가 채운 값 | 근거 |
|---|---|---|---|
| Optimizer | 미기재 | Adam | 프로젝트 표준(전 실험 공통) |
| Learning rate | 미기재 | 1e-3 | 프로젝트 표준 초기값 |
| Weight decay | 미기재 | 1e-4 | 프로젝트 표준 초기값 |
| Batch size | 미기재 | (case-level full-batch, 배치 개념 자체 없음) | 이 프로젝트는 case 전체 run-sequence를 1개 샘플로 취급하는 seq2seq 학습이라 mini-batch 개념이 원래 없음 — 논문의 batch 미기재는 이 구조 불일치와 무관 |
| Epoch 수 | 미기재(수렴 곡선만 그림) | 200 | 프로젝트 표준(다른 모든 DL 실험과 동일) |
| **Rank r** | **"problem-dependent, may require tuning"**(명시적으로 미확정) | **32** | hidden=256, input_dim=15 기준 파라미터를 큰 폭으로 줄이는 값을 목표로 선택(288K→83K, -71%). 논문 자체가 실제 실행한 16-unit 모델의 rank를 명시 안 해서 그 값을 참조할 수 없었음 |
| Hidden size | 2-layer/**16-unit**(토이 모델) | **256** | 논문 토이 모델을 그대로 쓰지 않고, 이 프로젝트 공식 아키텍처(`configs/models/featlstm.yaml`)의 hidden_size와 맞춰 "우리 스케일에서" 효과를 봄 |
| Layer 수 | 2-layer | **1-layer** | §"standard_1layer 구성" 논의에서 설명한 대로, 셀 메커니즘(표준 vs factored)만 단일 변수로 격리하기 위해 의도적으로 1-layer로 단순화 — 공식 3-layer FeatLSTM과의 비교가 아니라 "같은 1-layer에서 셀만 바꾼 대조군"이 목적 |
| Window/시퀀스 길이 | 34-step 슬라이딩 윈도우(ACF/PACF로 결정) | case 전체 run-sequence(가변 길이, 평균 ~11 run) | 이 프로젝트는 애초에 windowing을 안 쓰고 case 전체를 한 시퀀스로 학습하는 구조(B1/I8 공식 파이프라인과 동일) — 논문의 window 개념 자체가 이 프로젝트 구조와 다름 |
| 정량 RMSE 목표 | **없음**(정성적 "거의 동일" 주장만) | (재현 목표 없음, 자체 LOCV-15/Fixed-split으로 평가) | 논문이 숫자를 안 줘서 애초에 "논문 수치 재현"이 불가능 — 우리 자체 프로토콜로 self-contained 비교(standard_1layer vs factored_1layer)만 수행 |

---

## 2. "A Reproducible Benchmark for Tool Wear Prediction Using NASA Milling Dataset" (AAIML 2026)

소스: `docs/papers/2026_A_Reproducible_Benchmark_for_Tool_Wear_Prediction_Using_NASA_Milling_Dataset.pdf`
구현: `scripts/run_E7_S3_benchmark2026_extratrees_lstm.py`, `configs/techniques/benchmark2026_extratrees_lstm.yaml`

### 논문이 명시한 것
- MI(mutual information) 기반 feature 선택으로 72개 중 51개 선택
- 결측 VB를 ExtraTrees 회귀(관측 VB로 학습)로 보정
- LSTM HPO grid: L1 unit {64/128/256}, L2 unit {32/64/128}, dropout {0.2/0.3/0.4}, LR
  {1e-3/5e-4/2e-4}, dense unit {16/32/64}, batch {16/32} — **최종 채택 조합**: 128→64 unit,
  dropout 0.4, LR 5e-4, dense 64, batch 16
- 파라미터 145,281개, 학습시간 16.29±3.90s/run, 추론 14.34±3.78ms/sample

### 논문에 없는 것 → 우리가 채운 값

| 파라미터 | 논문 상태 | 우리가 채운 값 | 근거 |
|---|---|---|---|
| Loss function | 미기재 | MSE | 프로젝트 표준 |
| Optimizer | 미기재 | Adam | 프로젝트 표준 |
| Epoch 수 | 미기재 | 200 | 프로젝트 표준 |
| 시퀀스 windowing 방식 | 미기재(통계 feature를 어떤 단위로 LSTM에 넣는지 불명) | case 전체 run-sequence 1개 입력(우리 표준 seq2seq 구조) | 논문에 "LSTM에 넣는 시퀀스 단위"가 전혀 설명 안 돼 있어 가장 자연스러운 해석(run 단위 시계열)을 채택 |
| Batch size | 16(HPO 채택값 명시) | (미적용, case-level full-batch) | 위 Otic2025와 동일한 이유 — 구조적으로 batch 개념이 없음. 참고 기록만 남김 |
| **센서 수/feature 수** | **6센서·72-feature(51 선택)라고 명시하나 6×9=54로 산술 불일치**(논문 자체 오류, subagent 조사로 확인) | **프로젝트 고정 4센서(AC+vT+vS+aS) Delta+Meta 3-stat 15-dim** + 그 위에 MI SelectKBest(**k=10**) | 논문 수치 자체가 내적으로 안 맞아 그대로 재현이 불가능. 이 프로젝트의 고정 센서/feature 정책(`feedback_fixed_sensor_policy`)을 기반으로 논문의 "MI 선택"이라는 핵심 아이디어만 이식 |
| hidden_size(우리 구현 채택값) | 128→64(2-layer 감소형) | **128**(2-layer, uniform) | 논문 채택값 그대로 따르되 uniform 2-layer로 단순화(감소형 128→64 구조를 nn.LSTM 표준 API로 표현하기 어려워 균일 128로 근사) — `configs/techniques/benchmark2026_extratrees_lstm.yaml`의 `hidden_size: 128` |
| head_hidden | dense 64(논문 채택값) | 64 | 논문 값 그대로 채택 |
| LR/dropout | 5e-4 / 0.4(논문 채택값) | 5e-4 / 0.4 | 논문 값 그대로 채택 |
| Seed 수 | 15-seed | **5-seed** | 프로젝트 표준(비용 절감), 논문과 다름을 결과 표에 명시 |
| Protocol | 고정 단일분할(train 11/test={11,12,15,16}) | **LOCV-15(최종)** + Fixed-split(참고, 논문 원안 재현용) | 사용자 지시(2026-07-10)로 LOCV-15를 최종 채택, Fixed-split은 논문 원안과의 직접 비교용으로 부록 보존 |

---

## 3. Mo et al. (2023) — S-DNN Stacking

소스: `docs/papers/2023_A cumulative descriptor enhanced ensemble deep neural networks method for remaining useful life prediction of cutting tools.pdf`
구현: `scripts/_mo2023_sdnn_base_nets.py`, `scripts/run_E7_S4_mo2023_sdnn_stacking.py`,
`configs/techniques/mo2023_sdnn_stacking.yaml`

### 논문이 명시한 것 (NASA Case2, Table 9 기준)
- 4개 베이스 러너: RNN/GRU/LSTM(1-layer, 32-unit) + 1D-CNN(3-layer, 128→64→32)
- lr=0.001, batch=128, epochs=100, window=1024(80-shift), sliding window on raw 9000-sample 신호
- 메타모델: Ridge-based AdaBoost(8개 후보 메타모델 중 최우승, Table 6)
- 고정분할: train 11케이스, test={11,12,15,16}(다른 3편 중 benchmark2026과 동일 분할)

### 논문에 없는 것 → 우리가 채운 값

| 파라미터 | 논문 상태 | 우리가 채운 값 | 근거 |
|---|---|---|---|
| Loss function | 명시적 수식 없음(MSE로 추정) | MSE | 사용된 지표(RMSE/MAE)로 미루어 MSE가 가장 자연스러운 선택 |
| LR/epochs | **명시됨**(0.001/100) | 0.001 / 100 | 논문 값 그대로 채택(다른 3편과 달리 이 값들은 실제로 논문에 있었음) |
| Adaboost n_estimators | "26(cumulative feats)/11(raw feats)" 두 값 중 cumulative descriptor용 26을 사용한다고 명시 | **26** | cumulative descriptor를 안 쓰는 우리 구현에서도 base 구성이 유사해 26을 그대로 채택(11은 raw-feature 전용 값이라 우리 delta-feature 구조엔 26이 더 근접) |
| **입력 표현/windowing** | **raw 9000-sample 신호를 1024-length/80-shift 슬라이딩 윈도우로 절단, 4-base에 직접 입력** | **case 전체 run-sequence(Delta+Meta 3-stat 15-dim)** — 이 프로젝트의 표준 표현 | raw 고주파 windowing 엔진(1024/80-shift) 재구현은 이 프로젝트의 feature-engineering 파이프라인 전체와 어긋나는 별도 트랙이라 범위 밖으로 판단 — 대신 "4-base stacking + Ridge-Adaboost meta"라는 앙상블 구조 자체만 이식 |
| Cumulative descriptor | 논문의 핵심 성분 중 하나(제목에도 포함) | **미적용** | 이 프로젝트에서 이미 `E3_S1`(cumulative-descriptor-ablation)로 NEGATIVE 확인됨 — 중복 검증 대신 "스태킹 구조 자체의 순수 효과"만 분리해서 봄 |
| Batch size | 128 | (미적용, case-level full-batch) | Otic2025/benchmark2026과 동일 이유 |
| Stacking fold 수 | 5-fold(Fig.6/7) | 5 | 논문 값 그대로 채택 |
| Protocol | 고정분할만 | **LOCV-15(최종)** + Fixed-split(참고) | 2026-07-10 사용자 지시로 LOCV-15 확장 — outer LOCV-15 fold마다 5-fold stacking을 새로 도는 nested 구조라 계산량이 15배(1287.9초 소요) |

---

## 4. Sun et al. (2025) — KA-TCN + Knowledge Embedding

소스: `docs/papers/2025_Tool digital twin based on knowledge embedding for precision CNC machine tools Wear prediction for collaborative multi-tool.pdf`
구현: `scripts/_sun2025_katcn.py`, `scripts/run_E7_S5_sun2025_katcn_knowledge.py`,
`configs/techniques/sun2025_katcn_knowledge.yaml`

### 논문이 명시한 것
- KA-TCN: TCN 백본 + 출력층을 KAN(B-spline basis expansion, Eq.8)으로 교체
- Knowledge embedding: 공정변수 코드(process code) + 마모상태 코드(wear-state code, 별도
  분류기 stacked-ensemble 출력)를 feature에 concat
- 학습률 lr=0.0005(Table 3), 1000~5000 iteration(데이터셋별 상이)
- 원 논문은 NASA에서 wear prediction을 수행한 적 없음(imputation 검증에만 사용) — PHM2010·
  자체 grinding 데이터에서만 KA-TCN 평가

### 논문에 없는 것 → 우리가 채운 값

| 파라미터 | 논문 상태 | 우리가 채운 값 | 근거 |
|---|---|---|---|
| Loss function | 미기재(재구성 손실+KL은 BI-CVAE 모듈 얘기, KA-TCN 자체는 없음) | MSE | 프로젝트 표준 |
| Optimizer | "Adam-like"이라고만 서술, 세부 미기재 | Adam | 프로젝트 표준(논문 서술과도 부합) |
| Epoch/iteration 수 | 1000~5000(데이터셋별 상이, NASA 미해당) | 200 epoch | 프로젝트 표준(다른 실험과 동일 기준으로 비교하기 위함) |
| **TCN 채널/레이어 수** | **미기재** | 3-layer, channels=64, kernel=3 | 이 프로젝트 공식 FeatTCN 아키텍처(`configs/models/feattcn.yaml` 계열)를 그대로 재사용 — 논문에도 없고 우리도 새로 만들 근거가 없어 기존 검증된 값을 채택 |
| **KAN grid size/spline 차수** | **미기재**(B-spline basis라고만 서술) | order-1(선형 hat basis), grid_size=8 | 고차 B-spline은 De Boor 재귀 구현이 필요해 실용적으로 단순화 — "learnable basis 조합으로 출력층을 대체한다"는 논문의 핵심 아이디어는 유지하되 구현 난이도를 낮춤 |
| **Wear-state code** | 별도 학습된 stacked-ensemble 분류기(GB+LinearSVC+KNN+RF+메타) 출력 | **누적 가공시간(process_info.time)을 train-only min-max 정규화**한 값 | 원 논문 방식(라벨 VB로 학습한 분류기)을 그대로 쓰면 A9(인과 제약) 위반 가능성이 있어, VB를 전혀 안 쓰고 "현재까지 얼마나 가공이 진행됐는지"를 대신 인코딩하는 causal proxy로 대체. 마모 진행 정도를 근사하되 라벨 누출 없음 |
| Process code | DOC/feed/speed 효과의 quantized 코드 | DOC×feed의 train-only min-max 정규화 값 | 원 논문의 "공정변수 효과 코드"를 이 데이터셋에서 구할 수 있는 가장 직접적인 형태(DOC·feed 곱)로 근사 |
| 4-모듈 파이프라인 중 screening/BI-CVAE | 원 논문은 screening(STFT+CNN+BiGRU+Adaboost)과 BI-CVAE 결측보정 모듈도 포함 | **미구현**(KA-TCN+knowledge 예측 모듈만) | 이 프로젝트 데이터는 이미 정제돼 있어 screening이 불필요하고, 결측 보정은 이미 A9/observed-VB-only 정책으로 별도 처리 중이라 중복 구현 배제 |
| Protocol | 논문 자체가 NASA로 평가한 적 없음(비교 대상 없음) | **LOCV-15(최종)** + Fixed-split(참고) | 목표 재현 수치가 없어 처음부터 자체 프로토콜만 사용, 2026-07-10 Fixed-split도 추가했다가 최종적으로 LOCV-15로 통일 |

---

## 공통 원칙 요약

1. **논문에 값이 있으면 그 값을 최우선 채택** (Mo2023의 lr/epochs, benchmark2026의 HPO 채택값 등)
2. **논문에 없으면 프로젝트 표준값**(MSE/Adam/200epoch/LOCV-15/5-seed)으로 대체 — 4편에 걸쳐 일관되게 적용
3. **아키텍처 차원(채널/hidden size)이 논문에 없으면 이 프로젝트의 대응 공식 모델 값을 재사용** — 임의의 새 숫자를 만들지 않음(FeatTCN 채널=64, FeatLSTM hidden=256 등)
4. **라벨(VB) 누출 위험이 있는 논문 원안 구성요소는 causal proxy로 대체**(Sun2025 wear-state code)
5. **이 프로젝트 범위와 근본적으로 안 맞는 모듈은 생략**(Mo2023 raw-signal windowing, Sun2025 screening/BI-CVAE) — 재구현 범위를 "논문의 핵심 novelty"로 한정하고 그 사실을 명시
6. **정량 목표 수치가 없는 경우**(Otic2025, Sun2025) 논문 수치 재현이 아니라 자체 프로토콜 내 상대 비교로 목적을 재정의

## 관련 문서
- `configs/techniques/{otic2025_factored_lstm,benchmark2026_extratrees_lstm,mo2023_sdnn_stacking,sun2025_katcn_knowledge}.yaml` — 런타임에 실제 로드되는 값(이 문서의 요약 소스)
- `experiments/ledger.yaml` id=`hardware-performance-analysis` — 실행 결과와 결론
- Notion E7 페이지: https://app.notion.com/p/3983fe1c1eaf80ae9d7dca8de394140f
