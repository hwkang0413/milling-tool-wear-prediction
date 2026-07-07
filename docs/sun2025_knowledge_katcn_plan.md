# Sun2025 knowledge-embedded KA-TCN 검토 및 구현 계획

작성일: 2026-07-06  
작성자: CODEX 에이전트  
상태: planning-only / 미구현  
대상 논문: `docs/papers/2025_Tool digital twin based on knowledge embedding for precision CNC machine tools Wear prediction for collaborative multi-tool.pdf`

## 결론

Sun et al. 2025의 최종 wear prediction 모듈인 **knowledge-embedded KA-TCN**은 프로젝트의
분류 기준상 Run-level Sequential Approach 계열로 볼 수 있다. 공구별 machining pass/run의
wear trajectory를 시간축으로 보고, TCN으로 장기 의존성을 모델링하기 때문이다.

다만 논문은 **NASA milling dataset에서 최종 wear prediction을 수행하지 않는다**. NASA는
BI-CVAE missing wear value completion 검증에만 사용되고, KA-TCN prediction 평가는 PHM2010과
자체 grinding wheel dataset에서 수행된다. 따라서 NASA B1/ICTC 라인에 적용한다면 이는
논문 재현이 아니라 **Sun2025 방법론의 NASA LOCV 적응 구현**이다.

## 프로젝트 내 구현 여부

현재 정확한 구현은 없다.

없는 구성:

- KA-TCN
- KAN/B-spline 기반 nonlinear head
- BI-CVAE missing wear completion
- hierarchical stacking wear-state classifier
- process knowledge + wear-state knowledge embedding

가까운 기존 자산:

- `FeatTCN`: Delta+Meta run-sequence 위의 run-axis TCN
- `ReprTCN`: raw-signal representation + run-axis TCN
- `TCNBlock`/`TCNEncoder`: TCN 기본 블록

따라서 구현한다면 기존 TCN 자산을 재사용하되, KAN head와 knowledge embedding 계층은 새로
추가해야 한다.

## 구현 시 실험 성격

권장 위치는 B-class가 아니라 **I-class adapted-method experiment**다.

이유:

- 원 논문은 NASA에서 KA-TCN prediction을 하지 않았다.
- knowledge embedding은 현재 B-class A5/A6 입력정책을 확장한다.
- wear-state code를 true VB에서 만들면 누수 위험이 있어 fold-safe 설계가 필요하다.
- 논문 수치와 직접 비교할 수 없다.

후보 명칭:

- `Sun2025 Knowledge-Embedded KA-TCN`
- 후보 id: `sun2025-knowledge-katcn`
- 후보 실행명: `I24_S1_sun2025_knowledge_katcn`

현재는 후보명만 기록하고, ledger/Notion 실험 항목은 만들지 않는다.

## 구현 계획

1. **설정 파일 추가**
   - `configs/models/sun2025_knowledge_katcn.yaml`
   - 논문 출처와 deviation을 명시한다.
   - 주요 deviation:
     - original: PHM2010/grinding wheel에서 KA-TCN prediction
     - ours: NASA LOCV-15 adapted prediction
     - NASA 원 논문 결과와 직접 비교 불가

2. **입력 표현 정의**
   - 기본 feature: 현재 공식 A5 `Delta+Meta 15-dim`.
   - process knowledge code:
     - `DOC`, `feed`, `material`을 fold-train 기준으로 정규화/encoding.
     - `time`은 기존 H8 결과상 leakage/무효 이슈가 있어 기본 제외.
   - wear-state knowledge code:
     - official arm: train fold에서만 state classifier를 학습하고 test fold state를 예측해 사용.
     - diagnostic arm: true VB 기반 oracle state는 누수이므로 공식 결과 제외.

3. **모델 모듈 추가**
   - `milling_experiment_framework/models/dl/kan_layer.py`
     - B-spline basis + learnable coefficient 기반 `KANLinear`.
   - `milling_experiment_framework/models/dl/knowledge_katcn_regressor.py`
     - 입력: `[B, S, F]` run-sequence.
     - TCNBlock 3층, dilation `1, 2, 4`.
     - KAN head로 per-run VB 예측.
     - padded sequence mask 지원.

4. **wear-state classifier**
   - 원 논문: GB, Linear SVC, KNN, RF base learner + Logistic Regression meta learner.
   - NASA adaptation:
     - fold-train observed VB만으로 wear state bin 정의.
     - 후보 state: low/mid/high 또는 initial/steady/sharp.
     - train fold에서 classifier 학습.
     - test fold에서는 signal/process feature로 state를 예측.

5. **실험 runner**
   - 후보 파일: `scripts/run_I24_S1_sun2025_knowledge_katcn.py`
   - 기존 B1/B4 runner 패턴 재사용.
   - 프로토콜:
     - LOCV-15
     - observed-VB-only RMSE
     - EXTRAPOLATED_RUNS 포함
     - stochastic 5-seed
     - `predictions.csv`, `locv_metrics.csv`, `vb_trajectories.{png,svg}` 산출

6. **ablation**
   - `FeatTCN` baseline
   - `KA-TCN_no_knowledge`
   - `KA-TCN_process_only`
   - `KA-TCN_process+predicted_state`
   - `KA-TCN_process+oracle_state`는 diagnostic only

7. **검증**
   - unit test:
     - KAN layer shape/gradient
     - KATCN mask handling
     - wear-state classifier fold isolation
   - smoke:
     - `--smoke`, 1 seed, 3 epochs
   - full:
     - 5-seed LOCV
   - 판정:
     - FeatTCN 대비 개선 여부
     - FeatLSTM 대비 개선 여부
     - Case 1/12 영향
     - process/state knowledge가 실제로 순이익을 내는지

## 보류 이유

현 시점에서는 구현하지 않는다.

- NASA에 대한 원 논문 KA-TCN prediction 결과가 없으므로 재현 실험으로 주장할 수 없다.
- knowledge embedding 설계가 현재 B-class 통제변수와 충돌한다.
- wear-state code는 설계에 따라 쉽게 라벨 누수가 생긴다.
- 기존 B1 3-stat 재실행이 먼저 필요하다.

따라서 현재 문서는 계획 기록이며, 실제 구현은 사용자가 명시적으로 재개를 지시할 때만 진행한다.
