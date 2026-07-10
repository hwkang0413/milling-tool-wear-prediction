# Autoregressive Run-Sequence Model 계획

작성일: 2026-07-08  
작성자: CODEX 에이전트  
상태: planning-only / 미구현  
후보 실험명: `I25_S1_autoregressive_run_sequence`  
후보 모델명: `AR-FeatGRU`, `AR-FeatLSTM`

## 1. 결론

Autoregressive 기반 run-sequence 모델은 현재 프로젝트에 자연스럽게 추가할 수 있다.
핵심 차이는 기존 `FeatGRU`/`FeatLSTM`이 과거 run의 **feature vector 이력**만 쓰는 반면,
autoregressive 모델은 이전 timestep의 **wear 출력값**도 입력으로 쓴다는 점이다.

프로토콜은 아래와 같이 정의한다.

```text
train: x_t + y_{t-1}^{true} 사용 허용
test : x_t + yhat_{t-1}만 사용, y_{t-1}^{true} 재주입 금지
```

즉 test fold에서는 label re-injection을 하지 않고, held-out case 전체 trajectory를
free-running rollout으로 예측한다. train fold의 true previous VB 사용은 teacher forcing으로
간주한다.

## 2. 기존 모델과의 차이

### 현재 Run-level Sequential Approach

```text
h_t    = GRU(x_t, h_{t-1})
yhat_t = head(h_t)
```

- 입력: `x_t = Delta+Meta 15-dim`
- 이력: 과거 run feature vector가 hidden state에 누적
- 사용하지 않는 것: `yhat_{t-1}`, `y_{t-1}^{true}`

### 제안 Autoregressive Run-Sequence Approach

```text
z_t    = concat(x_t, u_{t-1})
h_t    = GRU(z_t, h_{t-1})
yhat_t = head(h_t)
```

`u_{t-1}` 정의:

- train teacher forcing: `u_{t-1} = y_{t-1}^{true}`
- train scheduled sampling: `u_{t-1} = y_{t-1}^{true}` 또는 `yhat_{t-1}`의 확률적 혼합
- test rollout: `u_{t-1} = yhat_{t-1}`

첫 run의 `u_0`은 별도 start token으로 처리한다.

## 3. 연구 질문

1. 이전 VB 값을 train에서 teacher forcing으로 제공하면 현재 `FeatLSTM`/`FeatGRU`보다 RMSE가
   낮아지는가?
2. test rollout에서 자기 예측값을 재입력할 때 누적 오차가 어느 case/run 구간에서 커지는가?
3. scheduled sampling이 pure teacher forcing 대비 exposure bias를 줄이는가?
4. 이 방식이 단일 sequence 모델의 약점인 Case 1 비단조 trajectory, late-run drift, 고마모
   구간 오차를 개선하는가?

## 4. 모델 후보

### 4.1 `AR-FeatGRU-TF`

가장 단순한 teacher-forced autoregressive GRU.

- train: 항상 previous true VB 입력
- test: 항상 previous prediction 입력
- 장점: 구현이 간단하고 prev-VB 신호의 잠재 이득을 가장 직접적으로 측정
- 단점: train/test 입력 분포 차이가 큼

### 4.2 `AR-FeatGRU-SS`

Scheduled sampling 적용 GRU.

- train 초기: true previous VB 비율 높음
- train 후반: predicted previous VB 비율 증가
- test: previous prediction만 사용
- 장점: test rollout 조건과 학습 조건의 차이를 완화
- 단점: seed 민감도와 학습 불안정성 증가 가능

### 4.3 `AR-FeatLSTM-TF` / `AR-FeatLSTM-SS`

동일 설계를 LSTM cell에 적용한다. 현재 공식 baseline에서 `FeatLSTM`이 `FeatGRU`보다 강하므로
GRU와 LSTM을 모두 비교한다.

### 4.4 `OraclePrevVB`

진단 전용 상한선.

- train: previous true VB
- test: previous true VB
- 공식 결과로 사용하지 않음
- 목적: previous VB 정보 자체가 갖는 최대 이득을 추정
- 표기: `oracle / label-reinjection diagnostic only`

## 5. 입력 표현

기본 입력은 현행 B-class 공식 A5와 맞춘다.

```text
x_t = Delta+Meta 15-dim
    = 4 sensors x 3 stats(rms, std, absmax) delta
      + DOC/feed/material
```

autoregressive scalar는 target normalization 후 붙인다.

```text
y_norm = (y - train_mean) / train_std
z_t    = concat(x_t, y_prev_norm)
```

따라서 모델 입력 차원은 `15 + 1 = 16`이다.

## 6. Start Token 정책

첫 run에는 previous VB가 없다. 기본 정책은 아래 순서로 둔다.

1. 기본: normalized start token `0.0`  
   의미: train fold 평균 VB를 previous input으로 둠.
2. ablation: learned scalar start token
3. ablation: physical zero VB를 train normalization한 값

공식 arm은 `0.0`으로 시작한다. 이유는 fold별 target scaling 후 가장 안정적이고, 별도 파라미터를
늘리지 않으며, case별 true 첫 VB를 test에 재주입하지 않기 때문이다.

## 7. 학습 프로토콜

### 7.1 LOCV 구조

- outer split: LOCV-15
- test case: held-out 1 case 전체 run trajectory
- train cases: 나머지 case들
- metric: LOCV-15 observed-VB-only RMSE
- EXTRAPOLATED_RUNS: 현행 B1_S12와 동일하게 포함
- target scaling: train cases의 VB만으로 `mean/std` 계산

### 7.2 Teacher Forcing 학습

train case별 sequence를 시간순으로 unroll한다.

```text
prev_in_0 = start_token
for t in 1..T:
    pred_t = model_step(x_t, prev_in_{t-1}, h_{t-1})
    loss  += mse(pred_t, y_t)
    prev_in_t = y_t^{true}
```

loss는 모든 valid train timestep에 대해 계산한다.

### 7.3 Scheduled Sampling 학습

epoch에 따라 teacher forcing ratio를 줄인다.

```text
p_tf(epoch) = max(p_min, 1 - epoch / warmdown_epochs)
```

후보 기본값:

- `p_min = 0.2`
- `warmdown_epochs = 0.7 * total_epochs`
- sampling 단위: case별 timestep

학습 안정성을 위해 `prev_pred.detach()`를 기본으로 한다. BPTT가 이전 prediction 입력 경로까지
길게 연결되는 full differentiable rollout은 별도 ablation으로만 둔다.

### 7.4 Test Rollout

test case에서는 label을 입력에 절대 넣지 않는다.

```text
prev_in_0 = start_token
for t in 1..T_test:
    pred_t = model_step(x_t, prev_in_{t-1}, h_{t-1})
    prev_in_t = pred_t
```

observed/non-observed 여부는 metric 계산에만 사용한다. test의 observed VB도 입력에는 쓰지 않는다.

## 8. Leakage 정책

허용:

- train fold 내부에서 `y_{t-1}^{true}`를 teacher forcing 입력으로 사용
- train fold target으로 `y_t^{true}` 사용
- test fold label은 metric 계산에만 사용

금지:

- test fold에서 `y_{t-1}^{true}` 입력
- test fold observed run label을 다음 run 예측에 carry-forward
- 전체 dataset 기준 target scaler fit
- held-out case의 VB를 이용한 start token, calibration, scheduled sampling 보정

이 정책은 "test에서 label re-injection 금지"를 기준으로 한다. 기존 `cai2020_hybridLSTM`의
`prev_run_VB` 제거 정책과는 다르다. 해당 제거는 test뿐 아니라 입력 설계 전체에서 prev true VB를
제외한 보수적 기준이었고, 본 계획은 train teacher forcing을 명시적으로 허용하는 새 실험이다.

## 9. 구현 계획

### 9.1 설정 파일

추가 후보:

- `configs/models/autoregressive_featgru.yaml`
- `configs/models/autoregressive_featlstm.yaml`

포함 항목:

- `input_representation: Delta+Meta 15-dim + prev_vb_input`
- `cell_type: GRU|LSTM`
- `hidden_size: 256`
- `num_layers: 3`
- `dropout: 0.1`
- `head_hidden: 32`
- `teacher_forcing_mode: tf|scheduled_sampling`
- `start_token: normalized_zero`
- `test_rollout: free_running`

### 9.2 모델 모듈

추가 후보:

- `milling_experiment_framework/models/dl/autoregressive_feature_rnn.py`

핵심 API:

```python
forward_train(x_seq, y_seq, lengths, mode) -> pred_seq
rollout(x_seq, lengths, start_token) -> pred_seq
```

`forward_train`은 teacher forcing 또는 scheduled sampling을 수행하고, `rollout`은 label-free
prediction만 수행한다.

### 9.3 Runner

추가 후보:

- `scripts/run_I25_S1_autoregressive_run_sequence.py`

기존 `run_B1_S12_all16_3stat_official_baseline.py`의 Delta+Meta 빌더와 RNN 학습 루프를
재사용한다.

출력:

- `predictions.csv`
- `locv_metrics.csv`
- `vb_trajectories.{png,svg}`
- `rollout_diagnostics.csv`
- `manifest.json`

`rollout_diagnostics.csv`에는 아래를 저장한다.

- `case`
- `run`
- `y_true`
- `y_pred`
- `prev_input_type` (`start`, `teacher`, `pred`)
- `prev_input_value`
- `abs_error`
- `cumulative_abs_error`

## 10. 실험 설계

### S1: Basic Autoregressive Comparison

목적: autoregressive previous prediction 구조가 기존 Feat 계열보다 나은지 확인.

arms:

- `FeatGRU` baseline: B1_S12 값 재사용
- `FeatLSTM` baseline: B1_S12 값 재사용
- `AR-FeatGRU-TF`
- `AR-FeatLSTM-TF`

판정:

- `AR-FeatLSTM-TF`가 FeatLSTM 0.093037보다 낮은지
- `AR-FeatGRU-TF`가 FeatGRU 0.096631보다 낮은지
- case별 late-run error가 줄어드는지

### S2: Scheduled Sampling

목적: teacher forcing의 exposure bias 완화.

arms:

- `AR-FeatGRU-SS`
- `AR-FeatLSTM-SS`
- ratio schedule ablation: `p_min = 0.0, 0.2, 0.5`

판정:

- S1 대비 rollout RMSE 개선
- seed variance 감소 여부
- late-run cumulative drift 감소 여부

### S3: Oracle Upper Bound

목적: previous true VB 정보량의 상한 추정.

arms:

- `OraclePrevVB-GRU`
- `OraclePrevVB-LSTM`

주의:

- 공식 성능표에 넣지 않음
- 논문에는 diagnostic/oracle로만 언급 가능
- test label re-injection이므로 B-class official protocol과 분리

### S4: Start Token Ablation

목적: 첫 run 초기조건 민감도 확인.

arms:

- normalized train mean (`0.0`)
- learned BOS scalar
- physical zero normalized by train scaler

판정:

- Case 1/12 및 early-run RMSE 변화
- 전체 RMSE 변화가 0.001 mm 이상인지

## 11. 검증 계획

unit tests:

- train forward shape: `[B, T, F] -> [B, T]`
- rollout shape와 no-label path 확인
- scheduled sampling에서 `prev_pred.detach()` 적용 확인
- padded timestep mask loss 제외 확인
- start token broadcast 확인

smoke test:

- 1 seed
- 2 LOCV folds
- 3 epochs
- CPU 실행 가능
- `predictions.csv` row 수와 observed mask sanity check

full run:

- 5 seeds
- LOCV-15
- 200 epochs
- B1_S12와 같은 A5/A2/A8 기준

## 12. 주요 리스크

### Exposure Bias

train에서는 true previous VB를 보고, test에서는 predicted previous VB를 본다. pure teacher forcing은
성능이 좋아 보여도 rollout에서 급격히 무너질 수 있다. S2 scheduled sampling을 반드시 같이 본다.

### Error Accumulation

초반 run의 작은 오차가 후반 run에서 커질 수 있다. `cumulative_abs_error`와 run-position별 RMSE를
별도 산출한다.

### CarryForward Baseline과의 혼동

previous VB 계열 모델은 naive carry-forward와 비교해야 한다. 단, test에서 true VB를 carry-forward하면
oracle이므로 공식 비교에는 넣지 않는다. 공식 비교 대상은 label-free rollout만 가능하다.

### Case 1 Non-Monotone

autoregressive 모델은 이전 prediction을 강하게 믿기 때문에 비단조 VB case에서 오히려 악화될 수 있다.
Case 1은 반드시 별도 분해한다.

## 13. 성공 기준

1차 성공:

- `AR-FeatLSTM-SS` 또는 `AR-FeatGRU-SS`가 현행 FeatLSTM 0.093037보다 낮은 RMSE 달성
- 5-seed 평균 기준 개선폭 `>= 0.003 mm`

2차 성공:

- late-run RMSE 감소
- Case 12 또는 고마모 case 개선
- seed variance가 기존 Feat 계열보다 커지지 않음

실패 판정:

- RMSE가 FeatLSTM보다 높음
- Oracle arm만 개선되고 label-free rollout arm은 개선 없음
- scheduled sampling으로도 cumulative drift가 줄지 않음

## 14. 논문 서술 위치

성공 시:

- Run-level Sequential Approach의 확장 실험으로 배치
- "previous wear state as an autoregressive latent input"으로 설명
- test-time label-free rollout을 명시

실패 시:

- Future Work 또는 ablation note로 유지
- 결론: previous true VB의 정보량은 크지만, label-free rollout의 exposure bias와 누적오차가
  NASA LOCV에서는 이득을 상쇄

## 15. 현재 액션

현 시점에서는 구현하지 않는다. 이 문서는 모델 설계와 실험 프로토콜을 고정하기 위한 계획서다.
실제 구현은 사용자가 `I25_S1_autoregressive_run_sequence` 실행을 명시적으로 지시할 때 진행한다.

# 향후 계획
- Class-E #5로 등록할 예정