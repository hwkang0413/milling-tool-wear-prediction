# Li2026 LSTM 이식 검토 메모

작성일: 2026-07-06  
작성자: CODEX 에이전트  
상태: review-only / 실험 편입 보류  
검토 대상: `li2026_LSTM.ipynb`

## 결론

`li2026_LSTM.ipynb`의 모델을 현재 프로젝트의 B1 평가 프로토콜에 맞춰 실제 구현하거나
실험에 추가하지 않는다.

프로젝트 결정은 다음과 같다.

- 저자의 구현 의도 자체가 논문 서술과 불일치한다고 판단한다.
- 따라서 이 코드를 그대로 이식하면 원 논문 재현도 아니고, 현재 B1 controlled comparison도 아닌
  혼합 변형이 된다.
- 현 시점에서는 `configs/models/li2026_lstm.yaml`, B1 실행 스크립트, leaderboard 항목을 만들지
  않는다.

## 확인된 notebook 구조

노트북은 하나의 독립 실행형 파이프라인으로 구성돼 있다.

- `mill.mat`에서 6개 센서와 공정 정보를 읽어 feature table을 생성한다.
- 센서별 feature는 통계, 주파수, wavelet energy를 포함한다.
  - 통계: RMS, variance, maximum, skewness, kurtosis, peak-to-peak
  - 주파수: spectral skewness, spectral kurtosis
  - wavelet: db4, level 3 energy percent
- Mutual Information으로 top-51 feature를 고른다.
- ExtraTreesRegressor로 missing VB를 재구성한다.
- 최종 LSTM은 tabular feature vector를 `(samples, timesteps=1, features)`로 reshape해서 학습한다.
- test split은 LOCV가 아니라 material/case 조건 기반 고정 holdout이다.

## 현재 프로젝트와 맞지 않는 지점

1. **평가 프로토콜 불일치**
   - 현재 프로젝트의 NASA 기준은 LOCV-15, observed-VB-only RMSE, per-case 평균이다.
   - 노트북은 특정 material/case 조합을 test로 두는 고정 holdout이다.

2. **라벨 사용 정책 불일치**
   - 노트북은 ExtraTrees로 missing VB를 채운 뒤 예측 모델을 학습한다.
   - 현재 프로젝트는 보간/대치된 VB를 시퀀스 연속성에는 사용할 수 있어도, observed-VB-only 평가와
     라벨 재유입 금지 원칙을 유지한다.

3. **feature selection leakage 위험**
   - 노트북의 MI top-51 selection은 전체 cleaned table에서 수행된다.
   - LOCV에 맞추려면 feature selection은 fold 내부 train set에서만 수행해야 한다.

4. **FeatLSTM과 다른 모델 의미**
   - FeatLSTM은 run sequence 전체를 입력으로 받아 run-to-run 의존성을 학습한다.
   - `li2026_LSTM.ipynb`의 LSTM은 timestep=1 tabular model이므로 실제 run-sequence LSTM이 아니다.

5. **논문 재현성 불명확**
   - 사용자의 판단에 따라, 저자 구현 의도 자체가 논문과 맞지 않는 것으로 본다.
   - 이 상태에서 프로젝트 프로토콜에 맞게 고치면 "논문 재현"이라는 의미가 더 약해진다.

## 재검토 조건

나중에 다시 검토하려면 먼저 아래 조건을 만족해야 한다.

- 논문에서 의도한 실제 입력 표현, split, missing-label 처리, LSTM sequence 정의를 명확히 확정한다.
- MI feature selection과 missing VB 처리를 LOCV-safe하게 재설계한다.
- 실험 목적을 둘 중 하나로 고정한다.
  - paper-faithful reproduction
  - B1 프로토콜 위의 adapted baseline
- 그 결정 이후에만 `configs/models/<lastname><year>_<approach>.yaml`과 runner를 추가한다.

현재 상태에서는 문서 기록만 남기고 실험 편입은 보류한다.
