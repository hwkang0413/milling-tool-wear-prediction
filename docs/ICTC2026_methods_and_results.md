# ICTC 2026 — 시도한 방법 & 결과 정리

VB(공구 flank wear) 예측을 위해 지금까지 시도한 접근과 그 결과를 한 곳에 정리한다.
판정 범례: ✅ 채택 · ⚠️ 중립/무이득 · ❌ 기각 · 🔴 폐기(인용금지) · 🚧 진행/미완.
(기준일 2026-06-23, 2026-07-03 부분 갱신[B1_S7/B1_S8/B4_S2/E3_S1], 2026-07-06 부분 갱신[§13.6 configs/ 단일출처]. 실험 ID/매핑 단일 출처는 `experiments/ledger.yaml`, 배경은 `ICTC2026_research_context.md`.)

> 🔤 표기(기호·모델명·용어) 통일은 `docs/notation.md` 참조 (원본은 Notion Knowledge Base → Notation). (2026-07-02)

---

## 0. 한 줄 요약

- **핵심 가설**: run 간 순차 의존성을 모델링하는 Run-level Sequential Approach(GRU/LSTM/TCN)가 Run-independent Approach(RF/XGBoost 등)보다 낮은 LOCV RMSE를 낸다.
- **현재 결론(2026-07-03 갱신)**: 통제변수(A1~A8)+MSE 손실 확정 + EXTRAPOLATED_RUNS 공식 Baseline Protocol 승격 → **B1_S7(16모델 통합비교)로 공식 best 확정**. B4_S2(shuffle ablation 확장)로 가설이 hand-crafted/학습 representation 축 양쪽에서 재확인됨.
- **목표 (LOCV RMSE)**: NASA ≤0.080 / PHM2010 ≤10 µm. sequence 우위는 **데이터셋 의존적**(NASA 약, PHM2010 delta에서 역전).

| 데이터셋 | 목표 LOCV RMSE | 공식 best | 참고(superseded) |
|---|---|---|---|
| NASA Ames (B1, 16모델 공식비교) | ≤ 0.080 mm | **FeatLSTM 0.094252**(B1_S7, 2026-07-03) | FeatLSTM 0.097576 (4센서, ε-RMSE·Notion폐기) / 0.092217 (3센서) |
| NASA Ames (전체 프로젝트, I-class 앙상블) | ≤ 0.080 mm | I16_S1+I20 PGA **0.080786** | — |
| PHM2010 (VB_max) | ≤ 10 µm | (후속연구) | FeatLSTM 20.23 µm (delta feature) |

> ✅ **B1 공식 best 확정(2026-07-03)**: B1_S7(16모델, EXTRAPOLATED_RUNS 반영)에서 FeatLSTM
> 0.094252 best, FeatGRU 0.100995 2위 — Run-level Sequential Approach가 1·2위 독점, 나머지
> run-independent 계열은 CarryForward(0.096361)보다도 대체로 열위. 상세: §2, `experiments/
> ledger.yaml` feat-model-comparison §S7.

> ⚠️ **LOCV-15 해석 caveat(2026-07-03)**: 15-case 중 14개는 같은 (DOC,feed,material) 형제
> case가 항상 train에 존재 — cross-condition이 아니라 **cross-specimen 일반화** 테스트임.
> 상세: memory `project_locv_sibling_condition_caveat`.

---

## 1. 연구 방향 전환

| 단계 | 접근 | 방법 | 결과 / 판정 |
|---|---|---|---|
| 초기 | **Segment-aware** (구 H1~H9) | 절삭 구간(entry/steady/exit) 식별 후 구간별 feature로 VB 예측 | 세그먼트 정의 난립·경계 오염으로 동등비교 미완 → ❌ 방향 전환 (Notion Archive) |
| 현재 | **Run-sequence modeling** | run을 시퀀스로 보고 GRU/LSTM으로 run-to-run 의존성 학습 | 🚧 진행 중 (아래 전부) |

> ⚠️ **공통 함정(Critical Mistake)**: H1 집계 시 **센서에 대해 평균**을 내어 smcAC/smcDC의 강점이 희석됨. 센서별 해석은 sensor-level 원본 산출물로만 가능.

---

## 2. Baseline & 모델 비교

| 실험 | 방법 | 핵심 결과 (LOCV RMSE, mm) | 판정 |
|---|---|---|---|
| **B1_S7** 16-모델 공식 baseline(2026-07-03) | Delta+Meta 13종 + raw-signal 학습 representation 3종, mask=45(4센서), EXTRAPOLATED_RUNS | **FeatLSTM 0.094252**(best), FeatGRU 0.100995(2위), WDCNN 0.108799, FeatTCN 0.112825, … CarryForward 0.096361(참고선) | ✅ **NASA 공식 best(현행 정책 준수)** — Run-level Sequential이 1·2위 독점 |
| **B1_S8** 물리기반 재귀 심볼릭회귀(2026-07-03) | Han/Awasthi/Bollas 2025(gplearn 이식), initA/B/C(W₀ 초기화 3-way) | 전부 0.23~0.24대, R² 음수 | ❌ **NEGATIVE** — CarryForward보다도 열위, 재귀 예측 plateau |
| **B3** Model x (Entry+Steady) | Entry+Steady 입력에 10개 모델 전부 신규 실행 | 🚧 시작 전 (10모델 재실행 필요) | — |
| **B4_S1** Shuffled-Sequence Ablation | FeatGRU 하나로 run 순서 셔플 검증 | ordered 0.103496 → shuffled 0.130415(+26.0%) | ✅ 순서 정보 유의 사용 |
| **B4_S2** Shuffle ablation 확장(2026-07-03) | Feat/Repr 6모델(FeatGRU/LSTM/TCN, ReprGRU/LSTM/TCN)로 확장, ReprTCN 신규 구현 | 6개 전부 shuffled>ordered(+13.1%~+42.6%) | ✅ 가설이 representation 축까지 일반화 |

- **스크립트**: `run_B1_S7_all16_official_baseline.py`, `run_B1_S8_physics_symbolic_regression.py`, `run_B2_S1_shuffled_ablation.py`(B4_S1), `run_B4_S2_shuffled_ablation_repr.py`.

---

## 3. 시퀀스 특성 분석 (Extension)

| 실험 | 방법 | 결과 | 판정 |
|---|---|---|---|
| **E1** Sequence Length Sensitivity | 이전 N run 이력 길이에 따른 성능 민감도 | 이력 의존성 정량화 — causal window는 비단조·평탄 | ✅ 완료 |
| **E2** Case 8 Underprediction RCA | 4가지 원인 가설 대조 실험 | cast_iron 편향이 지배 원인(Δ−4.82%) | ✅ 완료 |
| **E3_S1** Cumulative Descriptor 메커니즘(2026-07-03) | Mo et al. 2023 누적 서술자, Case1(hand-crafted 축)/Case2(raw 신호 축) × XGBoost/FeatGRU | 전부 baseline보다 악화(+5.6%~+40.1%) | ❌ **NEGATIVE** — 전체 S-DNN의 B1 편입 보류 |

---

## 4. Feature engineering / meta feature

| 시도 | 방법 | 결과 | 판정 |
|---|---|---|---|
| 선형 보간 VB | 결측 VB를 선형 보간해 학습 라벨 보강 | 모델 공통 성능 향상 | ✅ 채택 (단, RMSE 집계는 observed-VB-only) |
| run=1 제거 | run=1의 VB=0 무효 → 전처리 제거 | 학습 안정화 | ✅ |
| **time_norm** (H8_S1) | case-wise 정규화 시간 meta 추가 | GRU **−6.89%**(0.0908→0.0845), XGB **−11.43%** | ❌ leakage (마지막 런 시간 필요) |
| **raw_time** (H8_S2) | 절대 분 단위 시간 (leakage-free) | GRU **+54.8%** 악화, XGB +0.07% | ❌ |
| **elapsed_time** (H8_S3) | case 내 경과 시간 (leakage-free) | GRU **+60.0%** 악화, XGB +1.23% | ❌ |
| meta feature 결론 | — | `{DOC, feed, material}` 3개면 충분, 시간 계열 무효 | ✅ 확정 |

- **스크립트**: `run_H8_S1_time_norm_meta.py`, `run_H8_S2_raw_time_meta.py`, `run_H8_S3_elapsed_time_meta.py`.
- **I1** Feature Component Ablation(`run_I1_S1/S2_*`): feature 구성요소별 기여 분해 — 🚧.

---

## 5. 앙상블 (NASA)

| 실험 | 방법 | RMSE | 판정 |
|---|---|---|---|
| **B5_S2** | 4-ML 단순 평균 | 0.103189 | ⚠️ ML만, 단일 best 못 넘음 |
| **B5_S3** | FeatGRU 메타러너 스태킹 (nested-LOCV) | — | 🚧 |
| **B6** ID-SWE (E0) | GRU+LSTM+XGB+RF+SVR 5종 평균 | **0.096644** | ⚠️ 정책준수 best(0.0976)는 근소 앞섬, 비정책 3센서 0.0922엔 미달 (base 센서 구성 상이 — 직접비교 주의) |
| **B6** ID-SWE (E2/E3) | disagreement 적응 게이팅 | 0.096961 / 0.097612 | ❌ E0와 동률 — 게이팅 무이득 |

> **B6 결론(중립)**: disagreement 기반 게이팅이 단순 평균 대비 개선 없음. 원인 = 이 구성의 sequence base(GRU 0.116/LSTM 0.118)가 ML(0.109)보다 약한데 게이트가 sequence를 항상 우대(`w∈[0.40,0.75]`)해 약한 그룹 과신. E3(median-other)는 후반·Case 1/12/13에서 "과상승 억제" 방향성만 일부 확인.
> **스크립트**: `run_B5_S2_ml_ensemble_average.py`, `run_B5_S3_stacking_meta_gru.py`, `run_B6_S1_inverse_disagreement_sequence_weighted_ensemble.py`.

---

## 6. Segment 기반 (run-sequence 내)

| 실험 | 방법 | 결과 | 판정 |
|---|---|---|---|
| **B2** Ablation: Segment | 모델 고정, Segment(Full/Excl_Exit/Entry_Steady/Steady)별 비교 | 🚧 재실행 필요 | — |
| **I3/I4** Entry_Steady HPO | Entry_Steady 경계 입력으로 시퀀스 HPO | RMSE 0.083903/0.086679/0.118339 등 | 🔴 **폐기** — `idx_start` 경계 오염, 인용·재사용 금지 |

> Segment 정의는 `datasets/nasa/cutting_segment_index.csv` 단일 파일로 통일(Steady/Steady_v2 폐지). `idx_start` 오염으로 Entry_Steady 의존 결과 전부 재실행 필요.

---

## 7. 표현학습 (PoC)

| 실험 | 방법 | 결과 | 판정 |
|---|---|---|---|
| **I5** FiLM + Rank-N-Contrast | VB-feature locality 비대칭(corr 0.595) 보강. 메타 전용 FiLM conditioning + RNC loss | smoke/유닛테스트 통과, FiLM 정식 모델로 코드화(`feature_film_gru`) | 🚧 LOCV 실측 미수행 |

- **스크립트**: `run_H4_S5_feature_film_gru_segments.py`, `run_H4_S5_feature_gru_hpo.py --use_metadata_film`.

---

## 8. 난이도 Case 진단 (E3/E4)

| Case | 현상 | GRU / XGB RMSE | 비율 | 근본 원인 |
|---|---|---|---|---|
| **Case 1** | 유일한 non-monotone VB (Run15 peak→Run17 −0.06mm) | 0.2426 / 0.0784 | **3.10** | GRU가 단조증가만 학습 → 파국적 오차. 피처/OOD 문제 아님 |
| **Case 12** | Delta baseline 분포 편이 (`(12,1)` 제외로 기준 Run2 VB=0.05) | 0.1687 / 0.1580 | 1.07 | 두 모델 동등 실패 = 피처 파이프라인 결함 |
| Case 13/14 | 신호 패턴 상이 | — | — | 난이도↑ (관찰) |

- **스크립트**: `run_H7_S1_case1_case12_difficulty_analysis.py`.

---

## 9. PHM2010 (후속 연구, ledger-only E class)

| 실험 | 방법 | 결과 (LOCV RMSE, µm) | 판정 |
|---|---|---|---|
| **E5** Feature-GRU baseline | 9-model LOCV-3 + flute-label 증강(궤적 2→6) | FeatLSTM **22.04** (raw feature) | sequence가 RF에 뒤짐 |
| **E6** Delta-feature 비대칭 해소 | delta feature로 baseline 편이 보정 | FeatLSTM delta **20.23** / FeatGRU raw+delta 20.39 | ✅ **sequence가 RF 역전** (NASA와 반대 결과) |

- **시사점**: run-sequence 우위는 데이터셋·feature 표현에 의존. PHM2010은 delta feature에서만 sequence가 ML을 이김.
- **스크립트**: `run_B1_S1_phm2010_feature_baseline.py`, `run_B1_S2_phm2010_flute_augment.py`(E5), `run_E5_S1_phm2010_delta_feature.py`(E6).

---

## 10. 폐기/배제된 접근 (메인 비교 제외)

| 접근 | 수치 | 배제 사유 |
|---|---|---|
| 🔴 **Prefix 비율 고정값** (H12~H16) | GRU prefix=80% → 0.081977 | 인접 비율(70%→0.098, 90%→0.093)과 단절된 단일 지점. 고정 상수의 일반화 보장 없음 → 배포 부적합 |
| 🔴 **Cai2020 hybrid LSTM** | 0.0626 (1-seed) | test 시점에 이전 run의 **실측 VB**를 입력으로 사용 — 배포 시 알 수 없는 값 가정(비현실적 leakage) |
| 🔴 **Entry_Steady (I3/I4)** | 0.083903 등 | `idx_start` 경계 오염 |

> 이들을 제외하고 **고정 센서 정책(AC+vT+vS+aS)** 까지 적용한 NASA 공식 best = FeatLSTM **0.097576** (B7). 구 0.092217은 3센서라 정책 미준수.

---

## 11. 핵심 인사이트 (누적)

1. **목표 RMSE ≤ 0.1 mm**, 인접 run 구분 유효기준 NASA 0.082 / PHM2010 0.593 µm.
2. **선형 보간 VB**는 공통적으로 도움(라벨 보강), 단 RMSE 집계는 observed-VB-only.
3. **시간 meta feature는 무효** — leakage 없이는 신호 없음. `{DOC, feed, material}`로 충분.
4. **run-sequence 우위는 조건부** — NASA에선 LSTM이 ML보다 우위(정책 준수 4센서 0.0976 vs XGB 0.115)지만 목표 미달, PHM2010은 delta feature에서만 역전.
5. **앙상블/게이팅의 이득은 제한적** — 5종 평균(0.0966)은 정책준수 단일 best(0.0976)를 근소히 앞서지만, 비정책 3센서 튜닝 best(0.0922)에는 못 미침. base 센서가 달라 동일조건 비교는 미정.
6. **모델 실패는 데이터 특성에서 옴** — Case 1(non-monotone), Case 12(분포 편이)가 평균 RMSE를 끌어올림.

---

## 12. 미해결 / 다음 단계

- 🚧 **B3 Model×(Entry+Steady)**: 10개 모델 전부 신규 실행 (현재 시작 전).
- 🚧 **B2 / I3·I4 재실행**: `cutting_segment_index.csv` 정상 경계 기준으로 segment 결과 복구.
- 🚧 **I5 표현학습**: FiLM+RNC LOCV 실측으로 0.080 돌파 시도 (목표 기준 재확정 필요 — 구 0.0839 폐기됨).
- 🚧 **B4 Shuffled / E1 / E2**: sequence가 순서를 실제로 쓰는지 + 이력 길이 민감도 + hidden state 해석.
- ❓ **NASA 0.080 돌파 경로 부재**: 정책준수 best 0.0976(3센서 비정책도 0.0922) — 모든 정당한 접근이 0.092~0.098 부근에서 정체. Case 1/12 처리 또는 표현학습이 관건.

---

## 13. 비교 통제 변수 & 클래스별 준수 정책 (2026-06-23 확정)

### 13.1 통제 변수 (A) — 전 모델 동일해야 함
| # | 항목 | 기준값 |
|---|---|---|
| A1 | 평가 프로토콜 | LOCV-15, observed-VB-only, `NON_OBSERVED_RUNS` 제외, `EXCLUDED_RUNS={(2,1),(12,1)}` |
| A2 | 데이터/라벨 | case 15, VB, 선형보간 VB, run=1 제거 |
| A3 | 센서 세트 | AC+vT+vS+aS (4센서) |
| A4 | Segment | `datasets/nasa/cutting_segment_index.csv` 단일 출처 |
| A5 | Feature 차원 | Delta+Meta 19-dim |
| A6 | Meta feature | `{DOC, feed, material}` |
| A7 | 입력 길이 | Full |
| A8 | 지표·시드 | RMSE primary, 확률모델 5-seed / 결정론 1-seed, mean±std |

### 13.2 자유 변수 (B) — 모델별 허용
아키텍처·하이퍼파라미터, 학습 설정(epoch/lr/optimizer), 입력 형태(sequence vs per-run, 단 같은 feature set 파생), 시드 수(모델 특성상).

### 13.3 클래스별 준수 정책 ⭐
- **B class (Baseline)**: **A1~A8 전부 반드시 준수.** 입력측(센서/segment/차원) 고정 — 동일조건 공정 비교 라인.
- **I class (Investigation)**: HPO·탐색 목적 → **A3·A4·A5·A6·A7 변동 허용.** A1·A2·A8(평가·데이터·지표)은 고정.
- **E class (Extension)**: 별도 미규정(분석 목적상 해당 항목만 변동, 그 외 B 준함) — 추후 확정.

### 13.4 손실함수 — **MSE로 고정** ⭐
- 구 방침(ε-안정화 RMSE, 2026-06-22)을 **폐기**하고 **MSE로 고정**(2026-06-23). 이후 모든 신규 스크립트는 MSE loss 사용.
- ⚠️ 기존 ε-RMSE 사용 결과(**B7 공식 best 0.097576 포함**)는 엄밀 준수를 위해 **MSE로 재실행 필요**.

### 13.5 통제 변수 준수 현황 (C)
- **✅ 준수**: A1 평가, A2 데이터/라벨, A6 meta, A7 입력 길이(prefix 폐기), A8 지표·5-seed 집계, A4 segment 단일 출처 채택.
- **❌ 불일치 (정합 필요)**:
  - **A3 센서** — leaderboard 3/4/6센서 혼재. B7만 4센서 준수.
  - **A4 segment** — `idx_start` 오염, B2/I3/I4 재실행 전까지 불일치.
  - **A5 차원** — 15/19/24-dim 혼재.
  - **A8 시드** — 과거 1-seed(Cai2020)·3-seed(H8) 잔존.
  - **손실함수** — ε-RMSE 사용 결과(B7 포함) MSE 재실행 필요.
- **요지**: 현재 어떤 라인도 통제 변수를 **전부** 만족하지 않음(B7도 손실함수에서 위반). B class 재실행 시 A1~A8 + MSE를 모두 만족시켜야 진정한 공식 best가 확정됨.

### 13.6 하이퍼파라미터·통제변수 단일 출처 — `configs/` (2026-07-06)
위 A1~A8 표와 각 모델의 아키텍처/학습 하이퍼파라미터를 리터럴로 여러 스크립트에 복붙해온
관행을 정리하고, `configs/` 디렉터리를 단일 출처로 전환했다:
- `configs/common/nasa_control_variables.yaml` — 위 A1~A8 표 그대로(YAML).
- `configs/models/<name>.yaml` — Model DB(Notion Experiment > Model)에 등록된 16개 공식
  baseline 모델(Ridge~WDCNN) + ReprTCN + `han2025_symbolicregression`. 논문 인용 파일명 규칙은
  일반 모델은 평범한 이름, 특정 논문 재현은 `<lastname><year>_<approach>.yaml`.
- `configs/techniques/<name>.yaml` — Not-model 기법(`peng2026_immd`, `kim2026_plpr_monoreg`,
  `kim2026_pga`, `mo2023_cumulative_descriptor`)의 수식·하이퍼파라미터.
- 로더: `scripts/_configs.py`.

참조 구현으로 `scripts/run_B1_S7_all16_official_baseline.py`(공식 16-모델 baseline)만
이 방식으로 리팩터링했고, 기존 하드코딩 리터럴과 값이 정확히 일치함을 확인 + `--smoke` 전체
실행으로 동작 검증했다. **B1_S1~S6/I1~I23 등 이미 결과가 보고된 과거 스크립트는 재현성 보존을
위해 소급 리팩터링하지 않는다** — 그대로 자기완결적 스냅샷 유지. 논문 Methods/하이퍼파라미터
표 작성 시 이 디렉터리를 직접 인용할 것(상세: `experiments/ledger.yaml` meta.model_config_policy).
