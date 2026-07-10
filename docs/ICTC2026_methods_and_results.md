# ICTC 2026 — 시도한 방법 & 결과 정리

VB(공구 flank wear) 예측을 위해 지금까지 시도한 접근과 그 결과를 한 곳에 정리한다.
판정 범례: ✅ 채택 · ⚠️ 중립/무이득 · ❌ 기각 · 🟡 보류 · 🔴 폐기(인용금지) · 🚧 진행/미완.
(기준일 2026-06-23, 2026-07-03 부분 갱신[B1_S7/B1_S8/B4_S2/E3_S1], 2026-07-06 부분 갱신[§13.6 configs/ 단일출처, A5 3-stat 전환+B1_S12 확정, Li2026 LSTM 검토 보류/Sun2025 KA-TCN 계획], 2026-07-07 부분 갱신[I1_S7~S10 absmax-only+noise-aug 진단, I16_S3 정적 가중앙상블 진단(0.080mm 명목상 돌파, 미검증), ensemble-composition-ablation 신설 — 전부 selection bias 미검증 I-class]. 실험 ID/매핑 단일 출처는 `experiments/ledger.yaml`, 배경은 `ICTC2026_research_context.md`.)

> 🔤 표기(기호·모델명·용어) 통일은 `docs/notation.md` 참조 (원본은 Notion Knowledge Base → Notation). (2026-07-02)

---

## 0. 한 줄 요약

- **핵심 가설**: run 간 순차 의존성을 모델링하는 Run-level Sequential Approach(GRU/LSTM/TCN)가 Run-independent Approach(RF/XGBoost 등)보다 낮은 LOCV RMSE를 낸다.
- **현재 결론(2026-07-06 갱신)**: 통제변수(A1~A8)+MSE 손실 확정 + EXTRAPOLATED_RUNS 공식 Baseline Protocol 유지. A5는 mean을 제거한 **Delta+Meta 15-dim(3-stat: rms/std/absmax + meta)** 로 전환했고, 같은 날 B1_S12(16모델 통합 재실행)로 신규 A5 기준 공식 baseline이 확정됐다(FeatLSTM 0.093037, best-of-16). 기존 B1_S7/B1_S10 4-stat/19-dim 통합 결과는 pre-A5-change reference로 보존한다. B4_S2(shuffle ablation 확장)로 가설이 hand-crafted/학습 representation 축 양쪽에서 재확인됨.
- **목표 (LOCV RMSE)**: NASA ≤0.080 / PHM2010 ≤10 µm. sequence 우위는 **데이터셋 의존적**(NASA 약, PHM2010 delta에서 역전).

| 데이터셋 | 목표 LOCV RMSE | 공식 best | 참고(superseded) |
|---|---|---|---|
| NASA Ames (B1, 16모델 공식비교, 3-stat) | ≤ 0.080 mm | **FeatLSTM 0.093037**(B1_S12, 2026-07-06) | pre-A5-change: FeatLSTM 0.094252(B1_S7, 4-stat/19-dim) |
| NASA Ames (전체 프로젝트, I-class 앙상블) | ≤ 0.080 mm | I16_S1+I20 PGA **0.080786** | — |
| NASA Ames (비공식 진단, 2026-07-07, 트랙 종결) | ≤ 0.080 mm | 🟡 I16_S3 정적 가중앙상블 **0.079096**(τ=0.01) — 명목상 돌파 | **추가 검증 없이 종결, 공식 아님**(아래 캐비엇 박스) |
| PHM2010 (VB_max) | ≤ 10 µm | (후속연구) | FeatLSTM 20.23 µm (delta feature) |

> ✅ **A5 갱신 및 B1 공식 best 확정(2026-07-06)**: B-class 공식 A5를 Delta+Meta
> 15-dim(3stat_nomean: rms/std/absmax)으로 전환한 뒤, B1_S12(16모델 통합, EXTRAPOLATED_RUNS
> 반영)에서 **FeatLSTM 0.093037**(best-of-16) / FeatGRU 0.096631(2위)로 신규 공식
> baseline이 확정됐다. B1_S7(4-stat/19-dim)의 FeatLSTM 0.094252는 pre-A5-change
> reference로 보존한다. 단, 24-모델 최종 통합표(B1_S10/B1_F, SymRegRecursive·ReprTCN·
> SignalCNN 등 포함)는 아직 3-stat으로 재실행되지 않았다 — B1_S12는 I16 pool과 동일한
> 16개 모델까지만 포함한다.

> ⚠️ **LOCV-15 해석 caveat(2026-07-03)**: 15-case 중 14개는 같은 (DOC,feed,material) 형제
> case가 항상 train에 존재 — cross-condition이 아니라 **cross-specimen 일반화** 테스트임.
> 상세: memory `project_locv_sibling_condition_caveat`.

> 🟡 **Absmax-only 발견 + 0.080mm 명목상 돌파(2026-07-07) — 트랙 종결, 추가 검증 없음**:
> mean/rms/std/absmax 중 **absmax 하나만** 남긴 Delta+Meta(7-dim, 4센서)가 FeatLSTM/
> FeatGRU/FeatTCN 전부에서 공식 3-stat baseline을 앞섰다(I1_S7/S8: 0.086069/0.087448/
> 0.101161, XGBoost만 악화 — sequence 아키텍처 특이적 이득으로 추정). 여기에 I4식 noise
> augmentation(α=0.10)을 더하면(I1_S10) **FeatLSTM 0.081749 / FeatGRU 0.082079**로
> NASA 목표까지 gap 0.002mm 미만 — 단일 모델로는 프로젝트 전체 최저치. 이 개선된
> FeatLSTM/FeatGRU를 I16의 16-모델 pool에 넣고 **GatingNet 재학습·KL 없이 정적 prior
> 가중치**(softmax(-RMSE/τ), τ=0.01)만 적용하면(I16_S3) **RMSE=0.079096**로 이 프로젝트에서
> 처음 0.080mm 문턱을 명목상 넘는다.
>
> **그러나 이 라인 전체(absmax 선택·센서 개수 선택·α 선택·τ 선택)는 같은 LOCV-15
> 15-case 세트로 "탐색"과 "보고"를 동시에 수행한 것** — I17(198회 SFS 자동탐색)이
> selection leakage로 전면 폐기된 것과 동일한 구조의 위험이다(`feedback_locv_selection_
> bias_search_vs_manual`). 후보 수가 적어(축마다 3~5개) I17만큼 심각하진 않지만 0은
> 아니다. **2026-07-07 사용자 결정: nested-CV 재검증은 비용(outer 15-fold × inner 14-fold
> 재탐색) 대비 얻을 개선분이 작아 진행하지 않는다** — 이 라인은 B-class 공식 baseline이나
> 프로젝트 공식 best로 승격되지 않은 채 **여기서 종결**한다. 공식 A5는 그대로
> 3-stat_nomean(rms/std/absmax, 15-dim)이며, 대신 이 선택 자체의 신호처리적 타당성을
> §13.1a에서 설명한다. absmax-only 관찰은 본문 결과가 아니라 Future Work 각주로만 남긴다.
> AC 센서 단독으로 줄이면(I1_S9) 대부분의 모델이 오히려 악화(FeatTCN만 예외) — "AC가
> 지배적"이라는 EDA 관찰만으로 센서를 줄이면 안 된다는 반증도 같이 나왔다. 상세:
> `experiments/ledger.yaml` id=feature-component-ablation §S7~S10, id=full-pool-gating §S3.

## 0a. 연구 기여 (Contributions, 3방향) — 2026-07-08 확정

논문 기여를 아래 세 방향으로 구조화한다(CE=Core Experiment, `docs/notation.md` §F). 각 CE가
정확히 어느 방향에 속하는지는 `experiments/ledger.yaml`(core: true 11항목)이 단일 출처.

1. **데이터 전처리 및 증강**
   a) 선형 내삽/외삽 보간 기반 라벨 증강 — `non_observed_runs` 보간(A2 기본 정책) +
      Case7 Run8 외삽(C7R8, A2 영구 확정) 도입 자체가 시퀀스 모델에서만 뚜렷한 개선을
      낳음(B1_S6/S7, [[project_dataset_gap_audit]]). **B1_S14(2026-07-08)**가 내삽/외삽을
      독립 토글해 4-arm ablation으로 정식 분해: 내삽만으로 RS(FeatLSTM/FeatGRU/FeatTCN)
      평균 −9.5%, RI(10종) 평균 ±0.7%p(노이즈 수준) — I4/I5(noise-aug)와 동일한 RS>RI
      패턴이 독립된 증강 메커니즘에서 재현됨. 별도 CE 스레드가 아니라 **B1 내부
      sub-experiment**로 존재.
   b) Feature vector sequence 가우시안 노이즈 증강 — **I4+I5**(병합 서술).
2. **Run-level Sequential Approach** — run 개별 신호→회귀가 아니라 과거 run feature
   vector까지 활용하는 관점 전환(개별 모델 제안이 아님). 핵심 비교/근거: **B1**(Sequential
   vs Independent), **B4**(순서 활용 ablation), **I1**(Delta 효과), **E4**(pretext
   pretraining, feature selection 완화). **I15**(IMMD+MonoReg)는 이 방향의 성능 개선
   기법(정규화)으로 위치 — 단독 기여가 아니라 (2)의 보조.
3. **Run-level Sequential and Independent Ensemble Approach** — Sequential approach의
   누적오차 문제 완화를 위한 앙상블. **I16**(full-pool gating), **I19+I20**(PGA 후처리,
   I16 확장으로만 언급), **I23**(run-position weight flattening).

> I16이 이 방향의 헤드라인 실험이므로, 아직 미확정인 "공식 best" 정책(역사적 0.080965 vs
> 현재-protocol 0.083029) 은 (3)절 집필 전 확정 필요 — `project_core_experiments` 메모리 참조.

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
| **B1_S7** 16-모델 baseline(2026-07-03, pre-A5-change) | Delta+Meta 13종(4-stat/19-dim) + raw-signal 학습 representation 3종, mask=45(4센서), EXTRAPOLATED_RUNS | **FeatLSTM 0.094252**(best), FeatGRU 0.100995(2위), WDCNN 0.108799, FeatTCN 0.112825, … CarryForward 0.096361(참고선) | ⚠️ pre-A5-change 참고값 — S12로 대체됨 |
| **B1_S12** 16-모델 baseline, 신규 A5(2026-07-06) | S7과 동일 16모델·통제변수, feature만 Delta+Meta 3stat_nomean/15-dim(mean 제거)으로 교체 | **FeatLSTM 0.093037**(best), FeatGRU 0.096631(2위), WDCNN 0.108604, FeatTCN 0.108679, … CarryForward 0.096361(참고선) | ✅ **NASA 공식 best(현행 A5 기준)** — S7 대비 FeatLSTM/FeatGRU 개선폭 최대, 1·2위 독점 구도 유지 |
| **B1_S8** 물리기반 재귀 심볼릭회귀(2026-07-03) | Han/Awasthi/Bollas 2025(gplearn 이식), initA/B/C(W₀ 초기화 3-way) | 전부 0.23~0.24대, R² 음수 | ❌ **NEGATIVE** — CarryForward보다도 열위, 재귀 예측 plateau |
| **B3** Model x (Entry+Steady) | Entry+Steady 입력에 10개 모델 전부 신규 실행 | 🚧 시작 전 (10모델 재실행 필요) | — |
| **B4_S1** Shuffled-Sequence Ablation | FeatGRU 하나로 run 순서 셔플 검증 | ordered 0.103496 → shuffled 0.130415(+26.0%) | ✅ 순서 정보 유의 사용 |
| **B4_S2** Shuffle ablation 확장(2026-07-03) | Feat/Repr 6모델(FeatGRU/LSTM/TCN, ReprGRU/LSTM/TCN)로 확장, ReprTCN 신규 구현 | 6개 전부 shuffled>ordered(+13.1%~+42.6%) | ✅ 가설이 representation 축까지 일반화 |

- **스크립트**: `run_B1_S7_all16_official_baseline.py`, `run_B1_S12_all16_3stat_official_baseline.py`, `run_B1_S8_physics_symbolic_regression.py`, `run_B2_S1_shuffled_ablation.py`(B4_S1), `run_B4_S2_shuffled_ablation_repr.py`.

> ⚠️ **B1 모델 Pool 재정의(2026-07-08, 사용자 확정)**: Repr* 계열(`ReprGRU`/`ReprLSTM`/
> `ReprTCN`/`WDCNN` — raw-signal 학습 representation, A5 미준수 예외군, §13.1 참조)을
> **E4를 제외한 모든 CE**의 공식 비교/앙상블 pool에서 앞으로 제외한다 — Feat* 계열의
> 성능을 독립적으로 평가하기 위함. 위 S7/S12 표와 B4_S2(Repr축 포함 6모델)는 **역사적
> 결과로 보존**하며 소급 변경하지 않는다. 영향 범위: B1(신규 pool로 재실행 시부터 적용),
> B4(Repr축 추가 확장 중단, 기존 S2는 유효), I16(pool 16→13, 재실행 대기), I19/I20/I23
> (I16 pool 변경에 연쇄). E4는 Repr* 자체가 연구 주제이므로 예외. 상세: `experiments/
> ledger.yaml` 헤더 정책 주석, memory `project_core_experiments`.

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

## 9b. 하드웨어 성능 분석 (E7, NASA)

S1은 clean official 3-stat Delta+Meta 15-dim feature 입력을 쓰는 16개 feature-based 모델을 대상으로, LOCV-15 held-out case의 순수 predict 구간만 100회 반복 측정해 case run 수로 나눈 `ms/run`을 기록했다. 모델 크기는 sklearn pickle(+scaler) 또는 torch checkpoint(+normalizer) 직렬화 크기다.

| 모델 | 계열 | 추론 시간 (ms/run) | 모델 크기 |
|---|---:|---:|---:|
| Ridge | RI-Linear | **0.00137** | **1.17 KB** |
| GradientBoosting | RI-Tree | 0.00902 | 372 KB |
| FeatTCN | RS-DLSeq | 0.0687 | 267 KB |
| FeatLSTM | RS-DLSeq | 0.1078 | 5.24 MB |
| FeatGRU | RS-DLSeq | 0.1083 | 3.94 MB |
| RandomForest | RI-Tree | 2.10 | 2.36 MB |
| ExtraTrees | RI-Tree | 3.59 | 9.67 MB |

- **시사점**: feature 기반 모델끼리는 선형 모델이 압도적으로 가볍고 빠르다. sequence DL 중에는 FeatTCN이 FeatGRU/FeatLSTM보다 훨씬 작고 빠르며, tree ensemble은 정확도 baseline으로는 유용해도 하드웨어 비용이 크다.
- **입력 메모리**: 15-dim feature vector는 60B/run이고, nominal raw signal(9000 timestep × 4 sensor × float32)은 144KB/run으로 feature 입력보다 2400배 크다.
- **범위 제한**: S1은 raw-signal/Repr*/Signal*/I16 full ensemble의 실제 forward timing은 포함하지 않은 1차 feature-model 분석이다.
- **스크립트/산출물**: `scripts/run_E7_S1_hardware_performance_analysis.py`, `experiments/executions/class_E/E7/S1/2026-07-09_171121_hardware_performance_feature_models/metrics/hardware_summary.csv`.

---

## 10. 폐기/배제된 접근 (메인 비교 제외)

| 접근 | 수치 | 배제 사유 |
|---|---|---|
| 🔴 **Prefix 비율 고정값** (H12~H16) | GRU prefix=80% → 0.081977 | 인접 비율(70%→0.098, 90%→0.093)과 단절된 단일 지점. 고정 상수의 일반화 보장 없음 → 배포 부적합 |
| 🔴 **Cai2020 hybrid LSTM** | 0.0626 (1-seed) | test 시점에 이전 run의 **실측 VB**를 입력으로 사용 — 배포 시 알 수 없는 값 가정(비현실적 leakage) |
| 🔴 **Entry_Steady (I3/I4)** | 0.083903 등 | `idx_start` 경계 오염 |
| 🟡 **Li2026 LSTM notebook** | 미실행 | 저자의 구현 의도 자체가 논문과 불일치한다고 판단. notebook은 MI/ExtraTrees feature pipeline + `timesteps=1` tabular LSTM + 고정 holdout split 구조라 B1 실험 편입 보류. 상세: `docs/li2026_lstm_transfer_note.md` |

> 이들을 제외하고 **고정 센서 정책(AC+vT+vS+aS)** 까지 적용했던 당시 참고 best = FeatLSTM **0.097576** (B7). 구 0.092217은 3센서라 정책 미준수였고, B7도 ε-RMSE라 현재 정책 기준 공식 수치가 아니다.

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
- 🟡 **Sun2025 knowledge-embedded KA-TCN**: Run-level Sequential 후보이나, 원 논문은 NASA에서
  최종 wear prediction을 수행하지 않았으므로 NASA 적용은 적응 구현으로만 취급. 현재 구현 없음.
  계획 문서: `docs/sun2025_knowledge_katcn_plan.md`.
- 🚧 **B4 Shuffled / E1 / E2**: sequence가 순서를 실제로 쓰는지 + 이력 길이 민감도 + hidden state 해석.
- 🟡 **Ensemble Composition Ablation** (Notion 미등록, `experiments/ledger.yaml`
  id=ensemble-composition-ablation): B5/I16은 "가중치를 어떻게 줄까"만 다뤘지 "sequence
  모델이 pool에 있어야 하는가" 자체는 격리한 적이 없었음. S1(quick-check, 2026-07-07,
  재학습 없이 B1_S12 post-hoc 재조합): 단순평균 기준 sequence-only(6모델) RMSE 0.091789
  vs run-independent-only(10모델) RMSE 0.112035(+22.1%, 단일 FeatLSTM보다도 열위) —
  단순 결합에서도 sequence 정보 기여 재확인. S2(leave-one-model-out)·S3(run-independent
  pool에도 GatingNet 적용해 weighted가 격차를 줄이는지)·S4(case별 분해) 계획, 미착수.
- ❓ **NASA 0.080 돌파 경로 부재**: 정책준수 best 0.0976(3센서 비정책도 0.0922) — 모든 정당한 접근이 0.092~0.098 부근에서 정체. Case 1/12 처리 또는 표현학습이 관건.

---

## 13. 비교 통제 변수 & 클래스별 준수 정책 (2026-06-23 확정)

### 13.1 통제 변수 (A) — 전 모델 동일해야 함
| # | 항목 | 기준값 |
|---|---|---|
| A1 | 평가 프로토콜 | LOCV-15, observed-VB-only, `NON_OBSERVED_RUNS` 제외, `EXCLUDED_RUNS={(2,1),(12,1)}` |
| A2 | 데이터/라벨 | case 15, VB, 선형보간 VB, run=1 제거, **EXTRAPOLATED_RUNS(Case7 Run8=0.477404, C7R8) 포함 — 2026-07-07 영구 확정** |
| A3 | 센서 세트 | AC+vT+vS+aS (4센서) |
| A4 | Segment | `datasets/nasa/cutting_segment_index.csv` 단일 출처 |
| A5 | Feature 차원 | Delta+Meta 15-dim = 4센서 x 3-stat(rms,std,absmax) + meta 3; mean 제거 |
| A6 | Meta feature | `{DOC, feed, material}` |
| A7 | 입력 길이 | Full |
| A8 | 지표·시드 | RMSE primary, 확률모델 5-seed / 결정론 1-seed, mean±std |
| A9 | 인과·leakage-free 제약 | (a) Test 시 시점 t의 VB 예측에 t+1 이상(미래) 데이터 사용 금지, (b) 학습 시 held-out case의 데이터·라벨 전면 사용 금지 — 전 클래스 고정, 탐색 대상 아님 (2026-07-09 신설) |

### 13.1a A5(feature 통계량) 선택 근거 — 물리적/통계적 해석 (2026-07-07 확정)

3-stat(rms/std/absmax)을 최종 채택하고, I1_S7~S10의 absmax-only/noise-aug 라인은
**추가 검증 없이 여기서 종결**한다 — nested LOCV(outer 15-fold × inner 14-fold) 재검증은
얻을 수 있는 개선분(단일모델 기준 0.086→0.082 수준)에 비해 계산·시간 비용이 과대하다고
판단(사용자 결정, 2026-07-07). 대신 논문에는 **3-stat 선택 자체가 왜 타당한지 신호처리적
의미로 설명**해 임의적 선택이 아님을 보인다.

각 통계량이 담는 정보:
- **mean(평균)** — 신호의 DC 성분/중심 경향. RMS와 거의 완전한 선형관계(r=0.996~0.998,
  I17_S1 실증)를 가져 사실상 중복 정보 — `rms = sqrt(mean(x²))`이고 신호의 변동폭이 평균
  대비 작을수록 rms≈|mean|에 근접하기 때문. **제거해도 정보 손실이 거의 없다**(I1_S3/S4:
  ΔRMSE 대부분 모델에서 무손실 또는 개선).
- **rms(제곱평균제곱근)** — 신호 전체의 에너지/파워를 요약하는 표준 지표. 평균과 분산을
  모두 포함하는 2차 모멘트라 mean보다 완전한 "신호 크기" 척도.
- **std(표준편차)** — 신호가 평균 주변에서 얼마나 변동하는지, 즉 진폭의 변동성/모듈레이션
  강도만을 분리해 담는다(mean-independent).
- **absmax(최대 절댓값)** — 그 run의 9000-timestep 신호 전체에서 **단 한 번 발생한 가장
  큰 순간 진폭** 하나. 분포 전체가 아니라 극값(peak)만 포착 — chatter, 치입 순간의 충격,
  chip 파단 등 순간적 이벤트에 민감하다는 점에서 rms/std와 성격이 근본적으로 다르다.

**결론**: rms(에너지)·std(변동성)·absmax(순간 피크)는 서로 다른 확률분포적 성질을 잡아내는
비-중복 성분이므로 셋 다 유지하는 것이 타당하고, mean은 rms와 중복이라 제거하는 것이
정보 손실이 아니라 잉여 제거다 — 이것이 3-stat_nomean(15-dim) 채택의 원칙적 근거다.

I1_S7/S8에서 absmax **하나만** 남겨도 sequence 모델(FeatLSTM/FeatGRU/FeatTCN) 성능이
오히려 개선된 관찰은 흥미롭지만, "왜 peak 하나가 rms+std+absmax 조합보다 나은가"에 대한
신호처리적 설명은 아직 없다(가설: 순간 피크가 공구-공작물 접촉의 순간적 손상/치입 이벤트를
가장 직접적으로 반영하고, rms/std가 오히려 노이즈를 더해 sequence 모델의 학습을 방해할
가능성 — 미검증). 이 관찰은 **논문 본문 결과가 아니라 Future Work/Limitations 각주**로만
남기고, 공식 A5는 3-stat(rms/std/absmax)으로 확정한다.

### 13.1b A9 — 인과·leakage-free 제약 (2026-07-09 신설)

두 가지 규칙으로 구성된다.

**(a) Test-time causality**: 시점 t의 VB를 예측할 때, 그 case의 t+1 이상(미래) 시점
데이터는 직접적으로도 간접적으로도 사용할 수 없다. 예를 들어 해당 test case의 **총 run
개수**로부터 역산한 run-position 정규화(`runpos = i/(T_c-1)`, i=현재 run 순번, T_c=그
case의 전체 run 수)는 "이 공구가 앞으로 몇 run 더 버틸지"를 미리 알아야만 계산 가능한
값이므로 위반이다 — 실제 배포 환경에서는 공구가 언제 교체될지(=VB가 임계값에 도달할지)가
바로 예측 대상이지 사전에 알 수 있는 정보가 아니다.

**(b) Train-time leakage-free**: 학습(fold의 train 단계)에서 held-out(test) case의
데이터(입력 신호/feature)와 라벨(VB)을 어떤 형태로도 사용할 수 없다 — 라벨뿐 아니라
**입력 데이터도 전면 금지**. IMMD의 test-case(transductive) 버전처럼 라벨 없이 test
case의 입력 feature 분포에만 forward-pass로 접근해 domain alignment를 하는 것도
"test 데이터 사용"에 해당해 위반이다.

**감사 필요 대상(2026-07-09 확인, 착수 전)**:
- **(a) 위반 후보**: `runpos`가 게이팅 네트워크 입력 feature로 쓰인 스크립트 전체 —
  B5_S2/S5/S6/S7/S8, I6_S1/S2/S4, I11_S1, I12_S2/S3, **I16(전 sub, S1~S7, Core
  Experiment)**, I22_S1, **I23(전 sub, S1~S2, Core Experiment)**.
- **(b) 위반 후보**: **I15_S5(IMMD+MonoReg, test-case, 현재 leaderboard·Core 포인터)**와
  I13(IMMD 단독, 전 sub) — held-out case의 입력을 학습 중 forward-pass로 사용. leakage-free
  대체(I14_S5 MonoReg-only train-only, I16_S7이 이미 채택 / I15_S6 Both train-only)는
  규칙 준수하나, I15_S6은 ledger 기록상 test-case 버전보다 성능이 열위 — "IMMD+MonoReg
  결합이 단독보다 우세"라는 I15의 핵심 주장이 leakage-free 버전에서도 유지되는지 재검토가
  필요하다.

참고로 I19/I20(PGA)은 물리 시간(`process_info.time`)과 train-only로 산출한 t*만 사용해
(a)·(b) 모두 위반하지 않는다. 위반 여부 확정·재실행은 아직 미착수 — 별도 지시 대기.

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
  - **A5 차원** — 과거 15/19/24-dim 혼재. 현재 공식 A5는 3stat_nomean 기반 15-dim으로 재정의.
  - **A8 시드** — 과거 1-seed(Cai2020)·3-seed(H8) 잔존.
  - **손실함수** — ε-RMSE 사용 결과(B7 포함) MSE 재실행 필요.
- **요지(2026-07-06 갱신)**: EXTRAPOLATED_RUNS와 A5=3stat_nomean/15-dim을 반영한 B-class
  16-모델 재실행은 **B1_S12로 완료·확정**됐다(FeatLSTM 0.093037 best-of-16). 24-모델
  최종 통합표(B1_S10/B1_F 방식)는 아직 3-stat으로 재실행되지 않았다. 기존 4-stat/19-dim
  B1_S7/B1_S10은 재현성 보존용 참고값이다.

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

참조 구현으로 `scripts/run_B1_S7_all16_official_baseline.py`를 이 방식으로 리팩터링했고,
기존 하드코딩 리터럴과 값이 정확히 일치함을 확인 + `--smoke` 전체 실행으로 동작 검증했다.
같은 날 A5가 3stat_nomean/15-dim으로 바뀌면서 B1_S7 자체는 4-stat/19-dim 기준 참고
실행으로 남고, 신규 A5를 반영한 `scripts/run_B1_S12_all16_3stat_official_baseline.py`가
동일한 configs/ 로드 방식으로 작성되어 **B1의 현행 공식 baseline이자 참조 구현**이 됐다
(FeatLSTM 0.093037 best-of-16). **B1_S1~S6/I1~I23 등 이미 결과가 보고된 과거 스크립트는
재현성 보존을 위해 소급 리팩터링하지 않는다** — 그대로 자기완결적 스냅샷 유지. 논문
Methods/하이퍼파라미터 표 작성 시 이 디렉터리를 직접 인용할 것(상세: `experiments/ledger.yaml`
meta.model_config_policy).
