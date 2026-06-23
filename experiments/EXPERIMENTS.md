<!-- 자동 생성 파일 — 직접 편집 금지. experiments/ledger.yaml 을 고친 뒤
     `python scripts/gen_experiment_report.py` 로 재생성하세요. -->

# Experiment Report

- 원장: `experiments/ledger.yaml` (schema v1)
- 갱신: 2026-06-23  ·  출처: 라이브 Notion Experiment DB (collection://3803fe1c-1eaf-8015-8a80-000b1bace805)
- **NASA** 지표: LOCV-15 observed-VB-only RMSE [mm], 목표 ≤ 0.080
- **PHM2010** 지표: LOCV-3 VB_max RMSE [µm], 목표 ≤ 10

## 연구 갈래 (thread)

| thread | status | 요약 |
|---|---|---|
| `segment-aware` | ⚫ abandoned | 절삭 구간(entry/steady/exit) 식별 기반 접근. 구 H1~H9 가설/M1·M2 방법론. run-sequence로 방향 전환됨. Notion Archive(Scenario/Task DB)에 대응. |
| `run-sequence` | 🟢 active | run 간 순차 의존성을 GRU/LSTM으로 명시 모델링 (핵심 가설, NASA 중심). run-independent(RF/XGBoost) 대비 낮은 LOCV RMSE를 주장. 현재 연구 초점. |
| `phm2010-followup` | ⚪ planned | PHM2010 데이터셋 일반화 검증. NASA 알고리즘 확정 후의 후속 연구 대상. 현재 Notion Experiment DB에 페이지 없음 — repo 스크립트 + ledger에만 존재. |

## 제목 정책

```
실험 제목은 반드시 다음 형식을 취한다 (2026-06-23 확정):
  "<Class[B|I|E]><#>: <Subject>"   예) "B1: Comparison: Feature-based Model"
- 최상위 실험 = Class+번호 1개 (예: B1, I3, E5). 제목에 'S#'를 넣지 않는다.
- 같은 Subject 안에서 갈래가 갈라지면 'S<#>'(예: S1, S2)를 쓰되,
  반드시 *해당 Subject 페이지 내부*에서만 사용한다(별도 최상위 항목 금지).
- 이 ledger에서 `id`=Class+번호, `title`=Subject(앞 prefix·브래킷 없이 순수 주제).
  표시용 정식 제목은 생성기가 `id: title`로 합성한다. S 갈래는 `scripts`의
  run_..._S<#>_... 로 표현되며 별도 entry를 만들지 않는다.
```

정식 제목 = `id: title`. Notion 동기화 시 아래 형식으로 맞춘다:

| 정식 제목(canonical) | 현재 notion |
|---|---|
| `B1: Comparison: Feature-based Model` | [B1](https://app.notion.com/p/3873fe1c1eaf806f812bc129ef2f83d4) |
| `B2: Ablation: Segment` | [B2](https://app.notion.com/p/3873fe1c1eaf8093b276eff86cc2a5a7) |
| `B3: Model x (Entry+Steady)` | [B3](https://app.notion.com/p/3873fe1c1eaf80ef88ffcbea37ae130c) |
| `B4: Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가` | [B4](https://app.notion.com/p/3803fe1c1eaf81ed993dc1f3d7b36926) |
| `B5: Sensor Subset Search per Model` | [B5](https://app.notion.com/p/3873fe1c1eaf81e795bae0ea1d32491e) |
| `B6: ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble` | [B6](https://app.notion.com/p/3873fe1c1eaf81d9a8c1fb39916f6acc) |
| `E1: Sequence Length Sensitivity — 이전 N run 이력 의존성` | [E1](https://app.notion.com/p/3803fe1c1eaf8143b732e9dba4a55a2a) |
| `E2: Hidden State 분석 — GRU 내부 표현 vs VB trajectory` | [E2](https://app.notion.com/p/3803fe1c1eaf8143964dfcd81409cb55) |
| `E3: Case 1 Non-Monotone VB — limitation 처리 방안` | [E3](https://app.notion.com/p/3803fe1c1eaf8194b5bfd222697ea776) |
| `E4: Case 12 Delta Baseline 편이 — 보정 방안 결정` | [E4](https://app.notion.com/p/3803fe1c1eaf81628a8ee2a23e62106e) |
| `I1: Ablation: Feature component` | [I1](https://app.notion.com/p/3803fe1c1eaf81f2b8cbdcda651b4a59) |

> ✅ 라이브 Notion 11개 항목 제목을 2026-06-23 정책 형식(`X: Subject`)으로 리네임 완료(브래킷 `[X]` 제거, `B6_S1`→`B6`). 이후 신규/변경 항목도 이 형식 유지.

## 🟢 Active

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `B1` | Comparison: Feature-based Model | NASA | 🟢 active | [B1](https://app.notion.com/p/3873fe1c1eaf806f812bc129ef2f83d4) | — | FeatLSTM 0.092217 — 단 AC+vT+vS 3센서(15-dim)라 고정 센서 정책 미준수 → 공식 best 아님([[B7]] 참조) | `run_B1_S1_comparison_feature_based.py`<br>`run_B1_S2_comparison_excl_case1.py` |
| `B2` | Ablation: Segment | NASA | 🟢 active | [B2](https://app.notion.com/p/3873fe1c1eaf8093b276eff86cc2a5a7) | — | — | `run_B2_S1_segment_ablation.py`<br>`run_B2_S2_segment_ablation_remaining.py` |
| `B4` | Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가 | NASA | 🟢 active | [B4](https://app.notion.com/p/3803fe1c1eaf81ed993dc1f3d7b36926) | H19 | — | `run_B2_S1_shuffled_ablation.py` |
| `B5` | Sensor Subset Search per Model | NASA | 🟢 active | [B5](https://app.notion.com/p/3873fe1c1eaf81e795bae0ea1d32491e) | — | B5_S2 4-ML 단순평균 0.103189 | `run_B5_S1_sensor_subset_search_ml.py`<br>`run_B5_S2_ml_ensemble_average.py`<br>`run_B5_S3_stacking_meta_gru.py` |
| `B6` | ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble | NASA | 🟢 active | [B6](https://app.notion.com/p/3873fe1c1eaf81d9a8c1fb39916f6acc) | — | B6_S1 E0 평균 0.096644 (게이팅 E2/E3은 무이득 — 중립 결과) | `run_B6_S1_inverse_disagreement_sequence_weighted_ensemble.py` |
| `B7` | 고정 센서(AC+vT+vS+aS) 개별 모델 평가 | NASA | 🟢 active | — | — | FeatLSTM 0.097576 ±0.0021 (5-seed) — NASA 공식 best(정책준수 4센서 AC+vT+vS+aS, 19-dim). 6모델: FeatGRU 0.1052 / XGB 0.1145 / SVR 0.1179 / RF 0.1234 / Ridge 0.1385 | `run_B7_S1_fixed_sensor_individual.py` |
| `E1` | Sequence Length Sensitivity — 이전 N run 이력 의존성 | NASA | 🟢 active | [E1](https://app.notion.com/p/3803fe1c1eaf8143b732e9dba4a55a2a) | H21 | — | `run_E1_S1_sequence_length_sensitivity.py` |
| `E3` | Case 1 Non-Monotone VB — limitation 처리 방안 | NASA | 🟢 active | [E3](https://app.notion.com/p/3803fe1c1eaf8194b5bfd222697ea776) | H7 | — | `run_H7_S1_case1_case12_difficulty_analysis.py` |
| `E4` | Case 12 Delta Baseline 편이 — 보정 방안 결정 | NASA | 🟢 active | [E4](https://app.notion.com/p/3803fe1c1eaf81628a8ee2a23e62106e) | H7 | — | `run_H7_S1_case1_case12_difficulty_analysis.py` |
| `E5` | PHM2010 Feature-GRU LOCV baseline | PHM2010 | 🟢 active | — | B1-file | FeatLSTM 22.04 µm (raw feature) | `run_B1_S1_phm2010_feature_baseline.py`<br>`run_B1_S2_phm2010_flute_augment.py` |
| `E6` | PHM2010 Delta-feature 비대칭 해소 | PHM2010 | 🟢 active | — | — | FeatLSTM delta 20.23 µm / FeatGRU raw+delta 20.39 µm (sequence가 RF 역전) | `run_E5_S1_phm2010_delta_feature.py` |
| `I1` | Ablation: Feature component | NASA | 🟢 active | [I1](https://app.notion.com/p/3803fe1c1eaf81f2b8cbdcda651b4a59) | H20 | — | `run_I1_S1_feature_component_ablation.py`<br>`run_I1_S2_feature_component_all_sensors_lstm.py` |
| `I5` | 표현학습 PoC (FiLM + Rank-N-Contrast) | NASA | 🟢 active | — | — | — | `run_H4_S5_feature_film_gru_segments.py`<br>`run_H4_S5_feature_gru_hpo.py` |

  - **B1**: confound-free 모델 비교(Feature-based GRU/LSTM/MLP/Ridge/RF/XGBoost/SVR). 라이브 Notion에서 B1 = Comparison. (research_context §3 단계 표기와 B3과 순서 반대지만 라이브 기준 유지 — 2026-06-23 사용자 확정)
  - **B2**: 모델 고정(FeatGRU/LSTM·XGB·RF), Segment(Full/Excl_Exit/Entry_Steady/Steady)별 성능 비교. cutting_segment_index.csv 단일 파일 기준. 주의: idx_start 오염 관련 Entry_Steady 결과는 재실행 필요 ([[I3]] 참고).
  - **B4**: run-sequence 모델이 실제로 순서를 쓰는지 검증. 스크립트 파일명 prefix는 구 'B2'(작성 시점 번호)이며 현재 라이브 Notion ID는 B4 — filename은 불변 유지.
  - **B5**: S1=센서 subset 전수 탐색, S2=ML 앙상블 평균, S3=스태킹 메타러너. 단, 고정 센서 정책(2026-06-22) 채택으로 own-best subset은 폐지됨([[B7]] 참고).
  - **B6**: 5종 평균은 모든 단일 base를 능가하나 튜닝 best FeatLSTM 0.0922엔 못 미침. Notion 제목이 'B6_S1'로 브래킷 없이 등록되어 표기 불일치 — 추후 정리 권장.
  - **B7**: 고정 센서 정책(smcDC·AE_table 제외) 기준 6모델 개별 LOCV RMSE. ⚠️ 라이브 Notion Experiment DB에 아직 미등록 — 차후 B7로 등록 대상.
  - **I5**: FiLM은 정식 모델로 코드화(feature_film_gru, 유닛테스트 통과). LOCV 실측 미수행. Idea 페이지 소재로 보이며 Experiment DB에는 미노출 — 정식 실험화 시 등록 대상.
  - **E3**: Case 1 = 유일한 non-monotone VB 궤적(Run15 peak→Run17 감소). GRU 단조증가만 학습해 파국적 오차(GRU/XGB 3.10배). [[E4]]와 스크립트 공유.
  - **E4**: Delta baseline 분포 편이 = 피처 파이프라인 결함(GRU/XGB 1.07). E3와 스크립트 공유.
  - **E5**: 9-model LOCV-3 baseline + flute-label 증강. 스크립트 파일명 prefix는 구 'B1' (NASA B1과 무관) — filename 불변 유지, 개념 ID는 PHM 정책에 따라 E5.
  - **E6**: 스크립트 파일명 prefix는 구 'E5'. 개념 ID E6으로 정렬(E5는 PHM baseline 점유).

## ⚪ Planned (코드 미존재/대기)

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `B3` | Model x (Entry+Steady) | NASA | ⚪ planned | [B3](https://app.notion.com/p/3873fe1c1eaf80ef88ffcbea37ae130c) | — | — | — |
| `E2` | Hidden State 분석 — GRU 내부 표현 vs VB trajectory | NASA | ⚪ planned | [E2](https://app.notion.com/p/3803fe1c1eaf8143964dfcd81409cb55) | — | — | — |

  - **B3**: Entry+Steady 입력에 대해 10개 모델 전부 신규 실행 필요(Carry-forward 제외). filename-prefix가 B3인 run_B3_S1_comprehensive_baseline.py와는 무관(그건 구 naive baseline). 라이브 Notion에서 B3 = Model x (Entry+Steady).
  - **E2**: 코드 미존재 — 분석 설계 단계.

## 🔴 Discarded (인용·재사용 금지)

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `I3` | Entry_Steady segment HPO | NASA | 🔴 discarded | — | — | — | `run_I3_S1_seq_hpo.py` |
| `I4` | Entry_Steady 관련 후속 | NASA | 🔴 discarded | — | — | — | — |
| `cai2020` | Cai2020 hybrid LSTM 재현 | NASA | 🔴 discarded | — | — | — | — |
| `prefix-fixed` | Prefix 비율 고정값 접근 (H12~H16) | NASA | 🔴 discarded | — | — | — | `run_H12_S1_input_ratio_sweep.py`<br>`run_H13_S1_input_segment_sweep.py`<br>`run_H14_S1_entry_steady_ratio_sweep.py`<br>`run_H15_S1_entry_surround_ratio_sweep.py`<br>`run_H16_S1_custom_feat_ratio_sweep.py` |

  - **I3**: idx_start(Steady 시작 경계) 오염(2026-06-23). Stage A/C의 Entry_Steady/ Steady/Steady_v2 RMSE(0.083903, 0.086679, 0.118339 등) 전부 인용·재사용 금지. cutting_segment_index.csv 기준 재실행 필요. 라이브 Notion DB 미노출.
  - **I4**: I3와 동일한 idx_start 오염 영향. 재실행 필요(2026-06-23).
  - **prefix-fixed**: GRU prefix=80% → 0.081977 이지만 인접 비율(70%→0.098,90%→0.093)과 단절된 단일 지점. 고정 상수의 일반화 보장 없음 → 메인 비교에서 배제(2026-06-22).
  - **cai2020**: RMSE 0.0626이나 test 시점에 이전 run의 실측 VB를 입력으로 사용 — 배포 시 알 수 없는 값을 가정하는 비현실적 설정 → 메인 비교에서 배제(2026-06-22).

## ID ↔ 스크립트 매핑 (전체)

| id | notion | status | script |
|---|---|---|---|
| `B1` | B1 | active | `scripts/run_B1_S1_comparison_feature_based.py` |
| `B1` | B1 | active | `scripts/run_B1_S2_comparison_excl_case1.py` |
| `B2` | B2 | active | `scripts/run_B2_S1_segment_ablation.py` |
| `B2` | B2 | active | `scripts/run_B2_S2_segment_ablation_remaining.py` |
| `B4` | B4 | active | `scripts/run_B2_S1_shuffled_ablation.py` |
| `B5` | B5 | active | `scripts/run_B5_S1_sensor_subset_search_ml.py` |
| `B5` | B5 | active | `scripts/run_B5_S2_ml_ensemble_average.py` |
| `B5` | B5 | active | `scripts/run_B5_S3_stacking_meta_gru.py` |
| `B6` | B6 | active | `scripts/run_B6_S1_inverse_disagreement_sequence_weighted_ensemble.py` |
| `B7` | — | active | `scripts/run_B7_S1_fixed_sensor_individual.py` |
| `E1` | E1 | active | `scripts/run_E1_S1_sequence_length_sensitivity.py` |
| `E3` | E3 | active | `scripts/run_H7_S1_case1_case12_difficulty_analysis.py` |
| `E4` | E4 | active | `scripts/run_H7_S1_case1_case12_difficulty_analysis.py` |
| `E5` | — | active | `scripts/run_B1_S1_phm2010_feature_baseline.py` |
| `E5` | — | active | `scripts/run_B1_S2_phm2010_flute_augment.py` |
| `E6` | — | active | `scripts/run_E5_S1_phm2010_delta_feature.py` |
| `I1` | I1 | active | `scripts/run_I1_S1_feature_component_ablation.py` |
| `I1` | I1 | active | `scripts/run_I1_S2_feature_component_all_sensors_lstm.py` |
| `I5` | — | active | `scripts/run_H4_S5_feature_film_gru_segments.py` |
| `I5` | — | active | `scripts/run_H4_S5_feature_gru_hpo.py` |
| `B3` | B3 | planned | `—` |
| `E2` | E2 | planned | `—` |
| `I3` | — | discarded | `scripts/run_I3_S1_seq_hpo.py` |
| `I4` | — | discarded | `—` |
| `cai2020` | — | discarded | `—` |
| `prefix-fixed` | — | discarded | `scripts/run_H12_S1_input_ratio_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H13_S1_input_segment_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H14_S1_entry_steady_ratio_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H15_S1_entry_surround_ratio_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H16_S1_custom_feat_ratio_sweep.py` |

