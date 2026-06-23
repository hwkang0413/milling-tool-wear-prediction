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
| `segment-aware` | ⚫ abandoned | 절삭 구간(entry/steady/exit) 기반 구 H1~H9 접근. run-sequence로 전환됨. |
| `run-sequence` | 🟢 active | run 간 순차 의존성을 GRU/LSTM으로 모델링(핵심 가설, NASA 중심, 현재 초점). |
| `phm2010-followup` | ⚪ planned | PHM2010 일반화 검증(후속 연구). 전부 E class, 현재 Notion 미등록. |

## 제목 정책

```
정식 제목 = "<Class[B|I|E]><#>: <Subject>" (예: "B1: Comparison: Feature-based Model").
최상위 실험=Class+번호 1개(제목에 S# 금지). 같은 Subject 내 갈래는 S<#>를
해당 Subject 페이지 내부에서만 사용. ledger에선 notion_id=Class+번호, title=Subject,
id=고정 슬러그. 표시 제목은 생성기가 `notion_id: title`로 합성.
```

정식 제목 = `notion_id: title` (ledger `id`는 Notion 독립 고정 슬러그). Notion 형식:

| 정식 제목(canonical) | slug(불변) | 현재 notion |
|---|---|---|
| `B1: Comparison: Feature-based Model` | `feat-model-comparison` | [B1](https://app.notion.com/p/3873fe1c1eaf806f812bc129ef2f83d4) |
| `B2: Ablation: Segment` | `segment-ablation` | [B2](https://app.notion.com/p/3873fe1c1eaf8093b276eff86cc2a5a7) |
| `B3: Model x (Entry+Steady)` | `model-x-entrysteady` | [B3](https://app.notion.com/p/3873fe1c1eaf80ef88ffcbea37ae130c) |
| `B4: Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가` | `shuffled-ablation` | [B4](https://app.notion.com/p/3803fe1c1eaf81ed993dc1f3d7b36926) |
| `B5: ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble` | `idswe-ensemble` | [B5](https://app.notion.com/p/3873fe1c1eaf81d9a8c1fb39916f6acc) |
| `E1: Sequence Length Sensitivity — 이전 N run 이력 의존성` | `seq-length-sensitivity` | [E1](https://app.notion.com/p/3803fe1c1eaf8143b732e9dba4a55a2a) |
| `I1: Ablation: Feature component` | `feature-component-ablation` | [I1](https://app.notion.com/p/3803fe1c1eaf81f2b8cbdcda651b4a59) |
| `I2: Delta Representation Ablation` | `delta-representation-ablation` | [I2](https://app.notion.com/p/3883fe1c1eaf81cf9d49cbd8743ee1d8) |

> ✅ 라이브 Notion 제목은 정책 형식(`X: Subject`)으로 정렬됨. ledger `id`는 Notion 번호와 분리된 고정 슬러그라 renumber에 불변. 이후 항목도 이 형식 유지.

## 🟢 Active (정책 준수 · 유효 결과 보유)

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `delta-representation-ablation` | Delta Representation Ablation | NASA | 🟢 active | [I2](https://app.notion.com/p/3883fe1c1eaf81cf9d49cbd8743ee1d8) | — | 개선 없음(중립): baseline FeatLSTM 0.0959 유지. rel/robust는 aggregate 악화. 단 Case 12(E4)는 sequence에서 급개선(FeatLSTM 0.155→rel 0.082) | `run_I2_S1_delta_representation_ablation.py` |
| `feat-model-comparison` | Comparison: Feature-based Model | NASA | 🟢 active | [B1](https://app.notion.com/p/3873fe1c1eaf806f812bc129ef2f83d4) | — | FeatLSTM 0.095934 ±0.0014 (S1, 4센서·MSE 정책준수, 15-case LOCV). FeatGRU 0.103496 | `run_B1_S1_comparison_feature_based.py`<br>`run_B1_S2_comparison_excl_case1.py` |
| `feature-component-ablation` | Ablation: Feature component | NASA | 🟢 active | [I1](https://app.notion.com/p/3803fe1c1eaf81f2b8cbdcda651b4a59) | H20 | Delta+Meta가 best (S1 GRU 3센서 0.09512). Delta가 핵심 성분, Raw 단독 최약(0.144). All-sensor(S2)는 focused subset보다 열위(0.11~0.14) → 센서선택 지지 | `run_I1_S1_feature_component_ablation.py`<br>`run_I1_S2_feature_component_all_sensors_lstm.py` |
| `idswe-ensemble` | ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble | NASA | 🟢 active | [B5](https://app.notion.com/p/3873fe1c1eaf81d9a8c1fb39916f6acc) | B6 | E1 static-seq(0.7/0.3) 0.090861 best (E2 ID-SWE 0.091709 / E0 mean 0.092570 / E3 0.093366). 전 앙상블이 best single base FeatLSTM 0.095934를 능가 — 정책준수 4센서에서 앙상블 이득 확인 | `run_B6_S1_inverse_disagreement_sequence_weighted_ensemble.py` |
| `segment-ablation` | Ablation: Segment | NASA | 🟢 active | [B2](https://app.notion.com/p/3873fe1c1eaf8093b276eff86cc2a5a7) | — | Full ≈ Entry_Steady가 최선(FeatLSTM Full 0.0959 ≈ Entry_Steady 0.0966). Steady·Entry 단독은 크게 악화(0.12~0.15). 구간 격리 무이득 | `run_B2_S1_segment_ablation.py`<br>`run_B2_S2_segment_ablation_remaining.py` |
| `seq-length-sensitivity` | Sequence Length Sensitivity — 이전 N run 이력 의존성 | NASA | 🟢 active | [E1](https://app.notion.com/p/3803fe1c1eaf8143b732e9dba4a55a2a) | H21 | 이력 길수록 단조 개선: N=1 0.2778 → N=3 0.1871 → N=5 0.1594 → N=all 0.1035. 전체 이력이 압도적 best — run 이력 의존성 확인(B4와 일관) | `run_E1_S1_sequence_length_sensitivity.py` |
| `shuffled-ablation` | Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가 | NASA | 🟢 active | [B4](https://app.notion.com/p/3803fe1c1eaf81ed993dc1f3d7b36926) | H19 | Δ RMSE +0.0269 (+26.0%): ordered 0.103496 → shuffled 0.130415 (>2σ) → GRU가 run 순서를 유의하게 사용 [핵심 가설 지지] | `run_B2_S1_shuffled_ablation.py` |

  - **feat-model-comparison**: 2026-06-23 정책준수 재실행(mask=45/AC+vT+vS+aS, MSE, 19-dim). S1=15-case 전체, S2=Case1 제외 14-case. S2에서 FeatLSTM 0.080916/FeatGRU 0.086954로 sequence가 급락(Δ≈−0.015) — Case1(non-monotone)이 sequence 모델 RMSE의 지배적 페널티임을 재확인([[case1-nonmonotone]]). ML 모델은 Case1 제외 시 소폭 악화. 산출물 정책(predictions.csv + case별 vb_trajectories) 포함 실행: exec: experiments/executions/B1/S1/2026-06-23_114012_*, .../S2/2026-06-23_115056_*
  - **segment-ablation**: Segment 독립변수 ablation(나머지 A 고정, 4센서/MSE/19-dim). S1=Full/Exclude_exit, S2=Entry/Steady/Entry_Steady(idx_start 오염 이슈 폐기 후 실행). 5-segment 결론: Full ≈ Entry_Steady ≈ Exclude_exit(거의 동일) > Steady > Entry. 즉 전체 절삭구간을 쓰는 게 최선이고 noload/exit 제거(=Entry_Steady)는 무손실이나 그 이상 이득 없음; Steady/Entry 단독 격리는 손해. 6-way sanity(FeatLSTM/Full 0.095934). B2 완결. exec: experiments/executions/B2/S1/2026-06-23_173526_*, .../S2/2026-06-23_175357_*
  - **shuffled-ablation**: 2026-06-23 정책준수 재실행(mask=45/4센서, MSE, 19-dim). ordered GRU 0.103496은 B1_S1 FeatGRU와 정확히 일치(sanity OK). 산출물: ordered/shuffled per-run predictions.csv + case별 vb_trajectories. exec dir를 B2/S1→B4/S1로 분리(실제 B2 충돌 방지). exec: experiments/executions/B4/S1/2026-06-23_121057_*
  - **idswe-ensemble**: 2026-06-23 정책준수 재실행(구 B6→B5 renumber, slug 불변). 전 base 모델 AC+vT+vS+aS(mask=45)·MSE·19-dim 통일(own-best subset 폐지). base FeatLSTM 0.095934· FeatGRU 0.103496는 B1_S1/B4/E1과 정확히 일치(5-way sanity OK). 적응 게이팅 E2는 E0 mean 대비 근소 우위(-0.0009)이나 static E1에 못 미침 — 게이팅 이득은 미미. 산출물: per-run predictions.csv(base5+E0~E3) + case별 trajectory_id_swe. exec(S1): experiments/executions/B5/S1/2026-06-23_150438_* S2(gating meta-learner, run_B5_S2_gating_meta_learner.py): 학습형 게이트(run별 softmax 가중). meta 0.094747 — best single(FeatLSTM 0.0959)은 이기나 E0 mean 0.0926·static E1 0.0909엔 못 미침(분산↑). 학습 게이팅도 단순결합 못 넘음(중립). 가중치 per-VB 기록(predictions.csv w_* + weight_stacked_area). 평균가중 FeatLSTM 0.30/XGB 0.30/SVR 0.20/GRU 0.12/RF 0.07. exec(S2): .../B5/S2/2026-06-23_162246_*
  - **feature-component-ablation**: I class — A3~A7(센서/segment/차원/meta) 탐색 허용(A1·A2·A8·MSE 고정). 2026-06-23 재실행(loss MSE, 산출물 정책). S1=GRU AC+vT+vS(3센서) 6-feature-condition ablation: Delta+Meta 0.09512 best(구 ref와 일치), Delta+Meta에 Raw 추가 시 악화 → 채택 정당화. S2=All sensors(6) × GRU/LSTM: 전 조건이 3센서 S1보다 열위, Delta 성분이 지배적. 산출물: 조건별 per-run predictions.csv + case별 vb_trajectories. exec: experiments/executions/I1/S1/2026-06-23_142935_*, .../S2/2026-06-23_143839_*
  - **delta-representation-ablation**: I class(신규, 2026-06-23) — delta 정의 2×2 ablation(#1 rel, #2 robust=초기 2-run median). 모델 FeatGRU/LSTM(5-seed)+XGBoost(1-seed), 4센서/MSE/19-dim 고정. 결과(negative/진단): rel·robust 모두 aggregate RMSE 악화(0.091 벽 못 넘음). 그러나 E4 가설 확인 — robust/rel delta가 Case 12 baseline 편이를 sequence에서 극적 개선 (FeatLSTM Case12 0.155→0.082, FeatGRU 0.160→0.110). 정상 case는 손해 → net 악화. 전역 delta 재정의는 무딘 도구; case-adaptive(병적 case만 robust-ref) 후속 여지. XGBoost는 절대 delta가 더 적합(rel에서 Case12 0.083→0.232 악화). exec: experiments/executions/I2/S1/2026-06-23_171620_*
  - **seq-length-sensitivity**: 2026-06-23 정책준수 재실행(mask=45/4센서, MSE, 19-dim). N=all 0.103496은 B1_S1 FeatGRU·B4 ordered와 정확히 일치(3-way sanity OK). N=5~10 plateau 후 N=all에서 큰 도약. 산출물: N-조건별 per-run predictions.csv + case별 vb_trajectories. exec: experiments/executions/E1/S1/2026-06-23_122740_*

## 🔵 To-run (Notion 현행 · 정의 확정 · 전 통제변수+MSE 재실행 대상)

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `model-x-entrysteady` | Model x (Entry+Steady) | NASA | 🔵 to-run | [B3](https://app.notion.com/p/3873fe1c1eaf80ef88ffcbea37ae130c) | — | — | — |

  - **model-x-entrysteady**: Entry+Steady 입력에 10개 모델 전부 신규 실행(기존 결과 없음).

## 🟠 Superseded

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `case1-nonmonotone` | Case 1 Non-Monotone VB 분석 | NASA | 🟠 superseded | — | E3, H7 | — | `run_H7_S1_case1_case12_difficulty_analysis.py` |
| `case12-delta-bias` | Case 12 Delta Baseline 편이 분석 | NASA | 🟠 superseded | — | E4, H7 | — | `run_H7_S1_case1_case12_difficulty_analysis.py` |
| `fixed-sensor-eval` | 고정 센서(AC+vT+vS+aS) 개별 모델 평가 | NASA | 🟠 superseded | — | B7 | — | `run_B7_S1_fixed_sensor_individual.py` |
| `phm-delta-feature` | PHM2010 Delta-feature 비대칭 해소 | PHM2010 | 🟠 superseded | — | E6 | — | `run_E5_S1_phm2010_delta_feature.py` |
| `phm-feat-baseline` | PHM2010 Feature-GRU LOCV baseline | PHM2010 | 🟠 superseded | — | E5, B1-file | — | `run_B1_S1_phm2010_feature_baseline.py`<br>`run_B1_S2_phm2010_flute_augment.py` |
| `sensor-subset-search` | Sensor Subset Search per Model | NASA | 🟠 superseded | — | B5-old | — | `run_B5_S1_sensor_subset_search_ml.py`<br>`run_B5_S2_ml_ensemble_average.py`<br>`run_B5_S3_stacking_meta_gru.py` |

  - **fixed-sensor-eval**: Notion 폐기. 4센서(A3 준수)지만 ε-RMSE loss 미준수. 직전 잠정 best의 근거였음.
  - **sensor-subset-search**: Notion 폐기. 고정 센서 정책 채택으로 own-best subset 탐색 폐지.
  - **case1-nonmonotone**: Notion 폐기(분석 페이지). 진단 내용은 methods §8에 보존.
  - **case12-delta-bias**: Notion 폐기(분석 페이지). 진단 내용은 methods §8에 보존.
  - **phm-feat-baseline**: 후속연구. Notion 미등록.
  - **phm-delta-feature**: 후속연구. Notion 미등록.

## 🔴 Discarded (인용·재사용 금지)

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `cai2020` | Cai2020 hybrid LSTM 재현 | NASA | 🔴 discarded | — | — | — | — |
| `prefix-fixed` | Prefix 비율 고정값 접근 (H12~H16) | NASA | 🔴 discarded | — | — | — | `run_H12_S1_input_ratio_sweep.py`<br>`run_H13_S1_input_segment_sweep.py`<br>`run_H14_S1_entry_steady_ratio_sweep.py`<br>`run_H15_S1_entry_surround_ratio_sweep.py`<br>`run_H16_S1_custom_feat_ratio_sweep.py` |

  - **prefix-fixed**: GRU prefix=80%→0.081977이나 인접 비율과 단절된 단일 지점, 일반화 보장 없음 + A7(입력길이 Full) 정책 위배 → 배제.
  - **cai2020**: 0.0626이나 test 시점 이전 run 실측 VB를 입력으로 사용(비현실적 leakage) → 배제.

## ⚫ Archived

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `hidden-state-analysis` | Hidden State 분석 — GRU 내부 표현 vs VB trajectory | NASA | ⚫ archived | — | E2 | — | — |
| `repr-learning-film` | 표현학습 PoC (FiLM + Rank-N-Contrast) | NASA | ⚫ archived | — | I5 | — | `run_H4_S5_feature_film_gru_segments.py`<br>`run_H4_S5_feature_gru_hpo.py` |

  - **hidden-state-analysis**: Notion 폐기. 코드 미존재. 필요 시 재정의.
  - **repr-learning-film**: Idea 페이지 소재(Experiment DB 미등록). FiLM 정식 코드화됨, LOCV 미수행.

## 기존 결과 버킷 (재실행 전 보존 · execution 폴더 삭제 금지)

| 실험(slug) | notion | bucket | 기존 결과 | 사유 |
|---|---|---|---|---|
| `case1-nonmonotone` | — | 🟠 superseded | GRU 0.2426 / XGB 0.0784 (비율 3.10) — non-monotone 궤적 | 분석 결과(참고용 보존) |
| `case12-delta-bias` | — | 🟠 superseded | GRU 0.1687 / XGB 0.1580 (비율 1.07) — 피처 파이프라인 결함 | 분석 결과(참고용 보존) |
| `feat-model-comparison` | B1 | 🟠 superseded | FeatLSTM 0.092217 / FeatGRU 0.095122 | AC+vT+vS 3센서(A3 미준수)·15-dim(A5). 정책준수 재실행으로 대체됨 |
| `feature-component-ablation` | I1 | 🟠 superseded | (구 feature component ablation 실행, 구 정책) | 정책준수(MSE+산출물) 재실행으로 대체됨 |
| `fixed-sensor-eval` | — | 🟠 superseded | FeatLSTM 0.097576 / FeatGRU 0.1052 / XGB 0.1145 / SVR 0.1179 / RF 0.1234 / Ridge 0.1385 | ε-RMSE loss — MSE 재실행 필요. exec: experiments/executions/B7/S1/2026-06-22_204447_* |
| `idswe-ensemble` | B5 | 🟠 superseded | E0 평균 0.096644 (게이팅 E2/E3 무이득, 구 3센서·ε-RMSE) | 비정책 base — 정책준수 재실행으로 대체됨 |
| `phm-delta-feature` | — | 🟠 superseded | FeatLSTM delta 20.23 µm / FeatGRU raw+delta 20.39 (sequence가 RF 역전) | PHM 후속 — 보류 |
| `phm-feat-baseline` | — | 🟠 superseded | FeatLSTM 22.04 µm (raw feature) | PHM 후속 — 현재 NASA 초점, 보류 |
| `segment-ablation` | B2 | 🔴 discarded | 구 Entry_Steady/Steady RMSE(0.083903, 0.086679 등, 구 I3/I4) | idx_start 오염 의심 시절 폐기 + 비정책(3센서/ε-RMSE). 정책준수 S2로 대체됨 |
| `sensor-subset-search` | — | 🟠 superseded | B5_S2 4-ML 단순평균 0.103189 | 센서 subset 자유탐색 = 현 A3 고정정책 위배 |
| `seq-length-sensitivity` | E1 | 🟠 superseded | (구 sequence length sweep 실행, 3센서) | 구 정책 — 정책준수 재실행으로 대체됨 |
| `shuffled-ablation` | B4 | 🟠 superseded | (구 B2 슬롯 셔플 ablation 실행, 3센서) | 구 센서/loss 정책 — 정책준수 재실행으로 대체됨 |

## ID ↔ 스크립트 매핑 (전체)

| id | notion | status | script |
|---|---|---|---|
| `delta-representation-ablation` | I2 | active | `scripts/run_I2_S1_delta_representation_ablation.py` |
| `feat-model-comparison` | B1 | active | `scripts/run_B1_S1_comparison_feature_based.py` |
| `feat-model-comparison` | B1 | active | `scripts/run_B1_S2_comparison_excl_case1.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S1_feature_component_ablation.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S2_feature_component_all_sensors_lstm.py` |
| `idswe-ensemble` | B5 | active | `scripts/run_B6_S1_inverse_disagreement_sequence_weighted_ensemble.py` |
| `segment-ablation` | B2 | active | `scripts/run_B2_S1_segment_ablation.py` |
| `segment-ablation` | B2 | active | `scripts/run_B2_S2_segment_ablation_remaining.py` |
| `seq-length-sensitivity` | E1 | active | `scripts/run_E1_S1_sequence_length_sensitivity.py` |
| `shuffled-ablation` | B4 | active | `scripts/run_B2_S1_shuffled_ablation.py` |
| `model-x-entrysteady` | B3 | to-run | `—` |
| `case1-nonmonotone` | — | superseded | `scripts/run_H7_S1_case1_case12_difficulty_analysis.py` |
| `case12-delta-bias` | — | superseded | `scripts/run_H7_S1_case1_case12_difficulty_analysis.py` |
| `fixed-sensor-eval` | — | superseded | `scripts/run_B7_S1_fixed_sensor_individual.py` |
| `phm-delta-feature` | — | superseded | `scripts/run_E5_S1_phm2010_delta_feature.py` |
| `phm-feat-baseline` | — | superseded | `scripts/run_B1_S1_phm2010_feature_baseline.py` |
| `phm-feat-baseline` | — | superseded | `scripts/run_B1_S2_phm2010_flute_augment.py` |
| `sensor-subset-search` | — | superseded | `scripts/run_B5_S1_sensor_subset_search_ml.py` |
| `sensor-subset-search` | — | superseded | `scripts/run_B5_S2_ml_ensemble_average.py` |
| `sensor-subset-search` | — | superseded | `scripts/run_B5_S3_stacking_meta_gru.py` |
| `cai2020` | — | discarded | `—` |
| `prefix-fixed` | — | discarded | `scripts/run_H12_S1_input_ratio_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H13_S1_input_segment_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H14_S1_entry_steady_ratio_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H15_S1_entry_surround_ratio_sweep.py` |
| `prefix-fixed` | — | discarded | `scripts/run_H16_S1_custom_feat_ratio_sweep.py` |
| `hidden-state-analysis` | — | archived | `—` |
| `repr-learning-film` | — | archived | `scripts/run_H4_S5_feature_film_gru_segments.py` |
| `repr-learning-film` | — | archived | `scripts/run_H4_S5_feature_gru_hpo.py` |

