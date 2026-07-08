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

## Core Experiments (2026-07-08, 사용자 확정)

논문에 독립된 절로 실리는 실험. 나머지는 POSITIVE라도 더 이상 세부 실험을 이어가지 않는다(ledger `core: true`, Notion `Core` 체크박스로 표시).

| id | notion | 목적 |
|---|---|---|
| `feat-model-comparison` | [B1](https://app.notion.com/p/3873fe1c1eaf806f812bc129ef2f83d4) | Run-level Sequential vs. Run-level independent 비교 |
| `shuffled-ablation` | [B4](https://app.notion.com/p/3803fe1c1eaf81ed993dc1f3d7b36926) | Run-level Sequential approach의 순서 활용 효과 확인 (Ablation) |
| `feature-component-ablation` | [I1](https://app.notion.com/p/3803fe1c1eaf81f2b8cbdcda651b4a59) | Delta(파생변수)의 효과 확인 |
| `feature-noise-aug-lstm` + `feature-noise-aug-all-b1` | [I4](https://app.notion.com/p/38b3fe1c1eaf81448759f678141e748f) + [I5](https://app.notion.com/p/38b3fe1c1eaf819ba93bfa35130570b1) | Feature vector 노이즈 기반 증강의 이점 확인(I4, Ablation) 및 all-model 일반화 확인(I5) — **논문에는 discovery→generalization 한 절로 병합 서술** |
| `immd-monoreg-combined` | [I15](https://app.notion.com/p/3903fe1c1eaf812db548fdd08be00933) | Run-order 일관성(MonoReg) + cross-case 정렬(IMMD) 결합이 Run-level Sequential 3개 모델(FeatLSTM/FeatGRU/FeatTCN) 전부에 이득인지 확인 |
| `full-pool-gating` | [I16](https://app.notion.com/p/3903fe1c1eaf81d88828f28a32be4d84) | Run-level sequential과 Run-level independent의 앙상블로 성능 개선 여부 검증 |
| `physics-guided-adjustment` + `pga-on-i16-ensemble` | [I19](https://app.notion.com/p/3903fe1c1eaf817e8598d8a995f4abc3) + [I20](https://app.notion.com/p/3903fe1c1eaf81f3b3bcc2f4a96afa0f) | 관련 연구의 후처리 보정 방법 채택 및 성능 추가 개선 확인 — **단독 결과가 아니라 I16의 확장으로만 논문에 적용 언급** |
| `runpos-weight-flattening` | [I23](https://app.notion.com/p/3913fe1c1eaf8104a6bcf15c18698961) | Run 진행도 기반 게이트 가중치 flattening 후처리로 I16 앙상블 추가 개선 확인 |
| `learned-repr-tcn-gru` | [E4](https://app.notion.com/p/3893fe1c1eaf81c3b0b2dac2af76d002) | TS-forecast Pretext Run-level sequential approach 모델 성능 실험, feature selection 문제 완화 |

**구조적 의존성(내부 데이터, Core 아님)**: `dl-seq-hpo`(I8, I14/I15/I16의 base 아키텍처 출처), `hpo-kl-ensemble`(I11, I16의 baseline "Δ_I11" 기준점) — 독립 절 없이 방법론 각주로만 인용.

**이번 정리로 폐기(abandoned)**: `monoreg-run-order`(I14, 3-stat 재실행에서도 3개 모델 전부 I15에 열위 확인 — I15의 ablation 성분으로 흡수), `delta-representation-ablation`(I2, 결론은 유효하나 트랙 종결 — 서사는 I1이 담당).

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
| `E4: Learned Representation: CNN Encoder x Cell x Pretrain Grid` | `learned-repr-tcn-gru` | [E4](https://app.notion.com/p/3893fe1c1eaf81c3b0b2dac2af76d002) (구 I3, 2026-07-08 재분류) |
| `I1: Ablation: Feature component` | `feature-component-ablation` | [I1](https://app.notion.com/p/3803fe1c1eaf81f2b8cbdcda651b4a59) |
| `I2: Delta Representation Ablation` | `delta-representation-ablation` | [I2](https://app.notion.com/p/3883fe1c1eaf81cf9d49cbd8743ee1d8) |

> ✅ 라이브 Notion 제목은 정책 형식(`X: Subject`)으로 정렬됨. ledger `id`는 Notion 번호와 분리된 고정 슬러그라 renumber에 불변. 이후 항목도 이 형식 유지.

## 🟢 Active (정책 준수 · 유효 결과 보유)

| id | title | dataset | status | notion | aliases(구 id) | best | scripts |
|---|---|---|---|---|---|---|---|
| `delta-representation-ablation` | Delta Representation Ablation | NASA | 🟢 active | [I2](https://app.notion.com/p/3883fe1c1eaf81cf9d49cbd8743ee1d8) | — | 개선 없음(중립): baseline FeatLSTM 0.0959 유지. rel/robust는 aggregate 악화. 단 Case 12(E4)는 sequence에서 급개선(FeatLSTM 0.155→rel 0.082) | `run_I2_S1_delta_representation_ablation.py` |
| `ensemble-composition-ablation` | Ensemble Composition Ablation (미등록) | NASA | 🟢 active | `—` (Notion 미등록) | — | [S1 quick-check, 2026-07-07] Sequence-only(6모델) 단순평균 RMSE=0.091789 vs Run-independent-only(10모델) 단순평균 RMSE=0.112035(+22.1%, 열위). 전체 16모델 단순평균=0.094962도 sequence-only보다 나쁨. 단일 최고 FeatLSTM(seed-avg)=0.092703. S2(leave-one-out)·S3(weighted 결합)·S4(case별 분해) 계획만, 미착수 | `run_ensemble_composition_ablation.py` |
| `feat-model-comparison` | Comparison: Feature-based Model | NASA | 🟢 active | [B1](https://app.notion.com/p/3873fe1c1eaf806f812bc129ef2f83d4) | — | [공식, 2026-07-06] FeatLSTM 0.093037±0.001517 (16개 모델 통합 표 1위, S12/EXTRAPOLATED_RUNS+3stat_nomean/15-dim — 현행 A5 기준 공식 baseline). FeatGRU 0.096631 2위. pre-A5-change 참고값: S7 FeatLSTM 0.094252(4-stat/19-dim, 24모델 최종 통합표 S10/B1_F는 아직 3-stat 미재실행). | `run_B1_S1_comparison_feature_based.py`<br>`run_B1_S2_comparison_excl_case1.py`<br>`run_B1_S3_extended_models.py`<br>`run_B1_S4_signal_models.py`<br>`run_B1_S12_all16_3stat_official_baseline.py` |
| `feature-component-ablation` | Ablation: Feature component | NASA | 🟢 active | [I1](https://app.notion.com/p/3803fe1c1eaf81f2b8cbdcda651b4a59) | H20 | [공식 A5] FeatLSTM 0.093037(Delta+Meta 3stat_nomean, ±0.001517) — B1_S12(16모델)에서도 best-of-16으로 확정. [비공식 진단, 2026-07-07] S7~S10: absmax 1개만 남기면(7-dim) FeatLSTM/FeatGRU/FeatTCN 전부 공식 대비 개선(S8: 0.086069/0.087448/0.101161), noise-aug(α=0.10) 추가 시 FeatLSTM 0.081749/FeatGRU 0.082079까지(NASA 0.080 gap<0.002) — **트랙 종결(2026-07-07, nested-CV 비용 대비 실익 작음), 공식 A5는 3-stat 유지, absmax-only는 Future Work 각주**. | `run_I1_S1_feature_component_ablation.py`<br>`run_I1_S2_feature_component_all_sensors_lstm.py`<br>`run_I1_S3_stat_ablation_nomean.py`<br>`run_I1_S7_single_stat_ablation.py`<br>`run_I1_S8_absmax_only_featgru_feattcn.py`<br>`run_I1_S9_ac_only_absmax_vs_moving.py`<br>`run_I1_S10_absmax_noise_aug.py` |
| `feature-noise-aug-all-b1` | Feature Noise Augmentation — All B1 Statistical Models | NASA | 🟢 active | [I5](https://app.notion.com/p/38b3fe1c1eaf819ba93bfa35130570b1) | — | [현 공식 A5=3-stat+C7R8, S2, 2026-07-07] FeatLSTM::NoiseAug_a20=0.087677 best (FeatLSTM::Baseline=0.093037이 B1_S12과 정확히 일치, sanity). FeatGRU -8.8%(a25), FeatTCN -7.5%(a30) — DL-Seq 3종 전부 noise aug로 개선 유지, 개선폭은 구 4-stat(S1) 대비 다소 축소. | `run_I5_S1_noise_aug_all_b1.py`<br>`run_I5_S2_noise_aug_all_b1_3stat.py` |
| `full-pool-gating` | Full-Pool Prior-KL GatingNet Ensemble (16 models, CarryForward 제외) | NASA | 🟢 active | [I16](https://app.notion.com/p/3903fe1c1eaf81d88828f28a32be4d84) | — | [역사적 수치, 폐기된 protocol] prior_E_sharper(τ=0.007) RMSE=0.080965 — 2026-07-01 당시 전체 공식 best, 지금은 소급 재현 불가. [비공식, S3] 정적 prior → 0.079096(트랙 종결). [3-stat 보완, S4] plain 모델 교체 시 0.093046로 악화(I14/I15 미반영이 원인). **[3-stat+C7R8 완전판, S5, 2026-07-07] I14_S4/I15_S5를 FeatLSTM/FeatGRU/FeatTCN 3개 전부에 재실행 반영(3개 모두 IMMD+MonoReg 채택) → RMSE=0.083029±0.001625(τ=0.005, best) — S4 악화를 대부분 회복했으나 S1의 역사적 수치는 회복 못함, I11(0.083059)과 사실상 동률. 이것이 현재 영구 확정된 protocol 하의 정직한 공식 수치. 리더보드 포인터를 S5로 갱신.** | `_i16_pool_cache.py`<br>`run_I16_S1_full_pool_gating.py`<br>`run_I16_S2_finetau_and_diagnosis.py`<br>`run_I16_S3_static_weighted_improved_base.py`<br>`_i16_pool_cache_3stat.py`<br>`run_I16_S4_full_pool_gating_3stat.py`<br>`_i16_pool_cache_3stat_v2.py`<br>`run_I16_S5_full_pool_gating_3stat_v2.py` |
| `idswe-ensemble` | ID-SWE — Inverse-Disagreement Sequence-Weighted Ensemble | NASA | 🟢 active | [B5](https://app.notion.com/p/3873fe1c1eaf81d9a8c1fb39916f6acc) | B6 | S5 kl_1.0(GatingNet+KL Prior) 0.088492±0.001 (5-seed mean) best — B5 신기록. E1 static-seq(0.7/0.3) 0.090741 대비 Δ=-0.0022. NASA 목표(≤0.080) 대비 gap=0.0085 | `run_B6_S1_inverse_disagreement_sequence_weighted_ensemble.py`<br>`run_B5_S2_gating_meta_learner.py`<br>`run_B5_S4_e1_weight_sensitivity.py`<br>`run_B5_precompute_base_cache.py`<br>`run_B5_S5_gating_with_lstm_prior.py` |
| `immd-monoreg-combined` | IMMD + MonoReg 결합 (3-way DWA, FeatLSTM/FeatGRU/FeatTCN) | NASA | 🟢 active | [I15](https://app.notion.com/p/3903fe1c1eaf812db548fdd08be00933) | — | [구 protocol] honest 공식수치(S3/S4): FeatLSTM 0.084666, FeatGRU 0.085799. **[현 공식 A5=3-stat+C7R8, S5, 2026-07-07] FeatTCN도 신규 포함해 3개 전부 재실행 — FeatLSTM=0.084566(근소 개선), FeatGRU=0.086302(근소 악화), FeatTCN=0.091663(IMMD+MonoReg 최초 적용, I8_S4 plain 대비 -10.2%). 3개 모두 I14_S4(MonoReg-only)보다 우세해 I16 pool에 전부 채택.** | `_i15_immd_monoreg_runner.py`<br>`run_I15_S1_immd_monoreg_featlstm.py`<br>`run_I15_S2_immd_monoreg_featgru.py`<br>`run_I15_S3_immd_monoreg_featlstm_honest.py`<br>`run_I15_S4_immd_monoreg_featgru_honest.py`<br>`_i15_immd_monoreg_runner_3stat.py`<br>`run_I15_S5_immd_monoreg_3models_3stat.py` |
| `learned-repr-tcn-gru` | Learned Representation: CNN Encoder x Cell x Pretrain Grid | NASA | 🟢 active | [E4](https://app.notion.com/p/3893fe1c1eaf81c3b0b2dac2af76d002) | I3 | ReprGRU_pretrained 0.099082±0.008 (R²0.62/MAE0.079, S2 forecast-pretrain) — 유일하게 FeatGRU 0.103496를 하회한 best. 지표는 LOCV-15 observed-VB, per-case→case평균, 5-seed(RMSE/R²/MAE). S1(from-scratch): ReprGRU 0.123211, ReprLSTM 0.125126, ReprGRU_pure 0.171701 (meta 제거 +0.049=수작업 meta 지배적). 사전학습 pretext 순위(pretrained arm): S2 forecast 0.099082(R²0.62) > S4 run-progression 0.107969(R²0.36) > S5 run-rank 0.110584(R²0.61) > S3 feat-distill 0.120422(R²0.42) > scratch 0.123975(R²-0.46). 결론: 모든 pretext가 scratch는 개선하나 FeatGRU를 넘은 건 forecast뿐. raw end-to-end는 작은 데이터에서 hand-crafted에 열위지만 라벨-free coarse-forecast 사전학습으로 역전. 예상과 달리 feat-distill이 최약 pretext. exec: I3/S{1..5}/2026-06-24_*.
| `monoreg-run-order` | Run-order Monotonicity-Consistency Regularization (PLPR 변형, FeatLSTM/FeatGRU/FeatTCN) | NASA | 🟢 active | [I14](https://app.notion.com/p/3903fe1c1eaf815b9473e350499b17c7) | — | [구 protocol] honest 공식수치(S3): FeatGRU 0.085404 (I11 갱신 실패). **[현 공식 A5=3-stat+C7R8, S4, 2026-07-07] FeatTCN도 신규 포함해 3개 전부 재실행 — FeatLSTM=0.086352(MonoReg-only 단독 첫 실행), FeatGRU=0.088233(근소 악화), FeatTCN=0.099789(MonoReg을 TCN에 첫 적용, I8_S4 대비 -2.2%). 3개 모두 I15_S5(IMMD+MonoReg)보다 열위 — I16 pool에는 I15_S5 채택.** | `_i14_monoreg_runner.py`<br>`run_I14_S1_monoreg_featlstm.py`<br>`run_I14_S2_monoreg_featgru.py`<br>`run_I14_S3_monoreg_featgru_case1_included.py`<br>`_i14_monoreg_runner_3stat.py`<br>`run_I14_S4_monoreg_3models_3stat.py` |
 | `run_I3_S1_repr_gru_tcn.py`<br>`run_I3_S2_repr_gru_forecast_pretrain.py`<br>`run_I3_S3_repr_gru_feat_distill.py`<br>`run_I3_S4_repr_gru_run_progression.py`<br>`run_I3_S5_repr_gru_run_rank.py`<br>`run_I3_S6_repr_lstm_forecast_pretrain.py` |
| `segment-ablation` | Ablation: Segment | NASA | 🟢 active | [B2](https://app.notion.com/p/3873fe1c1eaf8093b276eff86cc2a5a7) | — | Full ≈ Entry_Steady가 최선(FeatLSTM Full 0.0959 ≈ Entry_Steady 0.0966). Steady·Entry 단독은 크게 악화(0.12~0.15). 구간 격리 무이득 | `run_B2_S1_segment_ablation.py`<br>`run_B2_S2_segment_ablation_remaining.py` |
| `seq-length-sensitivity` | Sequence Length Sensitivity — 이전 N run 이력 의존성 | NASA | 🟢 active | [E1](https://app.notion.com/p/3803fe1c1eaf8143b732e9dba4a55a2a) | H21 | 이력 길수록 단조 개선: N=1 0.2778 → N=3 0.1871 → N=5 0.1594 → N=all 0.1035. 전체 이력이 압도적 best(단, S1은 평가 subset 교란 있음 → S2 참조) | `run_E1_S1_sequence_length_sensitivity.py`<br>`run_E1_S2_causal_window_sensitivity.py` |
| `shuffled-ablation` | Shuffled-Sequence Ablation — Run-sequence model이 순서를 쓰는가 | NASA | 🟢 active | [B4](https://app.notion.com/p/3803fe1c1eaf81ed993dc1f3d7b36926) | H19 | [현 공식 A5=3-stat, S3, 2026-07-07] FeatGRU 0.096631→0.161006(+66.6%), FeatLSTM 0.093037→0.151926(+63.3%), FeatTCN 0.108679→0.130065(+19.7%) — 3-stat 전환 후에도 shuffled>ordered 유지, 효과폭은 오히려 커짐. Repr축은 A5 무관, S2 값 유효. | `run_B2_S1_shuffled_ablation.py`<br>`run_B4_S2_shuffled_ablation_repr.py`<br>`run_B4_S3_shuffled_ablation_3stat.py` |

  - **feat-model-comparison**: 2026-06-23 정책준수 재실행(당시 A5=mask=45/AC+vT+vS+aS, MSE, 4-stat/19-dim). S1=15-case 전체, S2=Case1 제외 14-case. S2에서 FeatLSTM 0.080916/FeatGRU 0.086954로 sequence가 급락(Δ≈−0.015) — Case1(non-monotone)이 sequence 모델 RMSE의 지배적 페널티임을 재확인([[case1-nonmonotone]]). ML 모델은 Case1 제외 시 소폭 악화. 산출물 정책(predictions.csv + case별 vb_trajectories) 포함 실행: exec: experiments/executions/B1/S1/2026-06-23_114012_*, .../S2/2026-06-23_115056_* S3(2026-06-24): 모델 6종 추가 비교 — FeatTCN 0.112867, BNN(MC-dropout) 0.116720, GPR 0.120632, ElasticNet 0.124436, Lasso 0.127565, PLSR 0.134729. **전부 anchor FeatLSTM 0.0959/FeatGRU 0.1035 미달**(best 신규=FeatTCN, XGB 0.114 수준). 시사점: ① 짧은 run-시퀀스에서 **recurrent(GRU/LSTM) > TCN** — FeatTCN은 run-independent ML 수준에 그쳐 순서 활용 미흡(B4 GRU 순서 의존성과 대비). ② 선형/PLS는 하위 → feature→VB 비선형성. ③ BNN은 R²0.648로 최고 적합도이나 RMSE는 중위. exec: B1/S3/2026-06-24_*. S4(2026-06-25): raw-signal 모델 — 입력표현만 단일변수 변동(수작업 Delta+Meta → raw 신호), 나머지 통제변수는 B1과 동일(4센서 AC+vT+vS+aS raw, Full, MSE, LOCV-15 observed-VB, 5-seed, no leakage). SignalCNN(Conv1d+GAP, 9000 timesteps) 0.184502±0.0041(R²0.147), SignalGRU (GRU 64×2, Cai2020식 1/2 downsample→4500) 0.258053±0.0117(R²-1.335). **둘 다 feature 모델(FeatLSTM 0.0959)에 크게 열위** — 소규모(163 run)에서 raw end-to-end는 수작업 feature를 못 이김(SignalGRU는 mean보다 나쁜 R²<0). 폐기 구 B3 SignalCNN 0.1777(3센서)와 같은 결론을 정책준수(4센서·no-leakage)로 재확인. raw-signal의 유효 경로는 I3 ReprGRU(0.099, 표현학습)임을 방증. exec: experiments/executions/B1/S4/2026-06-25_141939_signal_models S12(2026-07-06) — I1_S4/S6에서 확인된 mean stat 제거 효과를 근거로 B-class 공식 A5를 Delta+Meta 15-dim(3stat_nomean: rms/std/absmax)으로 전환한 뒤, I16 pool과 동일한 16개 모델을 이 신규 A5로 재실행(configs/ 로드, S7과 동일한 참조 구현 방식). 나머지 통제변수(4센서/Full/MSE/LOCV-15/EXTRAPOLATED_RUNS)는 S7·S10과 동일. **결과(공식)**: FeatLSTM 0.093037(best, I1_S4/S6과 정확히 일치) / FeatGRU 0.096631 / CarryForward 0.096361(참고선) / WDCNN 0.108604 / FeatTCN 0.108679 / XGBoost 0.115984 / SVR 0.117259 / ReprGRU 0.119080 / BNN 0.119894 / RandomForest 0.121971 / ElasticNet 0.122207 / FeatureMLP 0.122725 / GPR 0.122916 / ReprLSTM 0.123333 / Lasso 0.126619 / PLSR 0.134600 / Ridge 0.135089. S7 대비 FeatLSTM -0.0012/FeatGRU -0.0044로 Run-level Sequential이 가장 크게 개선, 1·2위 독점 구도는 A5 전환 후에도 유지. 24모델 최종 통합표(S10/B1_F, SymRegRecursive/ReprTCN/SignalCNN 등 포함)는 아직 3-stat 미재실행. **B1의 공식 baseline은 이제 S12이며 S7(4-stat/19-dim)은 pre-A5-change reference로 격하**. exec: experiments/executions/class_B/B1/S12/2026-07-06_161520_all16_3stat_official_baseline
  - **segment-ablation**: Segment 독립변수 ablation(나머지 A 고정, 당시 A5=4센서/MSE/4-stat/19-dim). S1=Full/Exclude_exit, S2=Entry/Steady/Entry_Steady(idx_start 오염 이슈 폐기 후 실행). 5-segment 결론: Full ≈ Entry_Steady ≈ Exclude_exit(거의 동일) > Steady > Entry. 즉 전체 절삭구간을 쓰는 게 최선이고 noload/exit 제거(=Entry_Steady)는 무손실이나 그 이상 이득 없음; Steady/Entry 단독 격리는 손해. 6-way sanity(FeatLSTM/Full 0.095934). B2 완결. exec: experiments/executions/B2/S1/2026-06-23_173526_*, .../S2/2026-06-23_175357_*
  - **shuffled-ablation**: 2026-06-23 정책준수 재실행(당시 A5=mask=45/4센서, MSE, 4-stat/19-dim). ordered GRU 0.103496은 B1_S1 FeatGRU와 정확히 일치(sanity OK). 산출물: ordered/shuffled per-run predictions.csv + case별 vb_trajectories. exec dir를 B2/S1→B4/S1로 분리(실제 B2 충돌 방지). exec: experiments/executions/B4/S1/2026-06-23_121057_* **S3(2026-07-07, 3-stat 보완실험)**: A5 전환(4-stat→3-stat_nomean) 후 Feat축 3모델만 재실행(shuffle 로직·C7R8·5-seed 등은 S2와 동일, A5만 변경). FeatGRU 0.096631→0.161006(+66.6%), FeatLSTM 0.093037→0.151926(+63.3%), FeatTCN 0.108679→0.130065(+19.7%) — ordered 값이 B1_S12와 정확히 일치(sanity), 3개 모델 전부 shuffled>ordered 유지, 효과폭은 S2(4-stat) 대비 오히려 커짐. Repr축은 A5 무관이라 재실행 없이 S2 값 유효. exec: experiments/executions/class_B/B4/S3/2026-07-07_111856_shuffled_ablation_3stat
  - **full-pool-gating**: I class(2026-07-01, 사용자 요청) — CarryForward 제외 16개 모델(각 all-time best 구성)을 prior-KL GatingNet(prior_i=softmax(-RMSE_i/τ), λ_KL=1.0)으로 결합. τ 5-arm 탐색 — **τ=0.007 RMSE=0.080965(best, 전체 공식 신기록)**, I11(0.083059) 대비 개선이나 성공기준(Δ<-0.003) 근소 미달. flat(τ=0.05)이 최악 — prior가 flat할수록 gate 과적합 여지 커짐. S2: τ 미세탐색(0.006~0.009)해도 0.007이 그대로 최적, τ 튜닝만으론 한계 확정 — case5/11/13 악화는 gate가 FeatLSTM+FeatGRU 블렌드에 83~85% 집중하는데 이 블렌드가 case-국소적으로는 단일 최고 모델보다 나쁜 구조적 한계(λ_KL anchoring이 case별 재조정 억제). exec: class_I/I16/S1~S2/2026-07-01_*. **S3(2026-07-07, 비공식)**: 같은 날 I1_S10에서 FeatLSTM/FeatGRU가 absmax-only+noise-aug(α=0.10)로 0.081749/0.082079까지 개선된 것을 이 pool에 그대로 넣고, **GatingNet 재학습·KL 없이 정적 prior 가중치만** 적용 — τ=0.007→0.080014(원 I16_S1보다 이미 낮음, 학습 없이), **τ=0.01→0.079096(NASA 0.080mm 명목상 첫 돌파)**. 비가중 단순평균(교체 pool)은 0.088419로 훨씬 나쁨. **caveat**: absmax·α·τ 3개 축 전부 같은 LOCV-15로 탐색+보고 — **트랙 종결(2026-07-07, nested-CV 비용 대비 실익 작음)**, 전체 공식 best는 그대로 I16_S1+I20(0.080786). exec: class_I/I16/S3/2026-07-07_101020_static_weighted_improved_base **S4(2026-07-07, 3-stat 보완실험, 사용자 지정 순서[B4,I5,I16])**: pool을 3-stat_nomean+C7R8로 갱신 — FeatLSTM/FeatGRU를 B1_S12(0.093037/0.096631)로, 10개 ML/DL-Tab 모델을 I5_S2(원 pool과 동일 arm)로 교체. FeatTCN/ReprGRU/ReprLSTM/WDCNN은 root(I8 HPO/I3 pretext)가 이번 순서에 없어 미교체(명시적 scope 제한). **결과**: τ=0.05(flat) 최선 RMSE=0.093046 — S1(0.080965)보다 크게 악화, 심지어 단일 FeatLSTM(0.093037)보다도 사실상 무이득. **원인은 3-stat이 아니라 I14/I15(MonoReg/IMMD 강화, 0.084666/0.085404)를 plain B1_S12(0.093037/0.096631)로 낮춘 것** — 두 모델 저하폭(+0.008~0.011)이 ML모델 3-stat 갱신폭(±1~3%p)을 압도. I16의 '진짜' 3-stat 공식판은 I14/I15 재실행 이후에나 확정 가능 — 그 전까지 I16 공식 best는 S1(0.080965, pre-A5-change) 유지. exec: class_I/I16/S4/2026-07-07_115502_full_pool_gating_3stat
  - **idswe-ensemble**: 2026-06-23 정책준수 재실행(구 B6→B5 renumber, slug 불변). 전 base 모델 AC+vT+vS+aS(mask=45)·MSE·당시 4-stat/19-dim 통일(own-best subset 폐지). base FeatLSTM 0.095934· FeatGRU 0.103496는 B1_S1/B4/E1과 정확히 일치(5-way sanity OK). 적응 게이팅 E2는 E0 mean 대비 근소 우위(-0.0009)이나 static E1에 못 미침 — 게이팅 이득은 미미. 산출물: per-run predictions.csv(base5+E0~E3) + case별 trajectory_id_swe. exec(S1): experiments/executions/B5/S1/2026-06-23_150438_* S2(gating meta-learner, run_B5_S2_gating_meta_learner.py): 학습형 게이트(run별 softmax 가중). meta 0.094747 — best single(FeatLSTM 0.0959)은 이기나 E0 mean 0.0926·static E1 0.0909엔 못 미침(분산↑). 학습 게이팅도 단순결합 못 넘음(중립). 가중치 per-VB 기록(predictions.csv w_* + weight_stacked_area). 평균가중 FeatLSTM 0.30/XGB 0.30/SVR 0.20/GRU 0.12/RF 0.07. exec(S2): .../B5/S2/2026-06-23_162246_* S4(E1 weight sensitivity, 2026-06-24, run_B5_S4_e1_weight_sensitivity.py): E1 w_seq 0.9→0.1 탐색(post-hoc, B5_S1 seed-avg predictions 재사용). best=w=0.6 RMSE 0.090124(Δ=-0.0006 vs 현재 0.7). w∈[0.5,0.7] flat plateau(차<0.001) — sensitivity 낮음, 현재 0.7 유지 무방. seq 과다(w>0.7)가 더 위험. E2 id_swe(0.091620)는 best static(0.090124)보다 열위 — disagreement 신호 한계. exec: .../B5/S4/2026-06-24_142823_* S5(GatingNet+FeatLSTM KL prior, 2026-06-24, run_B5_S5_gating_with_lstm_prior.py): Loss=MSE+λ_kl·KL(w‖prior), prior FeatLSTM=0.5. arm 4종(bias_init/kl_0.01/ kl_0.1/kl_1.0). best=kl_1.0 RMSE 0.088492±0.001(B5 신기록, Δ=-0.0022 vs E1_static). bias_init은 S2보다 악화(학습 중 prior 이탈). λ↑→prior 근방 유지→ 성능↑. base cache: .../B5/.cache/base_pred_cache.pkl(재사용 가능). exec: .../B5/S5/2026-06-24_165347_*
  - **feature-component-ablation**: I class — A3~A7(센서/segment/차원/meta) 탐색 허용(A1·A2·A8·MSE 고정). S3/S4/S6에서 mean 제거 효과를 확인했고, **2026-07-06 사용자 결정으로 B-class 공식 A5를 Delta+Meta 15-dim(4센서×3stat[rms,std,absmax]+meta3)으로 전환**. S6 4모델 scope에서 FeatLSTM Delta+Meta 3stat=0.093037, FeatGRU Raw+Delta+Meta 3stat=0.096094, RandomForest Raw+Delta+Meta 3stat=0.119409. XGBoost만 4-stat을 근소 선호. **같은 날 B1_S12(16모델 통합 재실행)로 확정 완료** — FeatLSTM 0.093037이 16모델 전체에서도 그대로 best-of-16(feat-model-comparison §S12 참조). 기존 B1_S7/B1_S10 4-stat/19-dim 통합 수치는 pre-A5-change reference로 보존. exec: experiments/executions/class_I/I1/S6/2026-07-06_140551_feature_component_3stat
    **S7~S10(2026-07-07, 비공식 진단, selection bias caveat 적용)**: "1개 stat만 남기면?"으로 더 밀어붙임. S7(mean/rms/std/absmax 중 1개, 4센서 7-dim, FeatLSTM+XGBoost) — FeatLSTM absmax-only 0.086069(공식 대비 -7.5%), XGBoost는 rms-only가 최선(absmax-only는 오히려 +18.1% 악화). S8(FeatGRU/FeatTCN 확장) — **sequence 모델 3종(LSTM/GRU/TCN) 전부** absmax-only 개선(0.086069/0.087448/0.101161), XGBoost만 예외 — 단 3개 모델이 같은 15-case fold 공유라 fold 특이성 배제 못함. S9(AC-only, absmax vs moving-absmax 7-window평균, 5모델) — AC 하나로 줄이면 FeatLSTM/FeatGRU/XGBoost/RandomForest 전부 악화(vT/vS/aS가 보완정보 제공 중이었다는 반증), FeatTCN만 예외적 개선(0.096466, 신규 최저). moving-absmax는 거의 항상 plain absmax보다 나쁨. S10(absmax-only+I4식 noise augmentation, FeatLSTM/FeatGRU) — **α=0.10에서 FeatLSTM 0.081749/FeatGRU 0.082079**, NASA 0.080mm gap<0.002, 프로젝트 전체 단일모델 최저치. **caveat**: absmax·센서개수·α 선택 전부 같은 LOCV-15로 탐색+보고 — I17(폐기)과 같은 구조의 위험. **트랙 종결(2026-07-07 사용자 결정)**: nested-CV 재검증은 비용 대비 실익이 작아 진행하지 않음 — 공식 A5는 3-stat_nomean 유지, 대신 이 선택의 신호처리적 타당성(mean=rms와 중복이라 제거, rms=에너지·std=변동성·absmax=순간피크로 비-중복)을 논문에 서술(`docs/ICTC2026_methods_and_results.md` §13.1a). absmax-only 수치는 Future Work 각주로만 인용. exec: class_I/I1/S7~S10/2026-07-07_*
  - **delta-representation-ablation**: I class(신규, 2026-06-23) — delta 정의 2×2 ablation(#1 rel, #2 robust=초기 2-run median). 모델 FeatGRU/LSTM(5-seed)+XGBoost(1-seed), 당시 A5=4센서/MSE/4-stat/19-dim 고정. 결과(negative/진단): rel·robust 모두 aggregate RMSE 악화(0.091 벽 못 넘음). 그러나 E4 가설 확인 — robust/rel delta가 Case 12 baseline 편이를 sequence에서 극적 개선 (FeatLSTM Case12 0.155→0.082, FeatGRU 0.160→0.110). 정상 case는 손해 → net 악화. 전역 delta 재정의는 무딘 도구; case-adaptive(병적 case만 robust-ref) 후속 여지. XGBoost는 절대 delta가 더 적합(rel에서 Case12 0.083→0.232 악화). exec: experiments/executions/I2/S1/2026-06-23_171620_*
  - **ensemble-composition-ablation**: Notion 미등록(ledger-only, 등록은 사용자 승인 필요). B5(ID-SWE)·I16(GatingNet)은 전부 "가중치를 어떻게 줄까"만 다뤘지 "sequence 모델이 pool에 있어야 하는가" 자체는 격리한 적이 없었음 — 사용자 질문에 답하려고 B1_S12의 이미 계산된 16모델 held-out 예측(재학습 없음, LOCV 무결성 유지)을 post-hoc 재조합. S1(2026-07-07, quick-check): B5/B6_S1 E0 방식(모델별 seed-평균 후 pool 내 단순평균)으로 3-way 비교 — Run-independent-only(10모델: Ridge/RF/XGB/SVR/FeatureMLP/BNN/GPR/ElasticNet/Lasso/PLSR) RMSE=0.112035(R²=0.676), Sequence-only(6모델: FeatGRU/FeatLSTM/FeatTCN/ReprGRU/ReprLSTM/WDCNN) RMSE=0.091789(R²=0.580), 전체 16모델 RMSE=0.094962(R²=0.726), 단일 최고 FeatLSTM(seed-avg)=0.092703. **핵심**: run-independent만 평균내면 단일 FeatLSTM보다도 나쁘고, sequence-only 평균이 16개 전부 평균보다도 좋음(약한 모델이 섞이면 희석) — 가장 단순한 결합방식에서도 run-level sequential 정보의 기여가 재확인됨. R²는 반대 방향(run-independent-only가 더 높음)이라 case-level(특히 고마모)에서 실패모드가 다른 것으로 추정 — 아래 S4로 확인 예정. **계획(미착수)**: S2 leave-one-model-out 분해(sequence/run-independent 각각 하나씩 빼며 기여도 분리), S3 run-independent-only pool에 I16 GatingNet(weighted) 적용해 격차가 결합방식 문제인지 pool 정보량 문제인지 판별, S4 case별 분해(Case1·고마모 case 위주). exec: experiments/eda/ensemble_composition_ablation/2026-07-07_095711
  - **learned-repr-tcn-gru**: **[2026-07-08 재분류] I-class(I3)→E-class(E4)** — pretext 표현학습(self-supervised representation learning)은 성능 개선 시도가 아니라 hand-crafted vs 학습된 표현이라는 별개 연구 축이라 판단(사용자 결정). 아래는 원 실행 당시(신규, 2026-06-24) 기록 — run 표현을 hand-crafted Delta+Meta 대신 TCN이 raw 신호에서 학습(ReprGRU). FeatGRU(B1 DeltaMetaRNN)와 GRU/head·sequencing 동일, 입력 표현만 교체해 "학습 vs 수작업 표현"을 단일변수 격리. A1·A2·A8·MSE 고정, I class 권한으로 A5(표현차원) 변동. 입력=Full run 신호(=B1 segment=Full, A7), 4센서 AC+vT+vS+aS(A3). 지표 RMSE+R²+MAE(2026-06-24부터 공통, scripts/_artifacts.py locv_metrics_from_predictions). S1: from-scratch. ReprGRU(latent⊕meta)·ReprGRU_pure·ReprLSTM. S2~S5: 2-stage = self-supervised pretext로 TCN encoder 사전학습→ReprGRU finetune. 단일변수=encoder init(arm scratch vs pretrained, 동일 finetune). LOCV-safe=fold별 train신호만 inductive(라벨 미사용). scratch arm이 S1 ReprGRU와 일치(격리 sanity). pretext: S2 coarse-future forecasting(미래 윈도 평균), S3 feature-distillation (latent→수작업 16-stat), S4 run-progression(latent→t/T), S5 run-rank(case 내 pairwise 로지스틱 서열). S3~S5는 --only-pretrained로 실행(scratch는 S2서 확정). 모델: milling_experiment_framework/models/dl/{tcn_encoder(+TCNForecaster), repr_gru_regressor,repr_pretext}.py. 공유 runner scripts/_repr_pretext_runner.py. 단위검증 tests/test_{tcn_encoder,repr_gru,tcn_forecast,repr_pretext,artifacts_metrics}.py (35 passed). S6(2026-06-24): S2 forecast-pretrain을 LSTM cell로 재실험(ReprLSTM). runner에 cell 파라미터 추가, build_model(cell)·thin 스크립트만. 결과: scratch 0.126768(R²-0.29, S1 ReprLSTM 재현)→pretrained 0.105428(R²0.70), Δ=-0.0213. **forecast-pretrain 이점이 cell 무관하게 ~0.02 견고**(GRU Δ-0.0249 ≈ LSTM Δ-0.0213) → 일반 성질 확인. 단 학습표현 에선 GRU>LSTM(pretrained 0.099<0.105)이라 best는 ReprGRU 유지(B1 hand-crafted에선 반대로 FeatLSTM>FeatGRU). exec: I3/S6/2026-06-24_*.
  - **seq-length-sensitivity**: S1(2026-06-23): 당시 A5=mask=45/4센서, MSE, 4-stat/19-dim. N=all 0.103496은 B1_S1 FeatGRU·B4 ordered와 정확히 일치(3-way sanity). **단 S1은 'case 꼬리 truncation'이라 N이 작을수록 평가 대상도 case 말기(고마모) run으로 줄어드는 subset 교란**이 있어 "N=1 0.278"의 큰 값은 난이도 교란 포함. S2(2026-06-25)가 이를 교정. S2 = causal sliding-window sensitivity(FeatGRU+FeatLSTM): run T를 직전 N개(현재 포함) 윈도우 [T-N+1..T]로 예측, **평가는 전 observed run 고정**(163 run, subset 교란 제거). 결과는 **비단조·대체로 평탄**: FeatGRU N=1 0.1320→N=2 0.1280→N=3 0.1368→N=5 0.1544(스파이크, R²<0)→N=10 0.1276→N=all 0.1251; FeatLSTM N=1 0.1264→N=5 0.1492→**N=10 0.1086(best)**→ N=all 0.1106. **교훈**: 평가셋을 고정하면 "이력 길수록 단조 개선"은 성립 안 함(S1 결론은 교란 효과). 또 windowed last-step-readout는 B1 seq2seq(전 위치 loss, FeatLSTM 0.0959)보다 ~0.01-0.02 열위 — 학습 신호 차이. N=5 동반 스파이크는 두 모델 공통(설정 불안정). 산출물: 모델×N별 per-run predictions.csv + vb_trajectories + causal_window_trend. exec: S1 experiments/executions/E1/S1/2026-06-23_122740_*, S2 experiments/executions/E1/S2/2026-06-25_151426_causal_window_sensitivity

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
| `feat-model-comparison` | B1 | active | `scripts/run_B1_S3_extended_models.py` |
| `feat-model-comparison` | B1 | active | `scripts/run_B1_S4_signal_models.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S1_feature_component_ablation.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S2_feature_component_all_sensors_lstm.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S3_stat_ablation_nomean.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S7_single_stat_ablation.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S8_absmax_only_featgru_feattcn.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S9_ac_only_absmax_vs_moving.py` |
| `feature-component-ablation` | I1 | active | `scripts/run_I1_S10_absmax_noise_aug.py` |
| `feature-noise-aug-all-b1` | I5 | active | `scripts/run_I5_S1_noise_aug_all_b1.py` |
| `feature-noise-aug-all-b1` | I5 | active | `scripts/run_I5_S2_noise_aug_all_b1_3stat.py` |
| `full-pool-gating` | I16 | active | `scripts/_i16_pool_cache.py` |
| `full-pool-gating` | I16 | active | `scripts/run_I16_S1_full_pool_gating.py` |
| `full-pool-gating` | I16 | active | `scripts/run_I16_S2_finetau_and_diagnosis.py` |
| `full-pool-gating` | I16 | active | `scripts/run_I16_S3_static_weighted_improved_base.py` |
| `full-pool-gating` | I16 | active | `scripts/_i16_pool_cache_3stat.py` |
| `full-pool-gating` | I16 | active | `scripts/run_I16_S4_full_pool_gating_3stat.py` |
| `full-pool-gating` | I16 | active | `scripts/_i16_pool_cache_3stat_v2.py` |
| `full-pool-gating` | I16 | active | `scripts/run_I16_S5_full_pool_gating_3stat_v2.py` |
| `monoreg-run-order` | I14 | active | `scripts/_i14_monoreg_runner.py` |
| `monoreg-run-order` | I14 | active | `scripts/run_I14_S1_monoreg_featlstm.py` |
| `monoreg-run-order` | I14 | active | `scripts/run_I14_S2_monoreg_featgru.py` |
| `monoreg-run-order` | I14 | active | `scripts/run_I14_S3_monoreg_featgru_case1_included.py` |
| `monoreg-run-order` | I14 | active | `scripts/_i14_monoreg_runner_3stat.py` |
| `monoreg-run-order` | I14 | active | `scripts/run_I14_S4_monoreg_3models_3stat.py` |
| `immd-monoreg-combined` | I15 | active | `scripts/_i15_immd_monoreg_runner.py` |
| `immd-monoreg-combined` | I15 | active | `scripts/run_I15_S1_immd_monoreg_featlstm.py` |
| `immd-monoreg-combined` | I15 | active | `scripts/run_I15_S2_immd_monoreg_featgru.py` |
| `immd-monoreg-combined` | I15 | active | `scripts/run_I15_S3_immd_monoreg_featlstm_honest.py` |
| `immd-monoreg-combined` | I15 | active | `scripts/run_I15_S4_immd_monoreg_featgru_honest.py` |
| `immd-monoreg-combined` | I15 | active | `scripts/_i15_immd_monoreg_runner_3stat.py` |
| `immd-monoreg-combined` | I15 | active | `scripts/run_I15_S5_immd_monoreg_3models_3stat.py` |
| `ensemble-composition-ablation` | (미등록) | active | `scripts/run_ensemble_composition_ablation.py` |
| `idswe-ensemble` | B5 | active | `scripts/run_B6_S1_inverse_disagreement_sequence_weighted_ensemble.py` |
| `idswe-ensemble` | B5 | active | `scripts/run_B5_S2_gating_meta_learner.py` |
| `idswe-ensemble` | B5 | active | `scripts/run_B5_S4_e1_weight_sensitivity.py` |
| `idswe-ensemble` | B5 | active | `scripts/run_B5_precompute_base_cache.py` |
| `idswe-ensemble` | B5 | active | `scripts/run_B5_S5_gating_with_lstm_prior.py` |
| `learned-repr-tcn-gru` | E4 (구 I3) | active | `scripts/run_I3_S1_repr_gru_tcn.py` |
| `learned-repr-tcn-gru` | E4 (구 I3) | active | `scripts/run_I3_S2_repr_gru_forecast_pretrain.py` |
| `learned-repr-tcn-gru` | E4 (구 I3) | active | `scripts/run_I3_S3_repr_gru_feat_distill.py` |
| `learned-repr-tcn-gru` | E4 (구 I3) | active | `scripts/run_I3_S4_repr_gru_run_progression.py` |
| `learned-repr-tcn-gru` | E4 (구 I3) | active | `scripts/run_I3_S5_repr_gru_run_rank.py` |
| `learned-repr-tcn-gru` | E4 (구 I3) | active | `scripts/run_I3_S6_repr_lstm_forecast_pretrain.py` |
| `segment-ablation` | B2 | active | `scripts/run_B2_S1_segment_ablation.py` |
| `segment-ablation` | B2 | active | `scripts/run_B2_S2_segment_ablation_remaining.py` |
| `seq-length-sensitivity` | E1 | active | `scripts/run_E1_S1_sequence_length_sensitivity.py` |
| `seq-length-sensitivity` | E1 | active | `scripts/run_E1_S2_causal_window_sensitivity.py` |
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
