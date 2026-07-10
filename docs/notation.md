# ICTC 2026 — Notation

논문/코드/Notion 간 표기 통일을 위한 단일 출처의 로컬 미러.
**권위 있는 원본은 Notion Knowledge Base → Notation 섹션**
(https://app.notion.com/p/3523fe1c1eaf80c2ad1df61e5d6a0dbe).
Notion → 로컬 단방향 동기화. 두 곳을 같은 세션에서 함께 갱신한다.
새 기호/모델명을 도입하기 전에 항상 이 표부터 확인할 것.

---

## A. 가설 수준 카테고리

| 채택 표기 | 정의 | 포함 모델 | 폐기할 변형 |
|---|---|---|---|
| **Run-level Sequential Approach** (축약: Sequential Approach / Sequence model / **RS**) | run 이력을 시퀀스(GRU/LSTM/TCN)로 처리 | FeatGRU, FeatLSTM, FeatTCN, ReprGRU, ReprLSTM, WDCNN_GRU | "Feature-GRU" 단일모델로 가설 서술 |
| **Run-independent Approach** (축약: Independent Approach / Independent model / **RI**) | 단일 run feature/representation만 사용 | XGBoost, RandomForest, SVR, GPR, ElasticNet, Lasso, Ridge, PLSR, FeatureMLP, BNN, WDCNN_indep | "XGBoost/RF"로 가설 서술 |

> 표현 방식(hand-crafted `Feat*` vs 학습된 representation `Repr*`/`WDCNN*`)은 **2차 축**이며 가설의 1차 분류가 아니다.
> WDCNN은 자체가 두 카테고리에 걸침(WDCNN_indep=independent, WDCNN_GRU=sequential).

## B. 모델 계열 이름

| 채택 표기 | 폐기할 변형 | 적용 위치 |
|---|---|---|
| `FeatGRU`, `FeatLSTM`, `FeatTCN` (하이픈 없음) | `Feature-GRU`, `Feature-LSTM` | Notion Outline(Introduction/Problem Definition/Archive), `docs/ICTC2026_research_context.md` — 수정 대상(5단계) |
| `ReprGRU`, `ReprLSTM`, `WDCNN_indep`/`WDCNN_GRU` | — (이미 일관) | 변경 없음 |

> **"Repr* 계열"**(집합 표기, 2026-07-08 등록) = `ReprGRU`+`ReprLSTM`+`ReprTCN`+`WDCNN` 4종
> 전체(raw-signal 학습 representation, A5 미준수 예외군). E4(learned-repr-tcn-gru)를
> 제외한 모든 CE에서 공식 비교/앙상블 pool 제외 대상 — `configs/common/
> nasa_control_variables.yaml` a5_feature_dim.repr_pool_exclusion 참조.

## C. 하이퍼파라미터 기호

| 기호 | 의미 | 비고 |
|---|---|---|
| `τ` (bare) | **GatingNet prior temperature만**: `prior_i = softmax(-RMSE_i/τ)` | 다른 용도로 bare τ 사용 금지 |
| `τ_d` | MonoReg pairwise 거리가중 감쇠상수 | 항상 subscript 필수 |
| `T_DWA` (구 `dwa_tau`에서 개명) | DWA loss-weighting 온도 | Liu 2019 관례상 `T` 사용, τ 계열에서 완전 분리 |
| `α_aug` | Noise augmentation std 배율 | 구 코드 `alpha` → 논문 표기는 subscript 필수 |
| `α_flat(t)`, `α_flat^max` | Run-position weight flattening 강도 | 구 코드 `alpha`/`alpha_max`와 대응 |
| `λ_KL`, `λ_src`, `λ_mono`, `λ_immd` | 이미 코드·ledger 전반 일관 사용 | 변경 없음, 캐노니컬로 확정만 |
| `ε` (margin) | MonoReg ranking margin | 충돌 없음, 확정만 |

## D. Case 표기

| 채택 표기 | 용도 | 폐기할 변형 |
|---|---|---|
| `Case N` (대문자+공백) | 논문/Notion 본문 산문 | `case1`, `Case1`, `case 1` |
| `case_N` 또는 코드 변수 `case` | 코드/스크립트 내부 식별자 전용 | 산문에 code-style 노출 금지 |

## E. RMSE 한정어

- 최초 등장 시 전체 정의 1회 명시: "LOCO-CV-15 observed-VB-only RMSE (mm)" — Notion Outline Method Overview §5에 정의됨.
- 이후로는 그 정의를 참조하는 **`RMSE`만** 사용(매번 한정어 반복 금지).
- Case1 제외 변형은 `RMSE (Case1 제외)`처럼 괄호로 명시.

> **LOCV → LOCO-CV(2026-07-08 확정)**: 본 연구의 교차검증은 case 단위로 하나씩 제외하는
> **Leave-One-Case-Out Cross Validation**이므로 정식 축약은 `LOCO-CV`(예: `LOCO-CV-15`)다.
> 논문 신규 산문에서 최초 정의 시 "LOCO-CV(Leave-One-Case-Out Cross Validation)"로 전체
> 표기 후 이후 `LOCO-CV`만 사용할 것. 코드·ledger·기존 문서 전반에 이미 정착된 `LOCV`
> 표기는 소급 변경하지 않는다(Archive 예외 원칙과 동일, 영향 범위가 매우 넓어 별도 지시
> 없이는 일괄 치환하지 않음) — 신규 작성물에서만 `LOCO-CV`를 사용.

## F. 약어

| 채택 표기 | 정의 | 비고 |
|---|---|---|
| **CE** | Core Experiment (논문에 독립 절로 실리는 실험, ledger `core: true`) | 2026-07-08 확정, 목록은 `experiments/ledger.yaml` core:true 항목 참조 |
| **RS** | Run-level Sequential Approach (§A) | 2026-07-08 확정 |
| **RI** | Run-level Independent Approach (§A, 문서상 "Run-independent Approach"와 동일 개념) | 2026-07-08 확정 |
| **LOCO-CV** | Leave-One-Case-Out Cross Validation (본 연구의 "LOCV" 프로토콜 정식 명칭, §E) | 2026-07-08 확정, 기존 `LOCV` 표기는 소급 변경 안 함 |

---

## 변경 이력

- 2026-07-02: 최초 작성. Notion Agent/CODEX Agent/Claude-code Agent 간 표기 드리프트 감사 후 캐노니컬 표 확정(A~E).
- 2026-07-08: F(약어) 섹션 추가 — CE(Core Experiment) 등록.
- 2026-07-08: RS(Run-level Sequential Approach)/RI(Run-level Independent Approach) 약어 등록(§A, §F).
- 2026-07-08: LOCV→LOCO-CV(Leave-One-Case-Out Cross Validation) 정식 축약 확정(§E, §F). 기존
  코드/문서의 `LOCV` 표기는 소급 변경하지 않음 — 신규 작성물부터 적용.
- 2026-07-08: B에 "Repr* 계열"(ReprGRU/ReprLSTM/ReprTCN/WDCNN) 집합 표기 등록 — E4 제외
  전 CE 공식 pool에서 제외 확정.
