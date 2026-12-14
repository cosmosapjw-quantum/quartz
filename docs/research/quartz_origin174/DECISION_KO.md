# QUARTZ Origin174 — 4-영역 독립 판정서 (`DECISION_KO.md`, Pre-Audit RC)

> **주의 (Epistemic Discipline)**: 이 문서는 `attempt-5/C10` 불변 릴리스 후보(RC) 봉인 시점의 증거 요약입니다. 최종 `RELEASED` 판정은 `A01`(독립 반증 감사), `A02`(무신뢰 원시 검증 및 독립 복원), `P01`(공식 태그/릴리스 게시), `P02`(신규 디렉터리 원격 다운로드·실행·롤백 확인)가 모두 통과된 뒤 외부 증거 브랜치(`evidence/quartz-origin174-production`)의 `released.json`에만 기록됩니다.

## 1. Origin173 독립 감사 결함 6건 해결 대조

| ID | 결함 요약 | Origin173 실측 재현 (`N00`) | Origin174 해결 및 검증 증거 (`attempt-3` 코드/데이터 + `attempt-4/5` 문서 교정) | 상태 |
|---|---|---|---|---|
| `[P0-01]` | JSON 콜론 앞 공백 시 초기 보드 조용히 대체 | `probe_server.py` 20/20 불법 칸 `0` 반환 | `C02` 단일 패스 `serde_json` + 9레인 타입/중복/범위/종국/Renju+fair 검증 (`40/40 PASS`) | **RESOLVED** |
| `[P0-02]` | `--server`와 `--coevol166` 검색 경로 괴리 | 아레나/서버 분기 불일치 | `C03/C04` 공통 `run_coevol_search_ex` 연결, `VirtualClock174` `117/117` bit-identical (`max_err=0.0`), `require_evaluator` silent fallback 차단 | **RESOLVED** |
| `[P1-01]` | 아레나 미종료(검열) 392판 / Go9 224/224 미종료 | `W/D/L/C = 1265/254/649/392`, Go9 0종국 | `C08` 전체 이력 보존 종국 도달 (`2,557/2,560` 실제 종국, `0`개 zero-terminal 레인, 잔여 3판은 600-ply `cap`으로 엄격 분리) | **RESOLVED** |
| `[P1-02]` | Gen0 포함 훈련-평가 7건 중복 및 `spread` 열세 은폐 | `3773 -> 3766` (7건 중복), `mean < matched_mean < spread` | `C05/C07` 전 세대 게임합법 대칭 격리(누수 `0`건), `spread` 열세 보존 및 `mean` 헤드 주력 모델 채택 | **RESOLVED** |
| `[P1-03]` | Berger IUT 단순 0.05 대입 및 5회 상한 착시 | 가정·오류율 미분리 | `R08/C08` 결정론 규격 vs 표본 통계 분리, 순차 Hoeffding $\alpha_k = 0.05 / (k(k+1))$ (`k=3, \alpha_3=0.05/12=0.004167`) 및 다중시도 $k$ 비초기화 적용 | **RESOLVED** |
| `[P1-04]` | Origin173 `DAG.md`와 `R02–R08` 커밋 불일치 | `R02–R08` 라벨 어긋남 | `R01/C10` 원기록 보존 + Git 검증 교정 대응표(`DAG_PROVENANCE_173_174.md`) 작성 | **RESOLVED** |

## 2. 4-영역 독립 판정 (서로 전이 금지)

### 영역 A — 제품 계약 및 운영 안정성 (`Product Contract`): **PASS (Pre-Audit RC)**
- 단일 불변 바이너리 SHA-256: `d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b` (`G_PROD_03` 2× clean `git archive` bit-identical 일치, `-C target-cpu=native` 없음, AVX2/FMA 런타임 디스패치 `PlasticCTM 1.065 us/tick`).
- 동결 51/51 조항(`G_PROD_01..08`, spec SHA-256 `88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c`) 전원 PASS + Origin174 확장 7항목 전원 PASS.
- `G_PROD_04` 직렬 GPU 8ms 서버 (`197` 쿼리): `max_lane_search_p95_ms = 7.807 ms <= 8.00 ms` (`max_lane_e2e_p95_ms = 8.388 ms`), `gt12 = 0`, `block0 = 0`, `VRAM = 1152.0 MiB`.
- `G_PROD_05` 서버 안정성: 1,200 쿼리 `TT_peak = 31.968 MiB <= 32 MiB`, `RSS drift = 4.07 MiB`, `4 MiB cap_evicts = 20,952`, `QUARTZ163_TT_REUSE=0` 롤백 `peak_bytes = 0`, 60건 legacy V5eb 일치 (`0` 불일치).
- `G_PROD_07` 규칙·오라클 검증: OpenSpiel Othello6/8 1,000판 `0` 불일치, 8개 외부 엔진 152 프로브 `0` 불법수, Rapfi 305-board Renju `0` 불일치, 적대적 규칙·Elo 감사 pytest `14 passed, 0 skipped`.
- `G_PROD_08` 회귀: Rust release `933/0`, Foundry `974/0`, `probe_server` `40/0`, `pytest_origin174` `23/0`, `pytest tests/` `992/0`, `verify173` `222/0`, skeleton zip/patch 무변경.

### 영역 B — 기력 우위 (`Strength Superiority`): **부분 확증 (Suites 1–3 Hoeffding 확증 / Suites 4–6 게이트 통과·Hoeffding 유보)**
- `attempt-3` 2,560판 실제 `--server` 쌍대국 (`2,557/2,560` 실제 종국, `0`개 레인 실패, weight-swap 음성 시험 기각 확인):
  - `CKPT_COMBO171` 4-컨트롤러 BT-MLE (동일 체크포인트 SHA의 기존 `budget_alloc*` 1,728판 포함 2,880판 코호트): **`+109.12 Elo` (95% CI `[+85.73, +132.50]`)**
  - 순수 `attempt-3` 단독 직접 3-컨트롤러 BT-MLE (과거 에지 0판): **`+102.20 Elo` (95% CI `[+72.62, +131.79]`)**

| Suite | 판수 | W/D/L/C | Manski `[L, U]` | Cluster Boot95 `L` | Hoeffding `lo_L` ($k=3$) | Hoeffding 판정 | 레인 실패 |
|---|---:|---|---|---|---|---|---:|
| `suite1_wide169_prod_vs_fixed` | 288 | 184/38/63/3 | `[0.6931, 0.7065]` | `[0.6507, 0.7366]` | `0.5483` | `SUPERIORITY_ESTABLISHED` | 0 |
| `suite2_combo171_prod_vs_fixed` | 576 | 332/77/167/0 | `[0.6239, 0.6239]` | `[0.5904, 0.6568]` | `0.5215` | `SUPERIORITY_ESTABLISHED` | 0 |
| `suite3_combo171_prod_vs_alloc` | 576 | 344/80/152/0 | `[0.6490, 0.6490]` | `[0.6189, 0.6786]` | `0.5466` | `SUPERIORITY_ESTABLISHED` | 0 |
| `suite4_gen2_174_prod_vs_fixed` | 576 | 292/123/161/0 | `[0.5971, 0.5971]` | `[0.5647, 0.6295]` | `0.4947` | `INCONCLUSIVE_HOEFFDING` | 0 |
| `suite5_rapfi_nnue_free_prod_vs_fixed` | 272 | 152/5/115/0 | `[0.5680, 0.5680]` | `[0.5294, 0.6066]` | `0.4261` | `INCONCLUSIVE_HOEFFDING` | 0 |
| `suite6_rapfi_nnue_fair_prod_vs_fixed` | 272 | 157/11/104/0 | `[0.5974, 0.5974]` | `[0.5625, 0.6342]` | `0.4555` | `INCONCLUSIVE_HOEFFDING` | 0 |

### 영역 C — 학습 인과효과 (`Training Causality`): **G_PROD_06B 비열화 충족 / 파일럿 인과 우위 미확증(혼재)**
- **Teacher-free(`I9=0`) 다세대 공진화 (`G_PROD_06B`) PASS**: 누수 `0`건 평가셋에서 `Gen0` (`MSE 0.7611`, `CE 2.3134`) 대비 `Gen2 mean` (`MSE 0.6097`, `CE 2.0033`), `matched_mean` (`0.6175` / `2.0023`), `spread` (`0.6346` / `1.9879`) 모두 7개 패밀리 활성 비열화 및 슬롯 순열 불변(`<= 2.38e-7`) 확인.
- **36-fit 동일 예산 인과 대조 (`C07`)**: `panel1`과 `panel2` 간 분산으로 `mean` 헤드 $\Delta_{\text{train}}\text{ MSE} = +0.0335$ (`+0.0803`, `-0.0132`), `spread` $+0.0509$, `matched_mean` $-0.0095$. $M=2$ 독립 생성 패널에서는 고정 MCTS 대비 Quartz 자기대국 데이터의 인과적 훈련 우위를 과장하지 않고 파일럿 효과 크기로만 보고함.

### 영역 D — 수학적 보증 (`Mathematical Guarantees`): **가정 명시하 국소 검증**
- `VirtualClock174` 결정론 하에서 `--server`와 `--coevol166`의 블록 귀납 동등성(`117/117` bit-identical) 및 **Full-Frontier Saturation Principle (`L <= 11`)** 경계 조건이 수치·회귀 시험으로 검증됨.
- 실시간 OS 스케줄링 지터, 36-fit 인과 일반화, Suites 4–6의 최악경우 Hoeffding 하한(`lo_L > 0.50`)은 전역 수학 정리가 아니며 명시적 한계로 분리함.
