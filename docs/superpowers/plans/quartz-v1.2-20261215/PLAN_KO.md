# QUARTZ v1.2 · 로컬 연구에서 검증된 정식 배포까지

2026-12-15 KST · 계획 버전 1 · 작성 시점에는 모든 실행 노드가 미착수다. 이 문서와 DAG.json은 같은 계획을 표현한다. 진행 상태는 별도의 증거 브랜치에서 관리한다.

**목적** 9개 게임에서 계산 비용을 절감하고, 동일 evaluator를 사용하는 MCTS가 실제 시간 제약 안에서 내리는 결정과 self-play 학습에 미치는 영향을 확인한다. 첫 커밋 15f3a1986a00d548d3da56dab8233b336e931aee의 README가 정의한 Q-value Uncertainty–Adaptive Root-risk Tree search, Zero-tunable을 기준으로 한다. 수학적 controller가 선택·예산·종료를 결정한다. CPU PlasticCTM은 관측·피드백을 제공한다. 공통 GPU 모델과 별개로 둘 수 있고 teacher-student 증류는 사용하지 않는다. 게임별 Optuna·수동 임계치 표를 만들지 않는다.

## 시작할 때 읽을 것

| 역할 | 고정값 |
|---|---|
| 기준 배포 | v1.1.0 · d62739947d4f12ec414b863e4608133bcf973ce9 |
| 배포 binary SHA-256 | e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819 |
| 로컬 연구 브랜치 | research/quartz-v1.2-opt-20261215 · a1fdf4e1ae14b0d5ca2b98494e234b5e427907a4 |
| C14R 구현 | 574ea5609386ee738832580b3cb0be3c6c4102de |
| C14R binary SHA-256 | c03737a43f5eedb11627f3f67da228f47ae1c22d80e14334ba08c25e5be98385 |
| Origin171 checkpoint | 724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8 |
| Origin174 Gen2 checkpoint | a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca |
| 배포 규격 | docs/production/PRODUCTION_GATES_SPEC.json · 88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c |

계획 브랜치의 부모는 공개 배포본이다. 연구 코드·원자료는 로컬에 둔다. 연구본에서 docs/production/v1.2.0/OPTIMIZATION_REPORT.md, tools/v12/README.md와 tools/release/gpu_ab_v12.py를 읽는다. 배포본에서 docs/production/v1.1.0/GATE_REPORT.md, CORRECTIONS.md와 evidence/를 읽는다. 두 브랜치의 같은 문서 경로가 서로 다르다. 원본 worktree에서 reset, clean, 강제 checkout을 하지 않는다.

로컬 최상위는 $HOME/quantum/research, 연구본은 quartz_v120_opt_20261215, 배포본은 quartz_v110_release_20261215, 기존 실행 폴더는 quartz_v110_release_20261215_run이다. 이 폴더의 v12/history.jsonl, v12/cands, v12/app/autosim, v12/bins, bins, assets/models, assets/observers, staging과 logs/quiet_rerun.log를 읽기 전용으로 취급한다. 대체한 chess 입력과 재생성한 2개 legacy trace를 staging/README.txt에서 확인하고 원본과 동일한 신뢰도로 집계하지 않는다. 경로는 설정 또는 CLI로 전달한다.

이전 독립 감사의 CPU 명령어 감소 약 53%, GPU 비교 572+569건 불일치 0, Gen2 최악 왕복 p95 9.561 ms는 재현 대상이다. 그때 추가한 방문확률·왕복 검사는 메모리상 실험이었다. 저장된 원래 GPU JSON에는 전체 요청별 원자료가 없다. v1.1.0의 G_PROD_04도 공개 당시 OPEN이었다. 기존 최적화의 C1–C14R과 아래 연구 단계 C01–C10은 별도 ID다.

## 배포 규격과 두 경로

배포 규격의 no_src_games_edits는 aa2e1332ad672907ab765244f3516be2a561b5a1의 src/games 트리를 동결한다. v1.1.0은 동일하다. 현재 연구본은 chess.rs, go.rs, gomoku15.rs를 변경했다.

1. **기본 S 경로**는 배포본에서 분기한다. 허용되는 공통 탐색 최적화를 이식하고 원래 규격을 유지한다. 작업 트리에 남은 파일까지 검사한다. 게임 특화 변경을 다른 폴더로 옮겨 규격을 우회하지 않는다. 목표 달성 시 이 경로로 정식 배포를 계속한다. C14R의 53% 개선을 S의 결과로 전용하지 않는다.
2. **전체 F 경로**는 별도 연구 비교군이다. 최적화 전체를 보존하고 차등 규칙 검사, 중첩 undo, 금수 exhaustive 검증, 외부 oracle, 모델 입력·출력 동등성을 수행한다. 사용자가 games 동결 범위 변경을 명시적으로 승인한 경우에만 기존 규격을 보존한 채 개정 규격과 기준 커밋을 별도 버전으로 선등록한다. 변경된 조건으로 새 확증 표본과 전체 gate를 다시 실행한다. 승인 대기로 S 연구를 중단하지 않는다.
3. **A와 B**는 두 경로 모두에 적용할 변경 분류다. A는 동일 계산 의미의 구현 변경이다. B는 reserve, 예산·중단·할당, 탐색량 또는 모델에 영향을 주는 변경이다. B-off에서 A와의 동등성을 검증하고 B-on의 효과를 직접 대국으로 판정한다. 이득이 없는 B는 제거한다.

## 실행 순서와 노드별 계약

각 행의 입력은 선행 산출물, 해당 scope에 고정한 코드·데이터와 아래 공통 계약이다. 산출물은 attempt별 노드 디렉터리에 기록한다. 독립 분기는 병렬 실행할 수 있으나 GPU 점유와 시간 측정은 직렬화한다. 표의 순서는 한 가지 유효한 위상 순서다.

~~~mermaid
flowchart TD
    N["N00 기준선"] --> R["R01–R10 이론 동결"]
    R --> C["C01–C05 검증기와 원자료"]
    C --> U["M01 비용 모델"]
    C --> V["M02 공통 최적화"]
    U --> M["M03 controller 연동"]
    V --> M
    M --> T["C06–C08 회귀·성능"]
    T --> G["G01 대국"]
    T --> H["G02 학습"]
    G --> A["C09–C10 감사·패키지"]
    H --> A
    A --> B["A01–A02 독립 복원"]
    B --> P["P01–P02 게시·다운로드 검증"]
~~~

| 노드 | 선행 | 목표와 수행 | 산출물 | 판정 및 검사 |
|---|---|---|---|---|
| N00 | - | **기준선 복원과 동기 점검** HEAD, 부모, tag, 도구·외장 장치와 활성 작업을 확인한다. 최초 README와 현재 controller의 연결을 코드까지 추적한다. | `inventory.json` | 소스·바이너리·모델별 SHA 대조, v1.1.0과 연구본 간 games diff 3개를 재현한다. 다르면 차이를 분류하고 별도 기준선을 잠근다. |
| R01 | N00 | **질문과 측정 계약** 구현 A와 정책 B, 서비스 부하 범위, 시간축, 주효과, 비교군, 예산, 중단·검정 규칙을 등록한다. | `contract.json` | 9 lane, 7 family, 두 모델, 직접 대국과 Fixed 비교의 분모를 고정하고 훈련·탐색·확증 데이터 ID 교집합을 제거한다. |
| R02 | R01 | **원전과 과거 실패 복원** 원 논문 및 Origin165–174, v1.1, opt C1–C14R의 가정·소비 함수·수치·철회 근거를 대응시킨다. | `lineage.jsonl` | 이력 전수 목록과 누락 ID를 대조한다. C14의 잘못된 승인을 유지한 채 철회 이벤트를 추가할 설계를 만든다. |
| R03 | R02 | **전제와 반례** 블록별 p95, 요청별 p95, risk budget, 동일 시간과 동일 작업량을 구분한다. 의존 표본·캐시·GPU 대기와 선택 편향을 모델링한다. | `assumptions.md` | 두 블록 반례와 느린 요청을 누락한 반례에서 기존 주장이 깨지는 이유를 식으로 보인다. |
| R04 | R03 | **후보 발산과 재조합** 과거 성공·실패에서 구성요소를 추출한다. 잔여 비용 분위수, 온라인 위험률, 정보가치, 공통 탐색 경로의 할당 비용을 각각 변형한다. | `candidates.jsonl` | 각 계보에 부모와 실패 모드, 새 요소, 예상 효과, 반증 실험을 기재한다. controller를 신경망이 대신하는 후보는 제외한다. |
| R05 | R04 | **구성적 유도** 정보 집합에 조건부인 비용 상계와 순차 위험 합산을 유도한다. 남은 시간 안에서 예상 root regret 감소량을 비교한다. | `derivation.md` | 단위·부호·종료 비용·첫 블록·0예산·관측 오차를 다룬다. 추정치와 증명에 필요한 가정을 분리한다. |
| R06 | R05 | **독립 수학 검증** 유도와 분리된 검산으로 긴 꼬리, 상태 전환, 부하 상관, 분포 이동, 적응적 중단의 반례를 찾는다. | `counterexamples.json` | 반례를 회귀 fixture로 변환한다. 반증된 보장은 철회하고 유효 범위를 재정의한다. |
| R07 | R06 | **판별 계산** 이전 latency110 raw와 생성한 반례에서 정적 reserve, 경험 분위수, 비용 상계의 달성률과 보존한 탐색량을 비교한다. | `pilot.json` | 블록별 원자료가 없으면 식별 불가를 표시하고 C05 수집 항목을 정한다. 미래 특징을 섞은 대조군을 검출한다. |
| R08 | R07 | **과학적 판정** 수학적 성립, 모의실험, 과거 기록, 실제 소비자 검증을 분리해 후보를 선택한다. | `claims.json` | 객관적 선택 근거와 반대 증거를 함께 기록한다. 효과가 불명확하면 가장 단순한 실험 대조군도 유지한다. |
| R09 | R08 | **수식과 구현 대응** 변수별 단위, Rust 자료형, 입력 시점, 누적 오차, fallback과 계측 지점을 연결한다. | `mapping.tsv` | 각 수식에 함수·입력·검사·실제 소비자·제거 실험이 모두 연결된다. |
| R10 | R09 | **이론 동결** 전제, 유도, 반례, 선택 정책, 독립 평가셋과 통계 계획을 버전으로 고정한다. | `theory.lock.json` | R01–R09 산출물과 검증 기록의 해시를 새 환경에서 확인한다. 이후 변경은 새 attempt로 분리한다. |
| C01 | R10 | **구현 기준선** v1.1.0, C14R, 동결 규격 준수 후보 S를 서로 분리한다. 버전·소스·checkpoint와 이전 실행 결과를 재현한다. | `baseline.json` | 규격의 5개 불변조건 및 8개 gate를 파싱한다. 승인되지 않은 games 변경이 있는 후보는 S에 들어가지 않는다. |
| C02 | C01 | **실제 호출 추적** 서버 수신부터 evaluator, TT, 응답 송신까지 추적한다. 임시로 수정했던 GPU 검사 경로, history 소비자와 외부 엔진을 찾는다. | `callgraph.tsv` | 기존 GPU 양쪽 방문확률 누락을 재현하고 UI용 버전과 바이너리 해시를 분리한다. |
| C03 | C02 | **알고리즘과 스키마** 필수 필드 검증, 일대일 요청 결합, 동일 규칙·버전 검증, 수치 오차 계약, 이벤트 기반 철회 처리를 설계한다. | `schema.json` | 누락·중복·NaN·잘못된 모델·타임아웃·변조 후 구 승인 재사용을 각각 거부하는 실패 테스트를 먼저 만든다. |
| C04 | C03 | **실행 환경과 병렬화** 고정 toolchain, venv, GPU 직렬 큐, CPU 스레드, 저장 위치, 예산·잠금·재개와 UTC 로그를 구성한다. | `run.lock.json` | 정상·강제 중단 후 중복 실행 없이 재개한다. 타 작업의 GPU 소유권과 watcher를 침범하지 않는다. |
| C05 | C04 | **검증기와 원자료 구현** GPU 비교와 latency 측정을 수정하고 독립 원자료를 기록한다. 철회 이벤트를 MathHarness에 반영하고 재생 가능한 AutoSim 입력을 만든다. | `instrumentation.json` | C03 음성 대조군 전부 거부, 정상 fixture 통과, 실제 9 lane 기초 trace를 수집하고 계측 on/off 비용까지 측정한다. |
| M01 | C05 | **AutoSim 비용 모델과 mutation** QUARTZ 전용 문제에 실제 block trace를 넣고 예측 오차에서 자식 후보를 만든다. 비용과 정보가치 각각 단순 대조군과 비교한다. | `autosim.jsonl` | 실제 부모→자식 1회 이상과 독립 검증을 남긴다. 부적격 모델은 탈락시키고 분석적 fallback으로 진행한다. |
| M02 | C05 | **동결 규격 준수 구현 A** S에 TT grouping, 잠금, 메모리 재사용 등 허용되는 변경을 최소 단위로 이식한다. C14R 전체는 별도 연구 비교군으로 둔다. | `implementation.json` | 기본·warm·cold 조건에서 v1.1.0과 동등하고 release tree의 games diff가 비어 있다. 이점이 없는 변경은 제외한다. |
| M03 | M01,M02 | **공통 controller 정책 B** S 위에서 predictor를 읽고 수학적 controller가 계속·중단을 정한다. 강제 입력, 제거, 잘못된 입력 fallback과 비용을 실측한다. | `consumer.json` | 출력의 실제 소비와 명시적 off 경로가 확인된다. B가 실패하면 S와 대체 정책을 계속 평가한다. |
| C06 | M03 | **소프트웨어 회귀** Rust 전체, Foundry, pytest, protocol, observer, TT 메모리, clean rebuild, 버전 및 캐시 검사를 실행한다. | `regression.json` | 원 실패를 보존하고 수정 후 전체 재실행한다. 필터 테스트만으로 통과시키지 않는다. |
| C07 | C06 | **과학적 동등성과 규칙** VirtualClock CPU/GPU 두 모델, 외부 엔진, 관점·키·Go 복구·Renju·observer 독립성을 비교한다. | `semantic.json` | A와 B-off는 고정 예산 결과가 정확히 같다. B-on은 별도 정책 계약과 합법성·실제 evaluator 검사를 통과한다. |
| C08 | C07 | **성능과 지연시간** 부하별 블록 교차 실험, CPU 명령어·task-clock, GPU p95, 최대값, tail·시뮬레이션·오차를 계산한다. | `performance.json` | 검색 gate와 별도 E2E 목표를 평가한다. 미달하면 원인을 수정하고 새 표본으로 재검증한다. |
| G01 | C08 | **직접 대국과 상대 강도** v1.1.0 직접 비교 및 기존 Fixed·Rapfi suite를 모두 수행한다. 탐색량·동일 시간 비교를 분리한다. | `arena.json` | G_PROD_06의 대국 조항과 사전 등록한 직접 비열등성 기준을 만족한다. 미종결과 모델 불일치 대조군을 검사한다. |
| G02 | C08 | **실제 신경망 훈련** 동일 초기화에서 생성기별 self-play, 훈련, 검증과 다세대 개입을 실행한다. 모델·패널·학습곡선을 남긴다. | `training.json` | G_PROD_06 다세대 조항과 독립 학습 실험을 완료한다. 효과 불확실성을 그대로 보고하고 검증 안 된 새 가중치는 채택하지 않는다. |
| C09 | G01,G02 | **독립 코드 심사** 원자료에서 점수를 다시 계산하고 데이터 누수, 관점·TT, 오류 요청 누락, 모델 동일성, 실제 C14 철회 처리를 공격적으로 점검한다. | `review.json` | P0/P1 잔여 0, 수정 시 영향받는 노드를 다시 실행한다. 성공한 지표만 선택한 흔적이 없다. |
| C10 | C09 | **RC 고정과 패키지** 버전, binary, 모델, API, 문서, SBOM·라이선스, 재현 명령, 제한사항과 rollback을 한 RC로 묶는다. | `rc.json` | 실제 배포할 파일들의 manifest를 동결한다. 문서 전용 차이 외 런타임 변경 시 재검증한다. |
| A01 | C10 | **독립 최종 감사** 깨끗한 복원 환경에서 실제 RC를 두 번 빌드하고 8개 gate, 모든 조항, 불변조건과 추가 E2E·직접 대국 조건을 원자료로 다시 판정한다. | `approval.json` | 누락·미결·기존 후보 대체·P0/P1이 모두 0이다. 대상 digest 불일치와 위조된 PASS를 거부한다. |
| A02 | A01 | **복구·배포 예행** 외장 복원, 별도 디렉터리 설치, GPU 경로와 API smoke, 이전 release 전환 및 RC 복귀를 재현한다. | `restore.json` | 동일 바이너리와 동일 모델을 복구하고 서빙·rollback 양쪽이 동작한다. RC_VERIFIED를 기록한다. |
| P01 | A02 | **정식 게시** 권한과 원격 tag 부재를 재확인하고 검증한 RC의 release branch, annotated tag, GitHub release, 자산을 순서대로 게시한다. | `publish.json` | remote peeled SHA와 승인 SHA가 같고 필수 자산이 모두 있다. 부분 성공 시 조회 후 누락 단계만 재개한다. |
| P02 | P01 | **게시 후 검증** 원격 자산을 빈 공간에 다시 내려받아 내외부 해시, 소스, API, GPU smoke, rollback 명령을 검증한다. | `postrelease.json` | 다운로드본 검증과 최종 증거 게시·백업 복원이 모두 성공할 때만 RELEASE_VERIFIED로 종료한다. |

## 실험 설계와 파일별 작업

### R01–R10 · 실패에서 다음 후보로

매 회차 최초 README, Origin165–174, 현재 코드와 동기를 비교하는 drift.md를 갱신한다. 각 연구 단계에서 신규 후보를 적어도 하나 남긴다. 겹치는 후보는 새 요소를 다시 찾는다. novelty는 전체 이력에서 확인한 범위로만 표현한다. 새 후보가 자동으로 배포 코드에 들어가지는 않는다. 기존 후보 전수 인덱스에 parent, 보존할 구성요소, 제거할 실패 원인, 차이, 근거 상태와 계산 예산을 붙인다. 묶음 변경의 이득을 개별 구성요소에 그대로 배분하지 않는다.

최초 검토 후보는 비용의 잔여수명 분포, 부하 전환점 탐지, 분포적 root regret와 정보가치, 누적 증거 기반 중단, 계산량·행동선택의 기회비용이다. 검토할 원전은 [Baier & Winands](https://doi.org/10.1109/TCIAIG.2015.2443123), [Sezener & Dayan](https://arxiv.org/abs/2002.04335), [Waudby-Smith & Ramdas](https://academic.oup.com/jrsssb/article/86/1/1/7043257)이다. 각 논문의 정지 규칙·표본 가정·결과가 현재 탐색에서 성립하는지 검토한다. 인지과학의 정보가치 또는 증거 축적은 관측 가능한 root action 변경, regret, 시간 비용으로 정식화한다.

시간은 내부에서 단조 시계 ns로 보존한다. B=8,000,000 ns, d는 관측한 경과 시간, C는 다음 블록 비용, R은 즉시 종료 시 남는 송신·IPC 등 비용이다. 각 시점의 정보 F에는 해당 시점에 이미 도착한 관측만 허용한다. 클라이언트에서만 확인되는 구간은 사후 라벨 또는 보수적 상계로 사용한다. 종료 비용을 중복 차감하지 않는다.

- 조건부 상계가 Pr(C_t > u_t | F_t) ≤ α_t를 만족하고 매 경로에서 선택한 블록들의 α_t 합과 종료·초기 비용 위험의 합이 0.05 이하이며, 각 허용 시점에 d+u_t+종료상계 ≤ B라면, 최초 초과 사건의 합집합과 전기대 법칙으로 요청 초과 확률을 0.05 이하로 제한할 수 있다. 필수 첫 블록과 실행 전 지연도 포함해야 한다. 관측한 잔차 분위수로 이 전제가 자동 성립하지 않는다.
- 독립 블록 두 개가 각각 0.05 확률로 9ms, 나머지 경우 1ms를 쓰고 둘 다 실행되면 8ms를 넘을 확률은 1−0.95²=0.0975다. 단일 블록별 95%를 요청 전체 보장으로 쓰면 이 반례를 놓친다.
- 남은 시간이 거의 없을 때의 합법적 응답, 첫 블록 필수 계약, 예측 불능·범위 이탈·NaN fallback을 명시한다. 초과 요청과 타임아웃을 성공 분모에서 삭제하지 않는다. 정보가치로 후보를 순위화하더라도 실제 수 선택은 수학적 controller가 담당한다.
- 실측 95분위수와 모집단 보장 주장을 구별한다. 독립 Bernoulli 시행에 초과 0건인 예시에서는 9×0.95^n ≤ 0.05의 최소 n이 102다. 101에서 0.05062, 102에서 0.04809다. 연속 ply나 같은 GPU 부하를 공유한 요청을 이 계산에 대입하지 않는다. 반복 확인 시 고정 표본 분석을 반복하지 말고 독립 확증 표본과 사전 α 지출 또는 가정이 성립하는 confidence sequence를 쓴다.

### C01–C05 · 첫 수정은 잘못된 통과를 막는다

1. 새 tests/test_v12_evidence.py에서 방문확률 동시 누락, 응답 누락·중복, 같은 오류끼리 일치, 서로 다른 evaluator, NaN, 잘못된 legal mask, 비정규화, 확인하지 않은 configure_prod 실패를 먼저 재현한다. C14 Go 중첩 복원 fixture를 보존한다. 원본 C14는 CPU 성공과 GPU 26/64 실패가 함께 존재했다.
2. 연구본 tools/release/gpu_ab_v12.py를 검토해 S에 필요한 부분을 이식한다. virtual path에서 include_visit_probs=true를 명시한다. 양측 필수 필드가 실제로 존재하고 유한하며 규약상 길이·합법수·합을 만족하는지 확인한다. move, chosen_idx, move_str, visit_probs, sims_total, blocks, root_value와 오류 상태를 비교한다. 양쪽 누락의 .get() 비교와 길이 제한 없는 zip을 금지한다. 오류 fixture와 정상 응답의 계약을 구분한다.
3. tools/quartz174/parity.py의 PersistentServer174.send가 반환하는 dt_ms를 보존한다. hard budget 경로에서는 실제 배포 응답 크기를 유지한다. tools/release/latency110.py와 src/mcts_server.rs의 wall_ms, request_wall_ms, clock, budget_scope를 연결한다. 송신 직전부터 응답 한 줄 수신까지를 client RTT로 정의한다. 요청 생성·직렬화와 응답 파싱을 포함한 별도 측정은 구분한다.
4. 요청별 JSONL에 pair ID, observer·checkpoint·binary·input digest, lane, opening, ply, 색상, seed, mode, AB/BA 순서, 부하, 시계, block별 시점·queue·tier·전송·예측·실제 비용, sims, 반환값, 오류·deadline·메모리·계측 여부를 남긴다. 수집 불가 필드는 null과 이유로 기록한다. CPU/GPU 비동기 구간의 중복 합산을 피한다. 타임아웃은 별도 실패이며 초과율 집계에 포함한다.
5. tools/v12/evaluate_candidate.sh와 tools/quartz174/mutate.py의 실제 소비 경로를 추적한다. 기존 history를 보존하고 C14와 c14_vs_v110에 WITHDRAWN 이벤트를 추가한다. C14R에 별도 ID를 준다. MathHarness의 실제 로더, 가중치 diff, 후보 순위 변화와 사용 시점 로그를 남긴다. GPU 실패를 성공 보상에서 제외한다. 비용·정확성·학습 신호를 분리해 과거 결과로만 갱신하고 확증셋은 학습에 넣지 않는다.

### M01–M03 · 발견과 구현

- tools/v12/make_autosim_app.py의 36×8 궤적을 전체 다시 재생한다. 기존 val split은 6 lane만 포함한다. 새 split은 모든 lane을 포함하고 동일 opening·대국·대칭 상태를 그룹으로 묶는다. 48비트 digest는 정확성 판정에만 사용한다. value 오차, 방문분포 JS, 비용 pinball loss, 위험한 과소예측률, 추론 비용을 따로 계산한다.
- 로컬 AutoSim 0.1.2의 실제 CLI help와 격리 범위를 확인한다. CTXC web helper의 REC W17 한정 작업은 QUARTZ 결과에서 제외한다. QUARTZ 전용 app·KB에 problem new, run, evaluate를 실제 설치된 구문으로 연결한다. 수치 동등성·비용 closure·탐색 발견을 분리한다. source hash, native ID, parent ID, residual, 자식, SQLite 또는 원생 이력, 독립 재평가와 채택 여부를 보존한다. CLI evaluate 단독 성공으로 자동 탐색을 선언하지 않는다. 원생 실행이 막히면 대체 실험은 분리하고 환경을 복구한다.
- src/mcts/tt.rs, src/mcts/coevol166.rs, src/mcts_server.rs에서 메모리 풀 수명, lock, query isolation과 예산 소비 지점을 확인한다. 추가 모듈 예시는 src/mcts/deadline.rs다. CPU observer는 위험·비용을 제공한다. A, A+정적 reserve, A+분석적 상계, A+학습 예측의 paired ablation을 시행한다. 모델 출력이 바뀌어도 아무 경로도 달라지지 않으면 소비자로 인정하지 않는다.

### C06–C08 · 실제 검증

최종 worktree의 AGENTS.md를 읽고 잠긴 도구 버전과 venv를 확인한다. v1.1.0의 venv를 공유할 경우 읽기 전용으로 사용하고 변경이 필요하면 전용 환경을 만든다. 아래 명령은 저장소 루트 기준이다. 테스트 경로와 실행 인자를 확인하고 실제 사용한 환경·종료코드·생략 사유를 기록한다.

~~~bash
git diff --exit-code aa2e1332ad672907ab765244f3516be2a561b5a1 HEAD -- src/games
git status --porcelain --untracked-files=all -- src/games
sha256sum docs/production/PRODUCTION_GATES_SPEC.json
cargo test --release --locked -- --test-threads=4
cargo test --release --locked --features idea-foundry -- --test-threads=4
./venv/bin/python -B -m pytest tests/test_v12_evidence.py tests/test_v110_contract.py
./venv/bin/python -B -m pytest tests/test_adversarial_audit_20261213.py
./venv/bin/python -B -m pytest tests/
tools/release/clean_rebuild_check.sh "$(git rev-parse HEAD)" "$EMPTY_REBUILD_DIR"
~~~

EMPTY_REBUILD_DIR는 해당 attempt의 새 빈 디렉터리다. 새 테스트 파일은 C03–C05에서 작성한다. 활성 GPU 작업과 quiet watcher를 확인하고 GPU 실험마다 고유 owner로 ctxc cycle gpu-on을 획득한다. 종료·오류 때 자신의 owner만 gpu-off한다. 대규모 훈련과 latency 측정을 동시에 돌리지 않는다. 다른 작업을 종료하거나 테스트 실패를 임의로 재분류하지 않는다.

- 9개 lane은 tictactoe, othello6, othello8, gravity_connect4, hex5, chess, gomoku7, gomoku15_omok, go9_cn이다. Othello 두 개, Gomoku 두 개는 각각 한 family로 집계한다. 총 7개 family의 동등 가중 macro와 9개 worst lane을 같이 보고한다.
- 고정 작업량은 36×8, 144개 요청의 기본·warm·cold, 기존 1,279개 parity 두 환경, 두 checkpoint의 GPU 8 openings × 최대 8 ply × 16 virtual blocks를 재현한다. 실제 종료로 달라지는 요청 수는 시작 manifest와 종료 사유로 설명한다. 두 모델을 서로 비교하는 실험이 아니며 각 쌍은 동일 모델이어야 한다.
- 부하 구간, 지원 프로필, 모델, 기본 scope 및 opt-in scope, 샘플 수, 선택 주지표를 R01에 미리 명시한다. 저부하와 공유 부하를 모두 측정하고 load 1/5/15, CPU affinity, GPU 동시 작업·온도, 캐시·warm-up을 남긴다. 동일 opening·seed·수순으로 AB/BA를 블록 무작위화한다. 기본 진단량은 모델·scope·부하별 최소 5블록, 블록당 lane별 각 버전 100요청이다. 진단 후 독립 확증 블록 수를 정밀도·검정력으로 확정하고 동결한다.
- 시간 제한은 8,000μs이고 G_PROD_04의 검색 p95, 12ms 초과 0건, block-0 초과 0건, VRAM 4096MiB 이하를 유지한다. **추가 목표**로 배포 프로필별 최악 lane의 client RTT p95 ≤ 8.000ms를 요구한다. 이 목표는 이 계획의 권고안이다. 기존 규격의 검색 p95와 별도 표시한다. 선택한 기본 프로필에서 실패한 결과를 다른 scope로 대체하지 않는다.
- 요청별 p95는 사전 등록한 quantile 방식으로 계산하고, paired block·opening을 보존한 재표집마다 lane별 p95와 그 최댓값을 다시 계산한다. 평균·p50·p95·p99·max·초과 수·신뢰구간과 누락률을 출력한다. 타임아웃은 별도 실패 처리한다. p95의 차이를 IPC 지연으로 간주하지 않는다. controller별 추정과 측정 오버헤드, 저부하 외 한계도 함께 보고한다.

### G01–G02 · 성능을 학습과 대국으로 연결하기

tools/quartz174/arena.py, split.py, train.py, worker174.py, tools/release/reanalyze_arena174.py를 기준으로 실행 계약을 새 경로에 맞춘다. 배포 후보와 실제 기준 바이너리를 동일 checkpoint로 붙인다. 대국 양측은 같은 사전훈련 소형 신경망 또는 같은 Rapfi evaluator와 동일한 가중치 digest를 사용한다. 외부 엔진은 전수 탐지해 지원 게임별 규칙·합법수 oracle로 활용한다. 엔진이 다른 직접 승패를 QUARTZ 효과로 집계하지 않는다.

- **직접 효과**는 변경 후보와 v1.1.0의 같은 evaluator·같은 예산 비교에서 측정한다. **controller 효과**는 같은 빌드의 quartz_prod 대 fixed에서 측정한다. 기존 6개 suite, Rapfi freestyle·fair, 다세대 실험을 유지한다. 두 색을 교환하고 opening을 군집화한다. 실제 종국, cap, 오류를 분리하며 미종결을 승리·무승부로 자동 처리하지 않는다. 극단 경계와 민감도 분석도 남긴다.
- 직접 비교는 예시 기본값으로 후보 점수의 단측 95% 하한 ≥ 0.48을 제안한다. 이는 새로 제안한 2%p 비열등성 한계다. 적용 전 허용 손실을 정당화하고 독립 opening 수와 함께 R01에 고정한다. 기존 Fixed gate는 원문대로 평가한다. 표본 부족은 미결이다. 부호, 색상, 분리된 BT graph와 완전 분리 MLE를 검토한다.
- **학습 효과**는 각 패널에 독립적인 새 opening과 생성 seed를 쓴다. 초기 가중치, 분할, optimizer, 업데이트 수를 짝맞춘다. 기본 설계는 4패널 × 2생성기(Fixed, 후보 QUARTZ) × 3 head(mean, matched, spread) × 3 seed = 72 fits다. 각 head가 실제로 무엇을 의미하는지 train 코드와 대조하고 구현 차이를 문서화한다. v1.1.0 QUARTZ 생성기를 3번째 팔로 추가하면 36 fits가 더 필요하다. 기존 버전 대비 학습 개선을 주장하려면 이 직접 비교를 수행한다.
- 동일 데이터량과 동일 생성 시간을 분리하고 동일 게임·opening·대칭 상태·후손이 학습/평가 경계를 넘지 않게 한다. 미사용 공통 평가셋에서 MSE, policy CE, calibration, 개입, 처리시간, VRAM을 보고한다. Δ=MSE_fixed−MSE_quartz, 양수가 유리하다. seed를 독립 패널로 간주하지 않는다. 탐색용 4패널로 정밀도가 부족하면 학습 개선 주장을 보류한다. teacher-free Gen0→Gen2의 기존 조항은 별도로 검증한다. 새 Quick-CapsNet·Transformer·SE 실험은 가중치 고정 대조를 끝낸 후 후속 연구로 구분한다.

### C09–P02 · 실패 수정과 배포

모든 노드에서 변경 전 실패 재현 → 최소 수정 또는 후보 교체 → 해당 검사 → 영향받는 하위 검사 → 독립 원자료 대조를 수행한다. 코드·바이너리·데이터·규격·모델·관측기·하네스·도구·부하 계약 digest를 receipt에 넣는다. 실패 원인을 이론, 수치, 구현, 실행환경, 권한, 표본 부족으로 구분한다. 문제를 발견한 노드와 문제를 만든 노드를 구분한다.

| 발견한 문제 | 돌아갈 최초 지점 | 필수 후속 동작 |
|---|---|---|
| 전제 오류·새 목표·검정 변경 | R01 또는 R03 | 후속 이론과 실험을 새 표본으로 재등록 |
| GPU 필드 누락·잘못된 보상 | C03 | 입력·보상 재구축, 영향받는 모델과 결과 폐기 표기 |
| 동결 위반·게임 규칙·TT 오류 | C01 또는 M02 | S 복구, 전체 회귀·원자료 재검증 |
| 지연·위험 과소예측 | C05, M01 또는 M03 | 실제 trace로 보정 후 새 확증 블록 사용 |
| 강도 또는 학습 퇴행 | M03 또는 분할 설계 C03 | 반례 보존, 후보 교체, G01·G02와 하위 감사 재수행 |
| RC 구성·버전·모델 변경 | C01, 최소 C06 | 재빌드와 영향받는 모든 gate를 최종 digest에서 실행 |
| 게시 부분 실패 | P01 또는 P02 | 원격 상태부터 재조회, 기존 tag 덮어쓰기 금지 |

한 attempt 안에는 역방향 edge를 만들지 않는다. 실패 시 새 attempt에서 원인 노드와 전이적 후속 노드를 재개한다. 입력과 의존성이 동일하고 독립적으로 재검증된 증거만 명시적으로 승계한다. 같은 원인으로 두 번 실패하면 가설 또는 경로를 바꾼다. 통계적 실패 후 같은 holdout에 맞춰 반복하지 않는다. 연구 후보가 탈락해도 대체 후보와 독립 분기를 계속한다. 실제 자원·권한·데이터가 막히면 해당 분기를 HOLD로 남기고 가능한 작업을 끝낸다.

매 단계 전후에 코드·보고서·검증 로그를 분리한다. 연구/증거 브랜치에 검토한 파일만 commit·push하고 ls-remote로 SHA를 검증한다. 증거 디렉터리 예시는 runs/<run>/attempt-<k>/<node>/다. receipt에 node, attempt, parent evidence, status, commit/tree, commands, exit codes, environment, raw SHA-256, verdict, 다음 작업을 기록한다. push 결과와 외장 백업 해시는 별도 append-only journal로 연결해 자기해시 순환을 피한다. 비밀·사용자 경로·제3자 제한 자산·대형 원자료를 공개 저장소에 넣지 않는다. 외장에는 원자료와 연결된 manifest, 복구 가능한 bundle 체인과 패키지를 저장한다. 새 복원본을 검사한 뒤 byte-identical 중복만 정리한다. 유일한 원자료, 기존 tag, 필수 부모 bundle, 활성 worktree는 보존한다.

A01에서 tools/quartz174/gates174.py와 verify.py의 hard-coded 값·이전 실행 참조를 감사한다. 원 규격의 모든 clause ID를 파싱해 실제 측정값, 연산자, 증거 경로, 독립 재계산 결과를 1:1로 결합한다. 메모리·안정성, observer, clean build, latency, 서버 수명, 대국과 학습, 외부 엔진, 전체 회귀 8개 그룹 및 불변조건이 전부 통과하고 미해결 P0/P1이 없어야 한다. 추가 목표는 별도 열로 관리한다. UNKNOWN·누락·오래된 증거·임의 skip을 PASS로 처리하지 않는다.

A02에서 검증한 정확한 커밋과 자산만 P01에서 발행한다. 기본 목표는 v1.2.0이다. 기존 tag가 있으면 동일 대상 여부부터 판정한다. 수정본은 새 버전을 사용한다. 사용자에게서 정식 게시 권한이 주어진 로컬 실행에서만 배포한다. 권한이 실제로 없으면 RC_VERIFIED와 정확한 게시 명령·남은 권한만 남긴다. 후속 감사 자료는 증거 브랜치에 기록한다. P02 실패 시 배포를 검증 완료로 알리지 말고 직전 검증 가능한 버전으로 복귀하는 절차와 신규 수정 버전을 준비한다. v1.1.0의 미해결 latency를 rollback 문서에도 표시한다.

마지막 보고는 실제 발행 URL, tag와 peeled SHA, tree, 자산 해시, 조건별 latency·강도·훈련 효과와 미확정 범위, 복구 기록, 남은 결함과 정확한 재개 명령을 포함한다. 코드만 완성, 보고서만 작성, 한 단계 성공, RC 생성은 최종 완료가 아니다.
