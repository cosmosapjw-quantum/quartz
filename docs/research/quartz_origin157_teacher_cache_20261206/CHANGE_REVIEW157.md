# Origin157 변경·실측 결과 검토

검토일: 2026-12-06 (Asia/Seoul). 검토자: `repo_audit`.

**상태: C09 인계를 위한 변경·실측 검토 완료.** C08 실제 하네스, 같은 stage 재생 1회, materialized corrected157 CLI 영수증을 대조했다. C10의 최종 백업 복원·원격 게시·terminal attestation은 아직 별도 실행·판정 대상이다.

## 판정과 범위

최종 검토 판정은 **Caution — 명시된 연구 범위에서 미해결 P0/P1 결함은 발견하지 못함**이다. 실제 학습·대국·비용 결과와 제한된 두 생산 코드 수선이 존재한다. 다만 이것은 원래 P2의 30% NN 평가 절감 및 사전 비열등성 목표 달성, 보편적 대국력 향상, 모든 병렬 interleaving의 안전성, 모든 Go 규칙의 완전 검증을 뜻하지 않는다.

검토자는 주 실험·학습 생산자의 작성자와 다르다. 주 결과의 산술 검산 프로그램은 집계 생산자 함수를 호출하지 않고 별도로 작성했다. 반면 `analyze157.py`, async 수선, 통합 빌드 실행기는 이 검토자가 작성했으므로 그 항목을 전적으로 독립적인 코드 심사라고 부르지 않는다. 해당 집계식은 별도 이론 담당자가 검토했고, 주 담당자가 source freeze와 실행을 관리했다. 이 문서는 그 역할 구분과 실제 영수증을 함께 기록한다.

## 실제 증거의 고정점

| 증거 | SHA256 / 상태 |
|---|---|
| 원본 집계 생산자 `analyze157.py` | `d77bf48b015a982e61f2e7aeef53c796671cd47d7f0270429968c58b84b7b49c` |
| 실제 `ANALYSIS157.json` | `cce31509ac12945e408426028a769d3c994dff40e8298d61d2e4f8d67fe4fb75` |
| 독립 검산 프로그램 `check_results157.py` | `66de9421670d0137c1fdc4dfe3445de6221df869b49f32e0c5ca8be9fc098010` |
| 실제 `RESULT_CHECKS157.json` | `16ebdcfb904c197c9b9e76e0eb9ffb173b8e94f1393d6c28d62b650e69f2ca6f`, 11개 범위 검사 통과 |
| 실제 full production 통합 빌드 영수증 | `4efa90e739cfc645ae79e98b2b056f9a030f87765cc77183b0145225ce43a15c`, `pass_scoped` |
| 수정된 `mcts_demo157` | `9847d014a312a264a34ffe0aa5b070a48ed1cca755bfa12415f762a32e543066`, 24,943,656 bytes |
| 주 캠페인이 실제 사용한 `mcts_demo156` | `2c7ab094852e6044e72aeb8c86767e37d8f162b63de5d96a3f7323bc93a7e50e`, 변경하지 않음 |

`ANALYSIS157.json`은 414회 실제 학습 및 414개 native inference 검증, binding 1,472개 셀, native 대국 1,104개 시작, 외부 엔진 대국 76개 시작, frozen-head 연구 23개 lane을 포함한다. 414는 별도로 실행·보존한 fit 수이며, 모든 최종 모델 바이트가 서로 다르다는 뜻은 아니다. PC/P와 일부 Q/PC의 모델 alias는 명시적으로 보존되어 있다.

독립 검산은 실제 414개 fit의 필요한 필드 및 해시, selector, raw void 영수증을 별도로 가져와 집계와 대조했다. 전체 4,535개 입력 해시는 집계 생산자가 실제로 확인했다. 이 검토에서 그 모든 대용량 원파일을 독립적으로 다시 읽었다고 주장하지 않는다.

## 닫힌 결함과 검증 경계

| 발견 사항 | 적용·확인한 수선 | 남겨 둔 경계 |
|---|---|---|
| 완료 lane 재사용이 기존 비용을 짧은 재개 호출 비용으로 덮을 수 있었음 | 완료 summary 불변 재사용, 원 fit·gradient·acceptance 재검증, 부분 호출별 누적 비용 | 실패한 fit의 잔여물은 덮어쓰지 않고 별도 실패로 남김 |
| exclusion·gate·frozen model 및 relocation producer의 직접 정체성 누락 | 현재 계획과 모든 해당 파일 SHA를 직접 guard | 통계적 독립성이나 모든 대칭 궤도 배제를 주장하지 않음 |
| 원래 414 fit 비용 구간에 외부 self-test가 중첩됨 | 편차를 보존하고 P/PC/Q 207개 fit을 단일 worker로 재측정; model/gradient/guard 의미 동일성 확인 | 원래 비용은 관측 진단으로 남김; 주 paired 비용은 재측정 자료 사용 |
| 외부 엔진 CPU를 thread snapshot으로 추정하면 사라진 thread를 놓침 | 살아 있는 타 프로세스의 전체 CPU clock 측정, 실패는 UNKNOWN; 실제 짧게 생성·종료한 thread 대조 | schedstat은 proxy로만 남김; 정확한 측정 불능을 비슷한 값으로 채우지 않음 |
| native 게임 전체 `moves`·`last_state`를 메모리에 보관하여 큰 메모리 사용 | source-bound wrapper에서 집계가 접근하지 않는 두 필드만 제거, 원파일 전체 SHA 검증 유지 | frozen 집계 원본 불변; wrapper도 입력 정체성에 포함 |
| async physical-credit admission 거절 후 virtual loss가 남음 | 거절 분기에서 실제 적용한 path VL을 한 번 해제 | committed N/W/M2·physical credit 유지; 임의 job-drop 또는 모든 동시성 경로의 증명은 아님 |
| Go 다돌 capturing group의 snapback을 단순 ko로 오판 | 두 생산 경로에 capturing group singleton 조건 추가 | 기존 156 캠페인 및 teacher는 원래 구현에 조건부; 수선이 과거 데이터를 재인증하지 않음 |
| corrected CLI가 catalog의 receipt SHA를 실제 파일에 대조하지 않았음; close 예외 시 전역 binary 복원 누락 | 실제 receipt·binary·source manifest 확인, nested finally로 process-local binary 복원 | 실제 materialization 및 CLI 실행 결과도 아래에서 대조함 |
| 복원·terminal 증거가 live probe, 누락 CAS, cached base, 미결 C10 harness를 잘못 승인할 가능성 | 게시된 probe 사용, 모든 게시 manifest의 객체 합집합 검사, 실제 base archive 재해시, 최종 C10 harness 영수증·바이트 binding | 정적 수정 확인 완료; C10 실제 복원·attest 성공을 미리 주장하지 않음 |
| 하네스 첫 구성과 JSON 재읽기의 dict 순서가 달라 파생 list가 달라질 수 있었음 | evidence ID를 정렬해 namespace event 목록·candidate empirical 목록·consumer 목록·strength 목록 구성 | 실제 기존 source RED와 새 source GREEN을 보존; 과학 raw와 credit 규칙 불변, 같은 C08 실제 replay에서도 12 artifact·원 비용·credit 불변 확인 |

### 생산 Rust 수선

Async는 실제 core를 포함한 fixture에서 admission 거절을 재현했다. RED는 예상 행동 실패를 보였고 GREEN은 세 VL 모드에서 반복 거절·완료 후 보존 조건을 통과했다. GREEN binary SHA는 `43541993629be5432b0c3ca728ac944fa738650a95fe37e0b02e4311d22983eb`이다. 초기 RED의 공유 target binary는 이후 빌드에 의해 교체되었으므로 RED의 source·hash·log는 남아 있지만 그 executable bytes가 보존되었다고 쓰지 않는다. Fixture stdout은 binary broker protocol이며 의미 검사 결과는 stderr에 있으므로 text decoding이나 stdin 조기 EOF를 주는 실행법을 성공 경로로 사용하면 안 된다.

Go는 실제 실패 게임의 258수 prefix를 사용했다. 첫 fixture는 `idx_to_move`를 합법성 검사로 오해한 테스트 계약 오류가 있어 원 기록을 보존한 채 수정했다. 인정된 `red_02`는 두 snapback 검사만 실패하고 7개가 통과했다. 수선 뒤 `green_02`는 9/9 통과했다. 실제 snapback의 두 실행 경로, 원 prefix parity, 세 규칙의 진짜 singleton ko, in-place undo를 검사했다. GNU와 같은 after-board 및 native hash `511b3bd4d42ba4e3`를 얻었다. native hash는 board+side 정체성이며 ko/history를 포함하는 TT hash와 구분했다.

두 수선을 포함한 실제 전체 production 소스로 `cargo build --offline --locked --release --bin mcts_demo -j 2`를 한 번 실행해 exit 0을 확인했다. 기존 source/Cargo manifests 및 캠페인 156 binary는 불변이다. 새 full binary로 Go 258수 prefix·snapback과 실제 Gomoku7 PC 모델 inference/search를 실행해 protocol·합법성·모델 호환성을 확인했다. 이 통합 확인은 모든 게임과 모든 옵션의 regression suite를 실행했다는 뜻이 아니다.

## 결과를 읽는 데 필요한 구분

### 학습·비용

PC/P의 69쌍은 gradient·최종 model·canonical guard가 정확히 같았다. 그러나 비용은 서로 다른 estimand에 따라 다르게 보인다. 가족별 기하평균 CPU 비율은 0.980688, 가족별 산술 평균 상대 절감은 −0.077538, 전체 CPU 비율은 1.001389다. 첫 수치만으로 총비용 절감을 주장하면 안 된다. Q/PC는 gradient exact 0/69, model exact 2/69이고, 가족별 기하평균 비율 1.114532, 전체 CPU 비율 1.191651로 비용이 증가했다.

Primary M/F의 마지막 48-step CE+MSE 상대 감소는 가족 평균 0.00196294다. 같은 M/F라도 정규화된 frozen-head 연구의 CE gain은 −0.00115178 nats/root였다. 학습 대상·모델 자유도·단위가 다른 관측을 하나의 향상으로 합치지 않는다. Calibration만으로 F/M을 선택한 별도 C05 consumer는 CE gain +0.00295619 nats/root였고, tictactoe 가족에는 악화가 남는다. 해당 규칙의 선택 파일은 heldout 결과를 읽기 전에 고정했다.

Binding은 알려진 `(lane, resource, query horizon)`에 대해 window0의 admissibility와 최소 비용으로 scope를 고정하고 window1에서 검증했다. CPU resource의 가족 평균 절감은 +3.4913%, fixed-logical은 −5.6338%다. n=1·2의 음의 효과를 숨기지 않았고, horizon을 사후 선택하여 좋아 보이는 효과만 보고하지 않았다. Unknown horizon은 legacy155로 돌아간다. 이 비용은 실제 scope cell의 비용이며, deployment selector의 provenance 파일 조회·해시 전체가 포함된 최종 CLI 비용이라고 주장하지 않는다.

Persistent stream은 같은 입력·수학·metrics·trace·head bytes를 유지한 23개 lane에서 이전 oneshot 비용 대비 가족 평균 54.8212%를 절감했다. 그러나 모든 lane에서 여전히 uniform sampler보다 1.8618–4.2619배 느렸다. 비용 수선은 기존 cost-variance sampler의 악화를 지우지 않는다. 이 비교는 앞선 isolated oneshot과 나중 isolated stream phase의 비교이며, 동시에 무작위 교차 배치한 벤치마크가 아니다.

### 대국력과 미완결 결과

M/F는 W225/D1/L234/U92, N552였다. 가족 평균 signed WDL은 −0.035764이고 유한 완결 가능 구간은 [−0.166319, +0.094792]다. Q/P는 예정 552개 중 byte-alias 16개를 제외하여 W227/D0/L220/U89, N536을 사용하며, 평균 +0.014583과 구간 [−0.105556, +0.134722]를 얻었다. 두 구간 모두 0을 포함한다. 이 구간은 신뢰구간이 아니라 unknown 결과를 모두 가능한 승·패로 완결한 결정론적 범위이고, signed strength priority를 주는 근거가 아니다.

Q/P의 유일한 void는 Go9 Japanese native cycle no-result다. 두 process exit 0, terminal cycle metadata가 존재한다. 실행 오류나 무승부로 재분류하지 않았다. 외부 대국의 Go19 Chinese snapback unknown과는 다른 현상이다.

외부 엔진은 76개 실제 native starts에서 W0/D0/L75/U1이었다. 비용 분류는 matched 2, outside-band 65, oracle 8, unknown 1이다. 이를 전체 동등비용 대국력 결과로 주장하지 않는다. 서로 공유하는 엔진·NNUE 계보를 8개의 독립적인 엔진 가족처럼 세지도 않는다. 이용 가능한 8개 route와 19개 route-lane 조합의 실제 실행 범위를 기록한다.

## C08 실제 하네스와 재생 대조

최신 하네스 source SHA는 `c1b9d807e1d934fd3c4ee9ad0c76b8941872c95bffd52c317a2a84b6d205ff05`다. `HARNESS_ORDER_FIX157.json` SHA `d20ce65e37018594426103e689e5d571ab268e72d8147539286ba0b213a2fe8c`에서 이전 source는 직렬화 roundtrip 전후 파생 결과 SHA가 달랐고, 수정 source는 같았다. 세 synthetic event 재생의 new event 0, duplicate 3 및 atom 개수 불변도 실제 확인됐다. 검토자는 보존된 이전 source와 현재 source diff 및 이 영수증을 읽어 이 수선이 순서 정규화에 한정됨을 확인했다. 이 synthetic 제어와 별도로 현재 캠페인의 실제 재생 결과도 대조했다.

실제 `HARNESS_UPDATE157_C08.json` SHA는 `38d071fb4cb8ff1efab514f3404e2743539267a1878b891de2130e65a68642a8`, immutable update key는 `5e1b94fc6db76e82e8ede3a920f63bd589ce5e2412c4f2f3bf955724b5eaea86`다. 원격에서 공개 MATHHARNESS·MUTATIONS 및 immutable MATHHARNESS·MUTATIONS·ROBUST의 SHA를 직접 대조했다. C08은 후보 18개, active event 21개, semantic atom 6,206개, 실제 raw component file 2,335개다. Namespace는 cost 12, learning 6, strength 3개이며 priority가 0이 아닌 event는 11개다.

독립 프로그램 `check_harness_deploy157.py`는 하네스 함수를 import하지 않고 21개 event ID·measurement digest·6,206개 atom을 재구성했다. 가족 평균·clipping·strength completion gate, 18개 lineage prior, 모든 namespace/unit의 동일 context 평균과 exploration-floor softmax 가중치를 다시 계산해 일치함을 확인했다. 미래 C10 coreset event 하나는 defer 상태, priority 0, atom 미점유다. M/F·Q/P strength는 0 credit이고 외부 diagnostic도 0이다. Stream은 자체 cost consumer에서만 +0.25로 bounded update되고, 기존 costvar/uniform의 −0.25와 음의 CE 결과가 남는다. Historical payload 791개 및 context 1,091개를 보존하되 historical 개별 알고리즘 재실행 수는 0으로 명시한다. 14개 robust group과 84개 leave-one-family-out 해는 탐색용 정책 진단이며, 새 독립 실험 수로 세지 않는다.

실제 `C08_REPLAY_ACCEPTANCE157.json` SHA는 `b3ec0e0da49dc8ebea8f7a8f189b09ed77990a49826a0bc645fbe719e6678ce8`이다. 영수증 전체의 before/after 객체 동일성을 읽기 전용으로 확인했다. Replay exit 0, 변경 artifact 0개(검사 대상 12개), event 21→21, atom 6,206→6,206, 새 credit 0이며 첫 materialization CPU 13,291,988,937 ns가 유지된다. 재생 비용은 별도 launch receipt에 남고 첫 생성 비용을 덮지 않는다. 과학 캠페인을 재실행하지 않았다.

## Corrected CLI 실제 배치 대조

C07 게시 HEAD `b7295828290112c1ea99f3477ed48d7c289c514d` 이후 Go 증거 310개 파일과 통합 증거 124개 파일이 RUN으로 이식되었다. 실제 `MATERIALIZATION157.json` SHA는 `6f23e9b785c1b43c1ef5a2e63a63514b2d85d77eea7e8d0c4e6f36c0ef2a2962`다. 과거 pending 경로를 담은 통합 영수증 바이트는 바꾸지 않고 현재 catalog가 RUN의 새 경로를 가리킨다.

`INTEGRATED_ENGINE157.json` SHA `5c64b036af6ff63c6dcbcf4d169e93cefd610e7895c69a916561e9c125d46382`와 실제 binary·통합 receipt를 대조했고, catalog의 production manifest 114개 파일을 현재 ROOT에서 직접 다시 해시하여 모두 일치함을 확인했다. Retained156 SHA도 다시 확인해 불변이었다.

실제 CLI `deploy157.py search --lane gomoku7 --label PC --seed 1575101 --history '[]' --logical 16 --engine corrected157`는 exit 0이었다. `CORRECTED_NATIVE_PROBE157.json` SHA는 `05742c4d3d2c97b83b6e37d9ab46b0641e0fd1d0432aa79dab28de5559c20b2e`다. 이 영수증은 corrected157 binary SHA, integration receipt SHA, catalog SHA, deployment source SHA `36677f084fd8be28d74328e6e51ccfe89f5d0983af09df079add8394e5c72e8d`, 기존 PC model SHA `436e888809af93e16de6d6bcfea6560e546b7823c590b211bdb2da3bb8e60773`를 명시한다. 실제 16 iterations와 합법수 policy index 11을 확인했고 미응답 request가 없었다. 이것은 사용 가능한 실제 CLI 경로의 확인이며, 새 훈련·대국력 향상 증거가 아니다.

위 하네스·배치 대조의 독립 checker SHA는 `3179b7f67f9552b43ca57eb92f3984a348730d1687122e9bdb285b78c3bc6f86`이고, `HARNESS_DEPLOY_CHECKS157.json`에 6개 범위 검사의 실제 통과와 입력 해시를 남겼다. 원격 source/binary readback은 `LIVE_REVIEW157.json`, replay 객체 비교는 `REPLAY_REVIEW157.json`에 각각 근거를 보존했다.

## 원 동기 보존과 인계

원 연구의 root-decision quality 및 전체 compute 비용 원칙을 유지했다. 원 P2 목표의 승격을 선언하지 않으며, 인지·MCTS 문헌의 기존 수학과 이번 repo에 새로 접합한 consumer를 구분한다. 실패 후보와 현재 직접 소비되는 evidence를 분리하고, 역사 payload의 존재를 재실행 또는 독립 지지 증거로 계산하지 않는다.

C09 인계에 필요했던 실제 하네스·재생·CLI 대조를 완료했다. 추가 실험이나 심사 gate를 늘릴 필요는 없다. 이어지는 C10의 책임은 주 담당자가 수행하는 20개 단계/게시 정체성, 최신 누적 bundle 및 고유 raw 보존, 중복 누적 bundle 정리, backup-only 복원, 최종 clean tree/remote HEAD와 terminal attestation의 실제 검증이다. 이 문서는 그 아직 실행되지 않은 단계의 성공을 대신하지 않는다.
