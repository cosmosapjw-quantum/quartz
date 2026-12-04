# QUARTZ Origin150 중간 적대적 벤치마크

기준일: **2026-12-04 (Asia/Seoul)**
평가한 원 소스: **7730cae3b7e15756ede88cab3986d4306997f013**
범위: 기존 알고리즘의 고정 평가, 실제 소규모 신경망 학습 및 학습 후 대국. 새로운 이론·controller·검색 알고리즘·학습 목적의 개발은 수행하지 않았다.

> 최종 집계: **1,768개 실제 대국·교사 생성·진단 기록과 234회 실제 학습**을 확보했다. 기존 계획 1,760건에 별도 동결·게시한 OpenSpiel TTT 8건을 추가했다. 미종료·동일 모델·판정 불일치·실행 실패를 분리했으며, OpenSpiel의 실행 후 검사 오류 8건은 원본을 유지하고 referee-adjudicated 결과를 별도로 표시했다. 전 기록을 일괄 PASS로 판정한 것이 아니다.

## 1. 현재 판단

**C3LI의 유용한 계산 절약은 보존할 근거가 있다. 다만 현재 증거는 게임과 평가기에 따른 조건부 결과다.** 기존 세 NN7 checkpoint 및 새로 훈련한 작은 NN7 모델에서는 같은 evaluator를 사용하는 A1/PUCT보다 좋은 대국 결과와 적은 물리 NN 호출이 함께 관측됐다. X1의 새 작은 opening 패널은 직렬 8승 8패, 기존 병렬 경로 6승 10패여서 범용 우월성이나 비열등성을 추가 승인하지 않았다.

**실제 학습 효용은 아직 입증하지 못했다.** C3LI teacher로 학습한 NN과 A1 teacher로 학습한 NN을 같은 A1 검색기로 비교한 결과는 14승 18패였다. 같은 새 NN에 C3LI를 붙였을 때의 57승 7패를 학습 개선으로 해석하지 않는다. S5의 전 게임 전이 스트레스에서는 프로젝트 Go 규칙하의 비동일 모델 비교가 3승 93패 16미종료였다.

**다음 개발은 상태·판정 계약 → 학습 검증 → evaluator에 따른 계산 제어 순서로 진행한다.** 이력 feature 유실, Go 종료 판정 불일치, D4 validation leakage, 미종료와 동일 모델 비교가 실제 발견됐다. 새로운 목적함수·계산 구매 정책을 확대하기 전에 이 측정과 학습 기반을 고쳐야 한다. 구체적인 완료 조건은 [NEXT_AFTER_INTERIM150.md](NEXT_AFTER_INTERIM150.md)에 정리했다.

이 문서의 성적과 비용은 **implementation-verified / numerically checked** 범위의 유한한 실험 관측이다. 보편적 우월성, 외부 엔진과 동등한 기력, 학습 개선의 일반성은 **unresolved**다. 미래 개발 항목은 아직 구현하지 않았다.

## 2. 무엇을 후보와 baseline으로 삼았는가

저장소에는 전 게임에서 승격된 단 하나의 incumbent가 없었다. 실행 전 [DRIFT.json](DRIFT.json)과 [FREEZE.json](FREEZE.json)으로 역할을 고정했다.

| 대상 | 실제 역할과 사용 범위 |
|---|---|
| C3LI | 원래 A1 anchor + meta_cert23, Gomoku7 root certificate, strict budget lock 및 internal decided-leaf 요소를 유지한 기존 controller. full C3LI 검사는 기존 p2bench 경로에서 수행했다. |
| 원 A1 | 원래 arm_cfg/A1_legacy_base를 복원한 대조군. 최근 generic B를 A1의 대체물로 사용하지 않았다. |
| plain PUCT | 별도의 baseline search profile. A1 및 PUCT 모두 같은 evaluator를 공유하는 검색 비교에 사용했다. |
| generic_meta23_subset | 기존 정상 session API에서 사용 가능한 controller 부분 전이. Gomoku7에서도 root certificate 전체를 경유하지 않으므로 full C3LI로 부르지 않는다. |
| B, S5, BA, EA, XA | 기존 학습 레시피. B/S5 및 EA/XA를 같은 native B 검색기 아래 비교하여 학습된 파라미터의 효과를 검사했다. |
| Origin150 Q / V / LE / PR | Q는 대부분 B의 alias이며 S5는 원래 Gomoku7에 한정됐다. V의 비활성 gate는 null이다. LE는 기록·소비 비용 후보이고 PR는 root 수준의 제한된 후보다. 이들을 새 범용 playing policy로 바꾸지 않았다. |

검색 효과는 같은 NN으로 controller만 바꿔 측정하고, 학습 효과는 같은 검색기로 NN만 바꿔 측정했다. 두 요소를 함께 바꾼 조건은 별도의 보조 결과다. 전체 게임의 승수를 하나로 합쳐 “QUARTZ의 승률”로 보고하지 않는다.

## 3. 실행 범위와 통계 단위

[PLAN.json](PLAN.json), [LOCKED_JOBS.json](LOCKED_JOBS.json), [NN7_PLAN.json](NN7_PLAN.json), [GENERIC_STATEFUL_PLAN.json](GENERIC_STATEFUL_PLAN.json), [EXTERNAL_STATEFUL_PLAN.json](EXTERNAL_STATEFUL_PLAN.json)에 모델, 초기 상태, seed, 예산, 비교 상대와 실패 처리를 동결했다. 실행 기록과 hash의 최종 대조는 [RESULTS.json](RESULTS.json), 표 형식은 [SCORECARDS.csv](SCORECARDS.csv)에 있다.

| 실행 묶음 | 실제 기록 수 | 용도 |
|---|---:|---|
| 고정 checkpoint controller 비교 | 384 | full C3LI 대 원 A1/PUCT, cap·병렬·저예산 대조 |
| 동일 arm null | 16 | 대조 경로 대칭 확인 |
| teacher self-play | 64 | 실제 NN7 학습 데이터 생성 |
| 23개 native 설정의 학습 후 대국 | 736 | S5/B, XA/EA |
| 새 NN7 학습 후 대국 | 192 | 검색 효과와 학습 효과 분리 |
| stateless 전송 진단 | 144 | 이력 유실 경로의 결과 보존; 승격 근거에서 제외 |
| stateful 부분 전이 | 144 | 이력 보존 후 기존 generic controller 평가 |
| 기존 외부 playing engine 대국 시도 | 80 | Stockfish, GNU Go, Rapfi |
| OpenSpiel 기존 TTT minimax 상대 | 8 | 독립 판정기가 일치한 완결 수순; 종료 응답 검사 오류 별도 보존 |
| 최종 합계 | **1,768** | 서로 독립인 1,768개 기력 표본을 뜻하지 않음 |

실제 학습은 **230회 native MLP + 4회 NN7 = 234회**다. Native 230회는 164개의 서로 다른 파라미터 hash를 만들었다. 학습을 실행했다는 사실과 결과 모델이 서로 다르다는 사실을 구별한다. Native 대국에는 동일 파라미터끼리 비교한 96판이 포함되며 모두 미종료였다. 비동일 모델 결과에서 분리했다.

### 게임 범위

| Family | 기존 native 설정 | 실제 native 학습·대국 | 외부 상대 |
|---|---|---|---|
| TTT | tictactoe | 수행 | OpenSpiel 기존 solver 상대 8판 수행 |
| Gomoku | 7, 9, 15 free/std/omok/renju/caro, rapfi15 | 8개 설정 수행 | Rapfi free/std 수행 |
| Chess | chess, chess960 | 2개 설정 수행 | Stockfish 수행 |
| Go | 5 CN; 9/13/19 각각 CN/JP/KR | 10개 설정 수행 | GNU Go 9/13/19 CN/JP 수행 |
| C4 | gravity_connect4 | 수행 | Pons: 기존 native arbitrary-history 상대 대국 API 없음 |
| Hex | hex5 | 수행 | MoHex: 기존 native arbitrary-history 상대 대국 API 없음 |

총 **6 family, 23개 기존 native 설정**이다. 서로 비슷한 rule variant를 독립적인 게임 도메인으로 세지 않는다. 18개 설정에는 기존 native server의 stateful controller 대국 경로가 있고, 나머지 5개 설정은 원래 고정 native arena로 학습 후 대국을 수행했다.

OpenSpiel의 기존 replay/minimax/reference 경로를 재사용하여 TTT 상대 8판을 별도 동결 계획 아래 실행했다. C4/Hex 상대 대국은 위 native 인터페이스 제약을 공유한다. GNU Go의 KR 규칙, Rapfi의 Omok/Caro 설정 및 Renju 금수 판정은 동등한 규칙 계약이 고정되어 있지 않아 외부 상대 승률을 만들지 않았다. KataGo는 기존 엔진 목록에서 발견되지 않았다. 따라서 “모든 가능한 외부 엔진에서 full C3LI가 평가됐다”고 주장하지 않는다.

### 점수와 미종료

완료 대국에 대한 점수는 다음과 같다.

$$S_{\rm completed}=\frac{W+\tfrac12D}{W+D+L}.$$

예정된 $N$개 기록 중 미확정 결과가 $U$개일 때, 기록된 이 고정 패널 자체의 최악·최선 범위는 다음과 같다.

$$\left[\frac{W+\tfrac12D}{N},\;\frac{W+\tfrac12D+U}{N}\right].$$

이는 **신뢰구간이 아니다**. 미래 opening이나 seed의 불확실성을 나타내지 않는다. 미종료를 draw로 바꾸지 않았으며 score disagreement와 runtime failure도 승패로 대입하지 않았다.

고정 NN7 본 검사는 8개 opening cluster를 여러 checkpoint·cap에서 재사용한다. 새 NN7의 192판도 별도의 같은 8개 opening과 두 optimizer seed를 공유한다. Native 고정 arena는 기존 코드에 포함된 4개 opening cluster를 두 학습 seed에서 재사용한 재현 스트레스다. Generic과 외부 각 설정에는 두 opening과 색 교환만 있다. 승수의 큰 합계로 이 작은 독립 상태 수를 가리지 않았다.

## 4. 고정 NN7: full C3LI의 검색 효과

아래는 양쪽 같은 checkpoint, 직렬, 요청 cap 64에서 **C3LI 대 원 A1**이다. NN 비율은 후보의 실제 physical NN rows/move를 A1의 값으로 나눈 것이다.

| Checkpoint | C3LI 승–패 | 완료 점수 | NN rows/move 비율 |
|---|---:|---:|---:|
| NN7_41 | 15–1 | 0.9375 | 0.5672 |
| NN7_101 | 15–1 | 0.9375 | 0.3587 |
| NN7_211 | 16–0 | 1.0000 | 0.4915 |
| X1 | **8–8** | **0.5000** | **0.4979** |

같은 cap의 plain PUCT 상대는 순서대로 16–0, 15–1, 16–0, 9–7이었다. Cap 16에서도 앞 세 checkpoint의 이득은 관측됐지만 X1은 A1과 PUCT 모두에 8–8이었다. 여러 모델의 결과는 독립적인 opening 표본이 아니다.

기존 병렬 경로의 cap 64 대 A1에서는 15–1, 16–0, 16–0, **6–10**이었다. 이때 nominal cap 64는 엄밀한 실제 소비 상한이 아니었다. 관측된 일부 결정은 65–67 iterations였으며 이를 숨기지 않고 실제 비용에 포함했다. 원래 병렬 코드를 바꾸어 결과를 다시 만들지 않았다.

C3LI@64 대 더 저렴한 A1@32는 16–0, 15–1, 16–0, 11–5였다. 하지만 NN 비용 비율은 각각 1.0625, 0.7483, 1.0373, 0.7354였다. 첫째·셋째 모델에서는 더 싼 대조군보다 NN을 더 사용했다. 따라서 모든 비교를 “절반 비용으로 우월”로 표현할 수 없다.

Null은 각 checkpoint에서 2–2였다. Locked/null/teacher의 464판은 독립 legal replay와 최종 승패 검사를 통과했다. 총 3,549 moves, physical/logical NN rows 106,909가 일치했다. 자세한 비용·입력 identity·병렬 cap 초과는 [AUDIT_LOCKED.json](AUDIT_LOCKED.json)에 있다.

비용 비율은 서로 다른 수순으로 진행된 실제 대국에서의 move당 비용이다. 동일 상태를 고정했을 때의 반사실적 계산 절약량과 같지 않다. CPU와 wall time은 공유 호스트의 관측값이며 별도의 격리 latency 성능으로 승격하지 않았다.

## 5. 실제 새 NN7 학습과 이후 대국

### 실행한 학습

원래 X1 evaluator를 사용한 A1@32 및 C3LI@32가 각각 32개의 teacher self-play를 생성했다. Opening/color 쌍마다 정책 예제 수를 맞춰 teacher마다 196개 행을 사용했다. 색 교환에 따른 결정론적 중복 때문에 이는 **고유 상태 98개, 고유 trajectory 16개**였다.

기존 exit_train.py를 그대로 사용해 64 filters·4 blocks의 AlphaZeroNet을 AdamW, lr 0.001, batch 256, 8 epochs로 학습했다. 두 초기화 seed 15171·15181 각각에서 두 teacher를 비교하여 총 네 모델을 실제 만들었고, 각각 48 optimizer updates를 실행했다. 같은 seed의 초기화와 예제/update 수를 맞췄다. Teacher가 방문한 상태와 target 분포 전체는 동일하지 않으므로 실제 end-to-end 학습 경로의 비교다.

기존 trainer는 D4 augmentation을 먼저 수행한 뒤 임의 validation split을 만든다. 분석한 validation orbit 전부가 training에 겹쳤다. 따라서 validation loss 감소에 일반화 근거를 부여하지 않았다. 이번에는 평가를 위해 학습 알고리즘을 수정하지 않았으며, 후속 우선순위에 split-before-augmentation을 명시했다.

학습 뒤에는 teacher 및 본 locked opening과 분리된 D4-distinct 8개 opening에서 cap 64 대국을 실행했다. 모든 역사적 데이터와의 완전한 독립성을 주장하지 않는다.

### 검색 효과와 학습 효과

| 고정한 것 / 바꾼 것 | 승–패 | 점수 | NN rows/move 비율 |
|---|---:|---:|---:|
| 같은 새 NN / C3LI 대 A1, 네 NN 합계 | **57–7** | 0.8906 | 0.3769 |
| 같은 새 NN / C3LI 대 plain PUCT, 네 NN 합계 | **59–5** | 0.9219 | 0.3692 |
| 같은 A1 검색 / C3LI-teacher NN 대 A1-teacher NN | **14–18** | **0.4375** | **1.0336** |
| C3LI-teacher NN+C3LI 대 A1-teacher NN+A1 | 24–8 | 0.7500 | 0.3741 |

첫 두 줄은 새 작은 evaluator에서도 검색 경로의 이득이 관측됐음을 뜻한다. 셋째 줄이 학습 효용에 더 직접적인 비교이며 우세를 보이지 않았다. 넷째 줄은 검색과 학습을 함께 바꾸었으므로 검색 효과가 학습 부족을 가릴 수 있다. 이를 학습 향상의 증거로 대체하지 않는다.

192판의 1,308 moves를 독립 replay로 확인했고, model/checkpoint, 입력 및 학습 log hash가 선언된 값과 일치했다. [NN7_ANALYSIS.json](NN7_ANALYSIS.json)은 opening/seed별 성적과 탐색적 cluster 분석을 보존한다. 일부 조건부 interval이 축퇴하더라도 미래 seed의 불확실성이 0이라는 뜻은 아니다.

## 6. 23개 설정의 실제 native MLP 학습

원래 데이터·분할·모델·목적함수·export를 유지하고 **23 설정 × 5개 arm × 2 seed = 230회** 학습했다. 모든 fit에서 파라미터가 초기화 값으로부터 바뀌었고 기록된 학습 곡선은 유한했다. 각 fit은 48 updates다. B/S5는 SGD 0.08, BA/EA/XA는 Adam 0.01 및 기존 보조항을 그대로 사용했다. 새 하이퍼파라미터 탐색이나 결과를 보고 모델을 고르는 과정은 없다.

실제 학습된 모델을 원래 hetero149 및 hetero150 arena의 동일 native B 검색(cap 16)에 넣어 S5/B와 XA/EA를 비교했다. 총 736판, 34,868 moves, 581,126 native MLP calls가 기록됐다. 이 대국은 기존 compiled opening 패널의 재현이며 새로운 prospective 상태 검정은 아니다.

다음은 동일 파라미터 비교 96판을 제외한 결과다. 표 순서는 **승 / 무 / 패 / 미종료**다.

| Family | S5 대 B | XA 대 EA |
|---|---:|---:|
| TTT | 4 / 8 / 4 / 0 | 7 / 2 / 7 / 0 |
| Gomoku | 65 / 0 / 63 / 0 | 58 / 0 / 70 / 0 |
| Chess | 5 / 0 / 9 / 18 | 8 / 2 / 8 / 14 |
| Go | **3 / 0 / 93 / 16** | 40 / 0 / 25 / 47 |
| C4 | 7 / 1 / 8 / 0 | 7 / 0 / 9 / 0 |
| Hex | 6 / 0 / 10 / 0 | 8 / 0 / 8 / 0 |

Go19의 각 비교 48판씩은 파라미터가 동일했고 전부 미종료라 위 표에서 제외했다. XA의 완료된 Go 점수 40/65만 보고 개선을 승인할 수 없다. 미종료 47판을 포함한 고정 패널 점수 범위는 0.3571–0.7768이다. S5의 Go 범위는 0.0268–0.1696으로, 이 패널에서는 미종료를 전부 승리로 처리해도 열세다.

원래 S5의 배포 범위가 전 게임이었다고 해석하지 않는다. 이 검사는 가능한 범위로 강제로 전이했을 때의 스트레스다. S5의 일부 유용한 학습 요소를 폐기할 근거도 아니다. 다음 개발에서는 게임별 실패를 정책·가치·데이터 분포 차이로 분해하고 별도 대국 기준을 적용해야 한다. 이는 후속 제안이며 이번에 그 분해 연구를 수행하지 않았다.

Go 수치는 프로젝트의 규칙 및 종료 판정하의 결과다. 아래 외부 scoring 불일치 때문에 실제 국제 규칙의 Go 기력으로 곧바로 일반화할 수 없다.

## 7. 이력 유실과 stateful controller 전이

처음 사용한 stateless board/FEN 재구성은 native feature의 recent moves·board history·Go history를 보존하지 못했다. 이를 단순 부동소수점 오차로 처리하거나 허용오차를 늘리지 않았다. 이 경로로 실행한 144판과 사전 실패 기록을 [TRANSPORT_FINDING.json](TRANSPORT_FINDING.json)에 남겼으며 최종 controller 승격 데이터에서 분리했다.

기존 session open/step API를 사용해 실제 초기 상태부터 수순 전체를 적용하면 기록된 학습 root와 **float32 byte identity, max_abs=0**를 회복했다. Generic 검증은 17개 설정 × 양쪽 arm = 34개 root 호출이며 Chess960은 대국 중 native 상태·typed action 검사를 받았다. 외부 전송에도 별도 9개 archived root가 일치했다. 원래 1e-6 기준은 완화하지 않았다.

상태는 보존하되 결정마다 MCTS를 새로 만든다. Tree reuse나 새 알고리즘은 추가하지 않았다. Session open/replay/update의 0-iteration root callback도 실제 NN 계산으로 세어 search와 transport 비용을 따로 기록했다.

| Family | 승 / 무 / 패 / 미종료 | 완료 점수 | 고정 패널 미확정 범위 | NN/move 비율 | 총 CPU/move 비율 |
|---|---:|---:|---:|---:|---:|
| TTT | 3 / 3 / 2 / 0 | 0.5625 | 0.5625–0.5625 | 0.483 | 1.115 |
| Gomoku | 32 / 0 / 16 / 0 | 0.6667 | 0.6667–0.6667 | 0.681 | 1.074 |
| Chess | 7 / 2 / 0 / 7 | 0.8889 | 0.5000–0.9375 | 0.918 | 1.113 |
| Go | **29 / 0 / 37 / 6** | **0.4394** | **0.4028–0.4861** | **0.801** | **1.413** |

총 144판 중 131판이 종료했고 13판은 horizon에서 중단됐다. 모든 값은 **generic_meta23_subset**의 부분 전이 결과이며 Gomoku7도 full C3LI가 아니다. Stateless와 stateful 결과는 같은 패널의 전송 민감도 검사로 취급하고 새로운 독립 표본처럼 합치지 않는다. Gomoku7은 경유하는 certificate 경로도 다르므로 순수 history-only ablation이라고 부르지 않는다.

Go에서는 NN 호출이 약 20% 줄었지만 총 CPU/move가 약 41% 늘고 점수는 낮았다. 미종료 여섯 판을 전부 후보 승리로 간주해도 이 고정 패널의 점수는 0.4861이다. 이 조건에서는 “NN을 덜 쓰므로 전체 계산 제어가 유리하다”는 추론이 성립하지 않는다. 비용이 작은 MLP와 controller·전송 overhead의 관계를 후속 제어 조건에 반영할 필요가 있다.

Chess의 dense policy alias 의미는 직접 SmallNet과 같지 않다. 같은 가중치를 쓰는 양쪽 arm의 전송 변형이며 모든 native evaluator에 대한 정확한 예측 등가성을 주장하지 않는다. Omok/Renju의 독립 금수 oracle도 없다. 이 제한은 [RESULTS.json](RESULTS.json)의 limitations에 남겼다.

## 8. 실제 외부 엔진 대국

기존 B1507 NN을 공유하는 native baseline과 generic controller 전이를 각각 같은 외부 상대·opening·색에 붙였다. Native cap 16, Stockfish 요청 512 nodes, GNU Go level 1, Rapfi 100 ms였다. 외부 엔진과 native의 계산량이 같다는 설계가 아니다. 동일 외부 상대 앞에서 두 native arm이 얼마나 달라지는지 보는 저예산 스트레스다.

| 외부 상대 | Native baseline | Generic controller 전이 |
|---|---|---|
| Stockfish: Chess/960 | 0승 8패 | 0승 8패 |
| Rapfi: 15 free/std | 0승 8패 | 0승 7패, 외부 runtime failure 1 |
| GNU Go: 9/13/19 CN/JP | 0승 8패, 미종료 14, 점수 판정 불일치 2 | 0승 8패, 미종료 16 |

**위 세 playing engine에 대한 80판에서 검증된 native 승리는 0판이다.** 이 80개 기록은 판정상 패배가 일치하는 terminal 47, score disagreement 2, horizon 미종료 30, 외부 runtime failure 1로 나뉜다.

원시 기록에 승리로 나온 다음 두 Go 판은 승리에서 제외했다.

| 대국 ID | Project referee | GNU Go |
|---|---|---|
| go9_cn_o0_white_baseline | White +4.5 | Black +73.5 |
| go9_jp_o0_white_baseline | White +5.5 | Black +72.5 |

두 기록의 최종 보드와 53-ply 수순은 같아 독립적인 두 사건도 아니다. Terminal Go 18판의 점수차 수치는 모두 달랐고 그중 16판만 승패 부호가 일치했다. Project area/territory 계산과 GNU Go의 dead-stone/adjudication 계약 차이를 해소해야 한다. Go receipt의 native_wdl은 Python project referee가 native 측 결과를 평가한 값이며 별도로 확인한 Rust 최종 점수가 아니다.

Rapfi 한 건은 ply 4에서 외부 프로세스 SIGABRT와 glibc pthread assertion으로 중단됐다. 추가 원인을 단정하지 않았으며 기권패로 치거나 재시도하지 않았다. Chess/960의 235개 native 선택 후 FEN과 510개 typed mapping 검사는 일치했지만, 이 작은 표본으로 모든 Chess960 castling을 증명하지 않는다.

외부 패널의 native physical NN rows는 **47,754 = search 42,000 + transport 5,754**다. Baseline과 candidate의 episode 길이·미종료·runtime failure가 달라 원시 총 호출 비율을 효율 향상으로 해석하지 않았다. Stockfish의 실제 응답은 요청 512보다 큰 512–600 nodes도 있었다. Serial stdio 경로의 benchmark_safe=false와 공유 호스트 실행을 그대로 기록하고 wall-time 속도 우월성 주장을 제외했다.

상세한 원본/조정 분류, 소스 identity, 외부 엔진 출력은 [EXTERNAL_AUDIT.md](EXTERNAL_AUDIT.md), [EXTERNAL_AUDIT.json](EXTERNAL_AUDIT.json)에 있다.

### 8.1 OpenSpiel TTT: 완결 수순의 별도 판정

B07에서 별도 게시한 [OPENSPIEL_PLAN.json](OPENSPIEL_PLAN.json)에 따라 기존 두 opening [0,5], [2,1], 양쪽 native 색, baseline과 generic_meta23_subset의 **8판을 한 번씩** 실행했다. 기존 external150.py의 replay/minimax 함수와 OpenSpiel 2.0.2를 그대로 사용했다. 기존 TTT NN을 공유했으며 추가 학습은 하지 않았다.

| Native arm | 승 / 무 / 패 | 점수 | 필승 X 기회의 승리 전환 | 실제 NN rows |
|---|---:|---:|---:|---:|
| Baseline | 1 / 0 / 3 | 0.250 | 1 / 2 | 114 = search 89 + transport 25 |
| Generic meta23 subset | 1 / 1 / 2 | 0.375 | 1 / 2 | 62 = search 36 + transport 26 |

두 opening은 이미 X에게 minimax 가치 +1, O에게 -1인 상태였다. 기존 대국 중 저장된 exhaustive helper의 값에서 확인했다. 따라서 native-X 승리는 필승 opening을 전환한 결과이며 빈 보드에서 최적 상대를 이겼다는 뜻이 아니다. 두 arm 모두 필승 기회 두 개 중 하나만 승리로 전환했다. [2,1]에서 X로 둘 때 둘 다 첫 action 0으로 필승을 버렸고, 이후 baseline은 패하고 candidate는 무승부를 유지했다. 차이는 한 paired cell에 한정된다.

이 패널에는 중요한 실행 분류 제한이 있다. 새 benchmark runner가 마지막에 정상 native session의 terminal 응답을 null로 기대했으나, 원래 API는 terminal에서도 JSON 객체를 반환한다. 따라서 **원시 8건은 모두 RULE_INCOMPATIBLE로 기록됐고 이를 고치거나 재대국하지 않았다.** 저장된 모든 수순은 끝까지 진행됐고 OpenSpiel과 기존 local TTT referee의 합법성·terminal returns가 일치했으므로 별도로 **TERMINAL_REFEREE_ADJUDICATED** 결과를 산출했다.

Native의 실제 마지막 응답 본문은 저장되지 않았다. Native terminal 자체의 독립 인증은 unresolved이며, 마지막 NN callback이 없다는 사실로 이를 대신하지 않았다. 기록된 86개 OpenSpiel/local 규칙 확인, 17개 native root-feature 및 physical/logical callback 확인은 일치했다. 총 native NN rows는 176이다. 이 결과는 프로토콜 오류가 없는 일괄 PASS도 아니고, 추가 독립 opening을 확보한 검정도 아니다.

[OPENSPIEL_ANALYSIS.md](OPENSPIEL_ANALYSIS.md)와 [OPENSPIEL_ANALYSIS.json](OPENSPIEL_ANALYSIS.json)에 원본/별도 판정, opening 가치, 저장된 값에서 유도한 regret, exact source와 receipt hash를 보존했다. 추가 minimax 질의나 게임을 실행하여 결과를 보완하지 않았다.

## 9. 실패 분류와 원래 연구 동기의 보존

| 종류 | 실제 관측 | 처리 |
|---|---|---|
| 전송·구현 의미 | stateless 입력에서 history feature 유실 | 원본 진단 보존, 기존 session으로 실행 경로 수정, byte identity 확인 |
| 판정·규칙 계약 | Go 외부 점수 불일치 | 두 purported win 미채점, 규칙 해결을 최우선으로 올림 |
| 실험 설계·학습 검증 | D4 split leakage, 중복 teacher 상태, 동일 model alias | 일반화 근거 제외, 고유 상태와 파라미터 hash 분리 |
| 알고리즘 성능 관측 | S5 Go 열세, X1 조건 의존, generic Go CPU 증가 | 해당 범위에 귀속, 범용 승격 보류 |
| 실행 환경 | 초기 Torch interop setter 중복, Rapfi abort | 초기 import 오류는 fit 이전에 실행 glue에서 수정; Rapfi는 미채점 실패 유지 |
| 벤치마크 프로토콜 검사 | OpenSpiel 대국 후 native terminal=null이라는 잘못된 가정 | 원시 오류 8건 유지; 완결 합법 수순의 referee-adjudicated WDL을 별도 분석; native 종료 본문은 unresolved |
| 외부 연결 | C4/Hex arbitrary-history query 부재, 일부 규칙 불일치 | 제한을 명시, 새 엔진 기능을 개발하지 않음 |
| 이론적 불가능성 | 이번 실험에서 증명한 내용 없음 | no-go로 확대하지 않음 |

[DRIFT_FINAL.json](DRIFT_FINAL.json)은 최종 단계에서 최초 anchor hash, 원 소스·가중치 동결과 이번 변경 범위를 다시 확인한다. Drift watchdog는 최초 문서의 실제 Git object를 읽고 hash를 고정했다: 7241ad0c의 THESIS, 15f3a198의 CONTROLLER_NOTES, 3bcaa435의 thermodynamic MCTS proposal. 현재 비교도 다음 원칙을 유지한다.

- 게임마스터의 메타인지 역할인 별도 controller와 내부 MCTS를 구별한다.
- 판단 기준은 실제 결정 품질과 전체 계산 비용이다.
- 동일 evaluator 대조로 검색 효과를 분리한다.
- 정보이론·비평형 통계물리의 큰 틀을 유지하되 이번 기록으로 실제 물리적 entropy production을 측정했다고 주장하지 않는다.
- 인간 GM의 signature를 임의의 성능 목표로 바꾸지 않는다.
- Exact certificate와 경험적 N/W를 같은 증거로 합치지 않는다.

이번 결과는 원래 구상의 포기가 아니라 구현과 측정 사이의 간격을 식별한 것이다. 다음 단계에서 상태·관측·비용이 실제 엔진 의미와 맞도록 해야 한다.

## 10. 수정한 다음 개발 순서

1. **상태와 평가기 입력 계약:** 학습·reference·대국의 동일 상태를 같은 feature로 표현한다. 기존 stateful 경로를 기준으로 삼고 Chess action alias와 Chess960의 규칙을 분리 검증한다.
2. **Go 종료 판정:** 보존한 두 승패 반전 수순에서 dead-stone·scoring·분쟁 처리 의미를 맞춘다. 현재 불일치를 가진 채 외부 기력 개선을 승인하지 않는다.
3. **학습 효용 검증:** 원상태/게임 단위로 분리한 뒤 D4 augmentation을 적용한다. 같은 초기화·고유 예제 수·optimizer 업데이트 아래 같은 검색기로 새 모델을 비교한다.
4. **조건부 계산 제어:** C3LI의 evaluator별 quality와 physical NN/CPU 비용을 함께 평가한다. 원래 P2의 비열등 마진과 비용 정의를 유지하고 새 독립 opening 패널을 동결한다.
5. **S5의 범위 제한:** 전 게임 일괄 전이는 보류한다. Go 실패와 Gomoku 중립 결과를 분리하여 정책·가치 요소의 후속 통제 실험을 설계한다.
6. **이질적 대국의 종료와 연결:** 큰 Go/Chess의 horizon과 동일 모델 중복을 해결하고 Pons/MoHex 연결에 필요한 native arbitrary-history 인터페이스를 후속 개발 항목으로 둔다. OpenSpiel TTT처럼 초기 상태의 정확한 가치가 알려진 경우에는 유리한 시작 상태의 승리와 새로 확보한 결정 품질을 구별한다.
7. **그 뒤 직접 결정·계산 구매 연구 재개:** Origin150의 L151/A151 후속과 mutation을 재개한다. 기존 실패 후보의 유용한 요소를 보존하되 이번 평가 결과로 즉시 새 목적이나 가중치를 튜닝하지 않는다.

MathHarness150의 SHA는 **896c7ed1fa3c43a2f6172f4cda916559614e1f9adbf3ad6b06a27cf63f9a513f**이며 이번에는 변경하지 않았다. 최신 요청이 평가용 동결이므로 앞선 연구 루프의 “단계마다 가중치 업데이트”를 이번 벤치마크에 적용해 test 결과로 후보를 움직이지 않았다. 후속 재개 시 family·evaluator·비교 역할별 근거를 구분하고 alias·재현·실패·미종료에 중복 credit을 주지 않는 원칙을 적용한다.

## 11. 재현·게시·백업

평가한 binary SHA-256은 **c44dc7e09d56d935e0bef5269f81e0e29daa46cd98a7cc3342ba605ef51d271a**다. 원 소스 checkout과 보호한 learner/controller 파일 및 기존 가중치의 hash를 확인했다. 원래 binary를 재사용했으며 새로운 Rust build나 전체 regression suite를 돌렸다고 주장하지 않는다.

최종 산출물은 다음과 같이 연결된다.

- [RESULTS.json](RESULTS.json): 전 실행 기록, 각 비교 점수·비용·제한·hash.
- [SCORECARDS.csv](SCORECARDS.csv): 설정별 및 family별 표.
- [benchmark_summary.png](benchmark_summary.png): 주요 검색·학습·비용 결과.
- [NEXT_AFTER_INTERIM150.md](NEXT_AFTER_INTERIM150.md): 수정한 개발 우선순위와 완료 조건.
- [FREEZE.json](FREEZE.json), [ORCHESTRATION_REVISIONS.json](ORCHESTRATION_REVISIONS.json): 동결과 benchmark glue 수정의 정확한 범위.
- [STAGES.jsonl](STAGES.jsonl): 단계별 작업 기록.
- [common.py](common.py): commit, delta bundle, SHA 객체 백업, push 및 remote readback.
- [verify_backup.py](verify_backup.py): 최종 격리 복원과 CAS·모델·원격 identity 확인 절차.

Benchmark 전용 branch에 단계별 commit/push를 수행한다. 각 단계 백업은 BASE를 prerequisite로 하는 누적 delta bundle과 run 파일의 내용 hash 객체로 구성된다. 다음 단계의 bundle·manifest·원격 SHA 및 이전 데이터 객체를 검증한 뒤 이전 중복 누적 bundle만 제거한다. 이전 연구의 백업과 유일한 증거 객체는 삭제하지 않는다.

최종 복원은 BASE를 가진 격리 bare 저장소에 최종 delta bundle을 적용하여 HEAD/tree를 확인하는 범위다. 독립적인 전체 OS·환경 재설치나 모든 Git 역사에 대한 단독 full backup이라는 뜻은 아니다. 기존 Origin150 백업과 원격 BASE를 prerequisite로 명시한다. 로컬 Dropbox 경로에서 백업 bytes와 복원을 검증하지만 Dropbox 서버까지의 동기화 완료는 별도로 확인하지 않았다. 마지막 게시 SHA와 복원 readback은 최종 응답 및 백업의 FINAL_READBACK.json에 기록한다.
