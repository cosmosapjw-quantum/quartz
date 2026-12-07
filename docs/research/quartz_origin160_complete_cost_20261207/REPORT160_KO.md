# Quartz Origin160 연구 보고서 — 반복 전체 비용, 조기 종료 학생의 폭 frontier, root-minimum 계약

작성일: 2026-12-07 (KST). 브랜치 `research/quartz-origin160-complete-cost-20261207`, 부모 Origin159 최종
HEAD `f7d048d3…`. 원 저장소와 Origin159 기준 worktree는 변경하지 않았고, 모든 작업은 독립 연구 worktree
(`quartz_origin160_complete_cost_20261207`)와 별도 run 디렉터리(`quartz_origin160_complete_cost_run_20261207`)
에서 수행했다. 실행 환경: 사용자 워크스테이션(24 logical CPU, NVIDIA GeForce RTX 3070)의 Desktop Commander
셸. claude-science 원격 샌드박스는 연결이 끊겨 있어 쓰지 않았다. 그림과 이식용 패키지는 클라우드 컨테이너에서
게시된 브랜치의 파일로 만들었다.

## 0. 이번 회차의 질문

NEXT160은 다섯 방향을 넘겼다: E(값 동일 특징 비용 절감), F(크기–품질 frontier와 데이터 크기 sweep, 조기
종료한 비교 기준), G(국소 도함수 없는 teacher 혼합 선택), H(N = 8 저예산 사전 온도), I(배포 기계의 regime 예산).
R01의 perf 측정에서 evaluator는 반복 CPU의 6.7%, 특징 부호화가 줄일 수 있는 몫은 약 3%였다. 그래서 E를
"결정을 바꾸지 않는 반복 전체 비용 절감"(E′ = package V)으로 고쳐 잡았다. 이것은 측정에 따른 교정이며
사명(완전한 유료 계산당 root 결정 품질)의 변경이 아니다. 원래 P2(Gomoku7 full-NN evaluation ≥ 30% 감축과
사전 등록 비열등성)는 별도 gate로 두었고 이번 회차의 어떤 결과도 P2로 승격하지 않았다.

## 1. 요약

* **반복 전체 비용(E′).** package V(deadline 시계 polling θ = ½, 영수증 시계를 생략한 fresh observer와 path-id
  root 판별, 결정적 interner hasher, 특징 bucket 표)는 10,304개 질의에서 Origin159와 결정이 비트 단위로 같았다
  (C02). 짝지은 교차 측정에서 N = 128 질의 CPU는 V off / V on = **1.450 [1.421, 1.480]**(31% 절감), 반복당 한계
  비용 비는 1.723 [1.592, 1.864]였다(C05). 사전 등록 구간 [1.10, 1.35]보다 커서 예측 (i)은 위쪽으로 반증됐다.
* **같은 CPU의 대국.** 수당 같은 CPU에서 같은 모델(상속 h = 32)끼리 V on이 V off를 **0.574 [0.545, 0.602]**로
  이겼다(1,692판 완료, C09). 같은 CPU의 typed regret 차이는 폭 2, N = 32에서만 구간이 0을 벗어났다
  (−0.0165 [−0.0305, −0.0030], C05).
* **폭과 데이터(F).** calibration 조기 종료를 하면 held-out 손실 순서가 폭 32 < 16 < 8 < 4 < 2로 뒤집힌다(C04).
  이 기준 앞에서 작은 학생은 N = 32 test typed regret에서 0.003–0.008 뒤지고 N = 128에서는 차이가 없다. 행을
  2,048에서 4,096으로 늘려도 두 격차는 줄지 않았다(C07). lane별 고정 순서 선택은 14/23 lane에서 작은 폭을 골랐고
  13/14가 held-out 검증을 통과했다. 고른 폭은 같은 CPU 대국에서 0.45 margin을 지켰다(0.520 [0.491, 0.549]).
* **teacher 혼합 선택(G).** 짧은 경로(10%, 25%) 격자 선택은 전체 일정 argmin과 22–43%만 일치했다(예측 (vii)
  반증, C04).
* **사전 온도(H).** 보정 root에서 고른 τ̂는 폭 2·32에서 1.0, 폭 8에서 0.8이었고 held-out에서는 효과가 없었다
  (C06). 예측 (v)의 앞부분(τ̂가 폭과 함께 증가)은 반증됐다.
* **root-minimum 계약(I).** 8,832개 CPU 예산 질의에서 초기화만 한 답이 0개, 모든 칸의 N_k/2 도달률 1.000이었다
  (Origin159: 79개, C08). deadline 제어기에서 첫 구간이 값싼 시뮬레이션 하나로 q̄를 정하는 결함이 드러났다
  (37/8,832 질의가 예산의 1.5배 초과, 최대 14.7배).
* **비용.** 과학 계산 21,543 CPU-s(native, R10 예측 26,345–33,275 아래)와 GPU 학습 1,424 s. 게시·백업 20회
  16.2 CPU-s(86 s wall), 복구 검사 0.9 CPU-s. Origin159(native 66,219 CPU-s)의 약 3분의 1이다.
* P2는 미해결이며 승격하지 않았다.

## 2. 기준선 재검증과 drift watchdog

- C01에서 브랜치, 부모 HEAD/tree, `BASE160 = PARENT160`, MathHarness159 SHA(`4804849c…`), Origin159 엔진
  계획과 실행 파일 SHA, Origin159 연구 디렉터리 무변경, R10 예측이 CPU 상한(40,000 CPU-s) 이내임을 확인했다
  (`C01_CHECK.json`, `CONTRACT160.json`).
- 20개 단계 모두의 입장(admission)에서 역사 anchor 3개(THESIS, CONTROLLER_NOTES, 열역학 MCTS 원 제안서)와
  skeleton ZIP/patch bytes를 원 commit의 blob과 대조했다. 20/20이 `protected_bytes: true`이다(`DRIFT160.jsonl`).
- Rust 소스 변경은 `memory152.rs`, `memory153.rs`, `memory154.rs`, `hetero139_nn.rs` 네 파일(+296/−7)이며
  모두 환경 변수 스위치 뒤에 있다. 스위치가 없으면 Origin159 프로그램이다. 내부 PUCT 선택식은 바꾸지 않았고
  사전 온도는 opt-in 실험 스위치로만 썼다. 단위(평가 횟수, CPU, bytes, 학습 손실, regret, 대국 강도)를 섞지
  않았고, CPU 절감·학생 결과·온도 효과 중 어느 것도 P2로 보고하지 않았다.
- 다른 사용자의 프로세스(pytest, r184, rustc, VS Code 등, load average 최대 58)는 멈추지 않았다. 시간 측정은
  모두 짝지은 교차 반복으로 했고 load average를 함께 기록했다.

## 3. 이론 루프 R01–R10 (모두 게시, 각 단계 Git commit·push·bundle·raw manifest)

| 단계 | 구성 | 점검 결과 |
|---|---|---|
| R01 | 반복 비용 분해(perf, 23 lane) | evaluator 6.7%, 커널(시계) 22.5%, TT 20.8%, 할당 13.2%, history 13.1%, 규칙 12.6%; κ_V 예측 1.228 |
| R02 | 결정 흐름 감사 lemma, V1–V4 동일성 | 시계 읽기 8회/평가(R01의 7회 정정), registry 연산 ⊆ {get, insert, capacity} |
| R03 | deadline polling m_j = max(1, ⌊½(B − e_j)/q̄_j⌋) | 모의실험: σ ≤ 0.5에서 per-iteration과 같은 정지·초과, polling 6–13회 |
| R04 | 고정 순서 폭 frontier + held-out 검증 | Origin159 자료로 lane 칸 80%, family 칸 83%가 δ 인증; 필요 cluster 중앙값 38 |
| R05 | 행 수 × 폭 × 조기 종료 설계 | 폭 32의 일반화 격차가 가장 큼(CE 격차 0.39) |
| R06 | 짧은 경로 격자 선택 | 96-step 끝점 부호 일치 78%, 내부 argmin 32/46 |
| R07 | 폭별 사전 온도 | CE 최적 τ*: 폭 2 1.09 … 폭 32 2.03 |
| R08 | root-minimum 계약, jitter 비율 | 반복 jitter p99 3.57, p99.9 8.09; Origin159 init-only 79개 설명 |
| R09 | MathHarness160 계정 | 새 문맥 11개, 충돌 0, KL 초과 최대 −0.0064 |
| R10 | 동결 계약과 계산 예측 | 예측 26,345–33,275 CPU-s(상한 40,000), GPU 1,546 s |

R10은 일곱 개 예측을 동결했다: (i) κ macro ∈ [1.10, 1.35], (ii) C02 panel에서 결정 동일, (iii) 조기 종료가 폭 32를
폭 2보다 더 돕는다, (iv) 폭 32 − 폭 2 held-out 손실이 2,048 → 4,096행에서 감소, (v) τ̂가 폭과 함께 증가하고 폭 2의
N = 8 결손은 남는다, (vi) init-only 0과 도달률 ≥ 0.95, (vii) T_s = 25%에서 짧은 경로 선택이 전체 argmin과 60% 이상
일치. 결과: (i) 반증(위쪽), (ii) 성립, (iii) 성립, (iv) 약하게 성립(−0.100 → −0.105), (v) 앞부분 반증·뒷부분 성립,
(vi) 성립, (vii) 반증.

## 4. 코딩 루프 C01–C10 (모두 게시, 각 단계 독립 점검 파일 포함)

**C01 — 기준 동일성과 실행 계약.** 브랜치, 부모 head/tree, BASE160 = PARENT160, MathHarness159 SHA,
Origin159 엔진 계획과 실행 파일 SHA, anchor 3개, Origin159 연구 디렉터리 무변경, R10 예측이 상한 이내임을 모두
확인했다. `CONTRACT160.json`에 R10 동결 설계, 단계 gate, 예측 7개, CPU 상한을 데이터로 적었다.

**C02 — native 스위치.** Rust 4개 파일(296줄 추가, 7줄 삭제). `QUARTZ160_POLL=deadline`,
`QUARTZ160_FAST=1`, `QUARTZ160_HASH=fx`, `QUARTZ160_FEATURES=table`, 묶음 `QUARTZ160_V=1`, 그리고
`QUARTZ160_PRIOR_TEMPERATURE=τ`, `QUARTZ160_ROOT_MINIMUM=1`. 스위치가 없으면 Origin159 프로그램이다. native
단위 시험 61개 통과(새 제어기 시험 3개 포함; 첫 실행에서 시험 하나의 기댓값을 잘못 더한 것을 같은 줄에서 고쳤고,
고친 소스로 다시 만든 실행 파일 SHA가 `fc33e4a1…`로 같았다). 동일성 panel: 23 lane × 16 root × N ∈ {32, 128} ×
{frozen h = 32, 폭 8}에서 기본값, V 스위치 각각, package V 모두 1,472/1,472로 선택 수·root 방문·root Q·반복·평가
횟수가 Origin159와 같았다. deadline polling은 고정 반복 검색에서 시계를 2번만 읽는다(기존 N + 1번).
τ = 2는 48개 중 31개 root의 방문 벡터를 바꿨고 τ = 1은 기본값과 같았다. 1 μs 예산에서 root-minimum은 48/48이
한 번 이상 시뮬레이션했다(기존 계약은 48/48이 초기화만).

**C03 — 데이터.** 새 seed로 lane당 2,048개 궤적 행(총 47,104행, 16,008판)을 만들었다. Origin159의 모든 행과
x256 키가 겹치지 않고(0개) train2 안에서도 반복이 없다. 512회 teacher는 package V로 돌렸다(C02로 결정 동일).
9,462 CPU-s(예측 8,836–15,766). calibration root 0–127의 2,048회 참조 2,944개, 763.5 CPU-s.

**C04 — 학생 학습(GPU).** 2,760개 학생 파일(폭 5 × 행 4 × {고정 200 epoch, 조기 종료} × seed 3 × 23 lane),
RTX 3070 1,423.7 s. 2,048행 고정 학생은 폭 2, 4, 16에서 Origin159 파일과 바이트가 같고(69/69), 폭 8, 32에서는
다르다(Origin159가 21개 모델 묶음으로 학습해 einsum 형태가 다름). 손실 표(6 family macro, test, CE + MSE):

| 폭 | 2,048행 고정 / 조기 종료 | 4,096행 고정 / 조기 종료 |
|---|---|---|
| 2 | 2.903 / 2.902 | 2.867 / 2.868 |
| 8 | 2.888 / 2.844 | 2.846 / 2.823 |
| 32 | 2.929 / 2.802 | 2.863 / 2.763 |

조기 종료는 폭 32를 0.127(2,048행)·0.100(4,096행) 낮추고 폭 2는 거의 바꾸지 않는다(예측 (iii) 성립). 조기 종료
후 순서는 모든 행 수에서 32 < 16 < 8 < 4 < 2이다. 폭 32 − 폭 2 차이는 −0.100(2,048) → −0.105(4,096)로, 데이터를
늘려도 줄지 않았다(예측 (iv) 약하게 성립). 짧은 경로 teacher 선택은 전체 일정 argmin과 폭 8에서 0.43, 폭 32에서
0.22–0.26만 일치했고, 폭 32에서 고른 α는 전체 일정 calibration 손실을 평균 0.08 nats 잃는다(예측 (vii) 반증).

**C05 — package V 시간과 같은 CPU 결정.** §1의 수치 외에 family별 κ(N = 128): chess 1.36, Connect4 2.11,
Go 1.25, gomoku 1.27, Hex 1.19, TicTacToe 1.71; 폭 2 1.37, 폭 32 1.53. 대조군 `mcts_demo159` / V off = 0.999
[0.987, 1.011]. 반복당 한계 CPU(폭 32, μs): Go 19×19 199.8 → 171.2, chess 31.3 → 21.6, Connect4 11.1 → 3.6.
이상치: Hex 5×5 폭 2에서 V on이 더 느렸다(N = 32 비율 0.33). 스위치별 진단으로 `QUARTZ160_FAST`가 원인이고
추가 CPU는 첫 시뮬레이션 전 진입 구간에 있다. 진입 구간은 질의마다 20 MB TT 예약을 할당하며 두 arm 모두
root에 따라 0.38–2.4 ms로 흔들린다. allocator·page-fault 상태가 원인일 가능성이 높고, 이번 회차에서는 해결하지
않았다. 같은 CPU panel(C(N) = V off의 N회 CPU 중앙값): 실제 사용 CPU/예산 평균 V off 1.024, V on 1.047.

| 폭, N | regret V on − V off | 95% 구간 |
|---|---|---|
| 2, 32 | −0.0165 | [−0.0305, −0.0030] |
| 2, 128 | −0.0098 | [−0.0235, +0.0037] |
| 32, 32 | +0.0024 | [−0.0147, +0.0195] |
| 32, 128 | −0.0072 | [−0.0186, +0.0049] |

**C06 — 사전 온도.** 보정 root에서 N = 8 macro regret이 가장 낮은 τ는 폭 2 1.0, 폭 8 0.8, 폭 32 1.0이었다.
τ > 1(평탄화)은 모든 폭에서 regret을 올렸다. 폭 8 τ = 0.8의 test 효과(Origin159 seed와 짝지음, τ = 1은
Origin159 평가 그대로): N = 8 +0.0001 [−0.0027, +0.0026], N = 32 +0.0006 [−0.0015, +0.0029], N = 128 −0.0005
[−0.0020, +0.0010]. 방향 H는 배포할 변경을 만들지 못했다.

**C07 — 조기 종료 학생의 폭 frontier.** C04의 조기 종료 학생(폭 2–32, 2,048·4,096행, seed 3개)을 package V로
N ∈ {32, 128}에서 calibration root 128개와 test root 256개로 평가했다. 기준은 같은 행 수·같은 정지 규칙·같은
seed의 폭 32이다. test root의 6 family macro typed regret 차이(폭 h − 폭 32):

| 폭 | 2,048행 N = 32 | 2,048행 N = 128 | 4,096행 N = 32 | 4,096행 N = 128 |
|---|---|---|---|---|
| 2 | +0.0084 [+0.0045, +0.0128] | +0.0001 [−0.0035, +0.0038] | +0.0076 [+0.0033, +0.0127] | +0.0001 [−0.0032, +0.0036] |
| 4 | +0.0043 [+0.0010, +0.0079] | −0.0021 [−0.0051, +0.0010] | +0.0054 [+0.0018, +0.0095] | −0.0006 [−0.0039, +0.0027] |
| 8 | +0.0073 [+0.0036, +0.0111] | +0.0008 [−0.0028, +0.0047] | +0.0047 [+0.0015, +0.0082] | +0.0022 [−0.0008, +0.0054] |
| 16 | +0.0034 [+0.0006, +0.0062] | +0.0024 [−0.0004, +0.0056] | +0.0026 [−0.0000, +0.0055] | −0.0009 [−0.0038, +0.0019] |

N = 32에서는 조기 종료한 폭 32가 모든 작은 폭보다 0.003–0.008 낫고, N = 128에서는 차이가 보이지 않는다. 행을
두 배로 늘려도 N = 32 격차(폭 2: +0.0084 → +0.0076)는 줄지 않았다. Origin159 M1(200 epoch 고정 학생, 같은
2,048행)에서는 폭 2 − 폭 32가 N = 32 +0.0024 [−0.0032, +0.0080], N = 128 −0.0039 [−0.0081, +0.0002]였다.
Origin159의 "작아도 같다"는 결론은 과적합한 폭 32를 기준으로 삼은 결과였다는 C04의 손실 결과가 결정 품질에서도
확인됐다.

calibration root에서 고정 순서(16 → 8 → 4 → 2, 두 예산 모두 one-sided 95% 상한 ≤ 0.010)로 고른 lane별 폭(4,096행):
폭 2가 8개 lane(chess, chess960, go13_kr, go19_cn, go19_jp, go9_cn, gomoku15_free, gomoku15_std), 폭 8이
3개(go9_kr, gomoku15_caro, rapfi15), 폭 16이 3개(go19_kr, go9_jp, gomoku7), 폭 32 유지가 9개였다. 작은 폭을 고른
14개 중 13개가 test 검증을 통과했고, 실패는 gomoku7(폭 16, N = 32 차이 +0.0108, 상한 0.0234)이다. gomoku7은 P2
lane이지만 이 결과는 P2 판정이 아니다. family 수준(lane 평균)에서는 chess, go, gomoku가 폭 2, 단일 lane family
(connect4, hex, tictactoe)는 폭 32였다. family 결론은 lane 평균에 대한 것이고, Go 10개 lane 중 3개는 단독으로는
폭 32를 유지한다(C07.md는 "8개 lane"으로 잘못 적었고 §7에 정정을 덧붙였다).

결함 두 가지를 기록했다. 첫째, calibration root는 Origin159 calibration 파일의 앞 128행이고, C04의 조기 종료도
같은 파일의 손실을 읽었다. 모델 선택(정지 epoch)과 폭 선택이 같은 국면을 공유하므로 독립적인 것은 test root뿐이다.
둘째, 4,096행 N = 128에서 calibration macro(폭 2 +0.0094)와 test macro(+0.0001)가 어긋난다. 차이는 단일 lane
family(gravity_connect4 calibration +0.030 대 test +0.002, hex5 +0.015 대 +0.000)에서 오며 원인은 밝히지 못했다.
비용: 2,048행 3,298.3 CPU-s(490.6 s wall, GPU sweep·다른 사용자 작업과 동시), 4,096행 2,457.4 CPU-s(355.0 s).

**C08 — regime panel.** lane과 모델(상속 h = 32, 폭 8)마다 `QUARTZ160_V=1`, `QUARTZ160_ROOT_MINIMUM=1`로
calibration root 64–127에서 c₀, c_it(q99)과 jitter J를 재고, 예산 C_k = J(c₀ + N_k c_it)로 test root 0–63을 N_k ∈
{8, 32, 128}에서 돌렸다(8,832 질의, 307.8 CPU-s). 모든 칸에서 N_k/2 도달률 1.000, init-only 0이었다. 대가로 반복
중앙값이 명목 N_k의 2.3–4.8배였다(예산에 J와 q99 항이 들어간다). jitter J(q90 반복 비율)는 lane에 따라
1.17–3.73(중앙값 1.45). 결함:
root-minimum으로 첫 구간이 시뮬레이션 1회로 강제되면 그 한 번이 값싼(종료·결정된 자식) 경우 q̄가 2–4 μs로 잡혀
다음 시계 읽기가 수천 시뮬레이션 뒤로 밀린다. 1.5배 초과 37개는 모두 Go 5×5(13)와 Go 13×13(24)이고 시계 읽기가
정확히 3번이다. 고침(Origin161): 강제 구간은 q̄를 정하지 않고, 시뮬레이션 2회 이상의 예정 구간이 관측될 때까지
진입 CPU로 일정을 정한다.

**C09 — 같은 CPU의 대국.** lane마다 Origin159 play 개국 16개 × 두 색 × seed 3개, 대진당 96판, 23 lane 4,416판.
수당 CPU 예산은 C05 timing panel의 폭 32 학생 32회 탐색 V-off CPU 중앙값(TicTacToe 0.45 ms – Go 19×19 6.9 ms)이다.
판정은 native 규칙이 하고, Origin159 수 제한(lane별 9–160 plies)에 닿은 판은 censor한다.

| 대진 | score [95%] | 완료 / censor / void | 수당 반복 비(후보/기준, lane 중앙값) |
|---|---|---|---|
| V on 대 V off(상속 h = 32 양쪽) | 0.574 [0.545, 0.602] | 1,692 / 516 / 0 | 1.35 |
| C07 폭 대 폭 32(4,096행 조기 종료, 양쪽 V on) | 0.520 [0.491, 0.549] | 1,760 / 444 / 4 | 1.07 |

family별 V 대진: chess 0.526, connect4 0.563, go 0.650, gomoku 0.510, hex 0.635, tictactoe 0.557. frontier 대진:
chess 0.472, connect4 0.490, go 0.509, gomoku 0.513, hex 0.615, tictactoe 0.521. 작은 폭을 고르고 완료 판이 있는
11개 lane만 보면 0.508 [0.474, 0.541]이다. 폭 32를 유지한 9개 lane은 같은 모델끼리 둔 null pair이고, 그 lane
score(0.396–0.615)가 lane당 96판의 잡음 크기를 보여 준다. Go 19×19는 576판 중 1판만 160 plies 안에 끝났다.
C09 원 records에서 analysis 모듈 없이 다시 계산한 score는 1e-12 안에서 같았다.

실현 CPU 진단: gravity_connect4와 TicTacToe에서는 질의당 진입 구간이 예산과 같은 크기라서(C08: gravity_connect4
진입 q99 1.28 ms) 수당 실현 CPU가 예산의 1.6–5.6배였고, V off 쪽은 수당 반복이 1.9회와 7.4회로 거의 초기화만
했다. 이 두 lane의 V 대진은 반복 비용이 아니라 진입 비용의 비교다. Go 13×13 세 lane 중 둘(cn, kr)에서는 root
minimum 없이도 V on이 예산의 1.13–1.16배를 썼다(C08 제어기 결함의 다른 모습). 두 쪽이 모두 예산의 1.5배 이내이고
서로 5% 이내인 lane만 남기면 V 대진 0.573 [0.542, 0.604](17 lane, 4 family), frontier 대진 0.525 [0.491, 0.559],
작은 폭 lane만 0.501 [0.466, 0.537](10 lane)이다. 결론은 바뀌지 않는다(`C09_SENSITIVITY.json`). 비용 3,092.8 CPU-s,
480.1 s wall.

**C10 — MathHarness160.** `adapter160.py`가 분석 파일에서 사건 15개(인정 10, 진단 5, raw component 300개 중
93개가 둘 이상의 사건에 공유)를 만들었다. 첫 materialization 전에 두 결함을 고쳤다. (1) 부모 우선순위 읽기
(`compatible_prior`)가 (namespace, unit)당 기록 하나를 가정했지만 Origin159는 resource contract마다 기록을 둔다.
첫 dry run이 `KeyError`로 멈췄고, contract 기록 평균을 쓰도록 고친 뒤 회귀 시험을 더했다(단위 시험 12개).
(2) 학습 사건이 R09에 등록한 단위(조기 종료한 폭 32 − 폭 2 손실)가 아니라 폭 32의 조기 종료 이득을 재고
있었다. 등록 단위로 고쳤다(lane 평균 0.0947, 구간은 lane 범위). dry run과 실제 materialization의 요약이 같았고
(서명 `d73fb66a…`), 문맥별 최대 KL은 0.00112 nats(상한 0.025)였다.

## 5. Origin159와의 비교 (실제 계산 비용 포함)

| 항목 | Origin159 | Origin160 |
|---|---|---|
| 주제 | 폭 가족 소형화, 값 동일 커널, credit/union head, 경로 teacher, regime 예산 | 반복 전체 비용(package V), 조기 종료 학생의 frontier, 짧은 경로 선택, 사전 온도, root minimum |
| 결정 불변 계산 축소 | 커널: 반복당 CPU −22.0%(C08) | package V: N = 128 질의 CPU 1.450배 감소(−31%), 커널 위에 추가 |
| 비교 기준 폭 32 | 200 epoch 고정(과적합; 손실이 가장 나쁨) | calibration 조기 종료(손실이 가장 좋음) |
| 작은 폭의 결정 품질 | N = 32·128 모두 δ 안(M1) | N = 32에서 0.003–0.008 뒤짐, N = 128 차이 없음 |
| 대국 | 수당 32회 반복, 6개 대진 13,248판 | 수당 같은 CPU, 2개 대진 4,416판 |
| 예산 regime | N_k ≤ 32에서 init-only 10–25개/칸 | root minimum: init-only 0/8,832, q̄ 결함 37개 |
| 과학 계산 비용 | native 명령 66,219 CPU-s + 패널 879 CPU-s + GPU 학습 792 s + FD gate 97 s | native 명령 21,481 CPU-s + perf 62 CPU-s + GPU 학습 1,424 s |
| 백업·검증 비용 | checkpoint 71.1 CPU-s / 267.6 s wall, 복구 검사 6.4 CPU-s | checkpoint 20회 16.2 CPU-s / 86.0 s wall, 복구 검사 0.9 CPU-s / 5.1 s wall |

Origin160의 native 과학 계산 내역(CPU-s, wall): 데이터 생성 gen2 9,462.3(1,296.7 s), frontier 평가 5,755.8(845.6 s,
2회), 대국 3,092.8(480.1 s), 참조 refcal 763.5(331.4 s), 온도 선택 685.8와 test 538.8, timing 485.2, regime 307.8,
같은 CPU panel 255.6, 동일성 panel 133.0, prepare 0.3. GPU 학습은 25회 호출, 1,423.7 s wall(host 1,381.3 CPU-s).
R10 예측(26,345–33,275 CPU-s)보다 18% 적었다. 분석·재계산·그림 셀은 계측하지 않았다(각 수 분 이내). 백업·검증
비용은 과학 계산에 더하지 않았다.

두 회차의 검색 CPU 절감을 곱하면 Origin157/158 binary 대비 N = 128 질의 CPU가 약 0.54배라는 계산이 나오지만,
두 비율은 서로 다른 panel과 모델에서 쟀으므로 이 곱은 추론이며 측정값이 아니다.

## 6. 게임·신경망별 결과와 한계

**게임 family별.**

| family (lane 수) | κ, N = 128 (C05) | V 대진 score (C09) | C07 선택(lane 수: 폭) | frontier 대진 | 한계 |
|---|---|---|---|---|---|
| chess (2) | 1.36 | 0.526 | 2: 폭 2 | 0.472 | 폭 2 대국 123판 완료; 0.5 아래이나 margin 안 |
| connect4 (1) | 2.11 | 0.563 | 폭 32 유지 | 0.490(null) | 진입 구간 ≈ 예산; V off 수당 1.9회 |
| go (10) | 1.25 | 0.650 | 4: 폭 2, 1: 폭 8, 2: 폭 16, 3: 폭 32 | 0.509 | Go 19×19 전부 censor; Go 13×13 두 lane 초과 |
| gomoku (8) | 1.27 | 0.510 | 2: 폭 2, 2: 폭 8, 1: 폭 16, 3: 폭 32 | 0.513 | gomoku7(P2 lane) 폭 16 검증 실패 |
| hex (1) | 1.19 | 0.635 | 폭 32 유지 | 0.615(null) | 폭 2에서 V on 진입 구간이 더 비쌈(C05) |
| tictactoe (1) | 1.71 | 0.557 | 폭 32 유지 | 0.521(null) | 폭 2 N = 32 test +0.041; 진입 구간 ≈ 예산 |

**신경망별(조기 종료, 4,096행, seed 평균, 6 family macro).**

| 폭 | held-out 손실 (C04) | test Δ, N = 32 (C07) | test Δ, N = 128 (C07) | 이 폭을 고른 lane | bytes·bind CPU (Origin159 측정) |
|---|---|---|---|---|---|
| 2 | 2.868 | +0.0076 [+0.0033, +0.0127] | +0.0001 [−0.0032, +0.0036] | 8 | 12,258 B · 238 μs |
| 4 | 2.836 | +0.0054 [+0.0018, +0.0095] | −0.0006 [−0.0039, +0.0027] | 0 | 21,101 B · 253 μs |
| 8 | 2.823 | +0.0047 [+0.0015, +0.0082] | +0.0022 [−0.0008, +0.0054] | 3 | 38,789 B · 308 μs |
| 16 | 2.780 | +0.0026 [−0.0000, +0.0055] | −0.0009 [−0.0038, +0.0019] | 3 | 74,164 B · 403 μs |
| 32 | 2.763 | 기준 | 기준 | 9 | 144,914 B · 594 μs |

구조는 Origin159와 같으므로 bytes와 bind CPU는 Origin159 C06의 측정을 그대로 옮겼다(이번 회차에서 다시 재지
않음). 폭 2는 모델이 폭 32의 8.5%이고 N = 128에서는 결정 품질 차이가 보이지 않지만, N = 32에서는 뒤진다.

**한계.**
1. 학습 데이터는 lane당 최대 4,096행, seed 3개다. 더 큰 데이터에서 N = 32 격차가 어떻게 되는지는 모른다.
2. frontier의 selection root와 조기 종료 행이 겹친다(C07 결함 1). test root 검증이 유일한 독립 점검이다.
3. 모든 시간 측정은 다른 작업과 공유한 한 기계(load average 16–58)에서 했다. 짝지은 교차 측정은 느린 변동만
   상쇄한다.
4. 수당 같은 CPU는 평균으로만 성립한다. 두 작은 lane과 Go 13×13 두 lane에서 실현 CPU가 예산을 벗어났다(C09 §3).
5. 대국의 censor 비율은 V 대진 23%, frontier 대진 20%이다. Go 19×19는 대국 증거가 없다.
6. 독립 재계산은 두 번째 구현이며 별도 검토자는 없었다.
7. P2(Gomoku7 full-NN evaluation ≥ 30% 감축과 원 비열등성)는 미해결이며 승격하지 않았다.

## 7. MathHarness160 가중치와 mutation registry — C10

사건은 분석 결과 파일에서 `adapter160.py`가 만들며 실험을 다시 돌리지 않는다. 사건 identity는 정렬된 raw
component SHA를 포함한 canonical tuple의 SHA-256이고, 점수는 등록된 직접 소비자에게만 간다. (후보, namespace,
단위, resource contract)마다 점수 하나이며 같은 계약 안의 폭·예산 사건은 평균한다. 일정 규칙은 상속된
ℓ = 0.25·mean(호환 부모 ℓ) + clip(평균 사건 이득, ±0.25), q = 0.2/N + 0.8 softmax(ℓ)이다.

| namespace / 단위 / 자원 계약 | 후보 | 사건 | 점수 | weight |
|---|---|---|---|---|
| cost / complete_iteration_cpu_saving / same_decisions_fixed_N128 | N160-R02 | 1 | +0.25(이득 0.310, clip) | 0.0606 |
| learning / heldout_loss_difference_w32_minus_w2 / rows4096_early_stopped | N160-R05 | 1 | +0.0947 | 0.0538 |
| strength / score_rate / equal_search_cpu_games | N160-R01 | 1 | +0.0454 | 0.0518 |
| decision / typed_regret_difference_V_on_minus_off / equal_search_cpu | N160-R01 | 4 | +0.0078 | 0.0503 |
| strength / score_rate / equal_search_cpu_games | N160-R04 | 1 | 0(구간이 ½ 포함) | 0.0499 |
| decision / typed_regret_difference_vs_tau1 / equal_logical_iterations_N8 | N160-R07 | 1 | −0.0001 | 0.0500 |
| learning / selector_argmin_agreement / truncated_T10_T25 | N160-R06 | 1 | −0.0516 | 0.0481 |

- 현재 후보 20개, 인정 사건 10개(양 6, 음 3, 0 1), 진단 사건 5개(시계 읽기 수, held-out 검증 통과율, 짧은 경로
  선택의 GPU 비용 비, regime 도달률과 초과율), 보류 0, raw component 300개(93개 공유; 독립 반복으로 세지 않음).
- 역사 문맥 1,151개 = 상속 1,131 + final159 후보 20(`MUTATIONS160.json`; 연산자 분포 typed_guard 519,
  teacher_transfer 309, lifetime_gate 141, proof_to_shadow 79, retain_named_component 40, coreset 34,
  variance_allocation 16, pc_cache 13). 역사 문맥의 새 성능 credit 0, 실패 상태 상향 0.
- 문맥별 최대 KL 0.00112 nats(상한 0.025). 단위 시험 12개 통과, dry run과 실제 materialization 요약 일치.
  weight는 다음 회차 제안 표본 추출 weight이며 사후확률이나 성능 보장이 아니다.

## 8. 실패 분류와 증거 상태

| 단계 | 실패 분류 | 내용 | 처리 |
|---|---|---|---|
| R01 | 이론(전제) | NEXT160 E의 전제(특징 비용이 크다)가 perf로 반증(줄일 수 있는 몫 약 3%) | E′(반복 전체 비용)로 교정 |
| R02 | 이론(계수) | 평가당 시계 읽기 7회 → 8회 | R02에서 정정 |
| R08 | 구현(입장 규칙) | 후보 lineage가 159 후보여야 한다는 규칙 위반으로 입장 실패 | 같은 회차 의존을 historical_components로 옮겨 재입장 |
| C02 | 구현(시험) | 새 단위 시험의 기댓값 오기(7300 → 7400) | 첫 실행 로그 보존, 같은 줄 수정, 재빌드 SHA 동일 |
| C02 | 구현(값 동일성) | 특징 buffer 재사용 시 incremental encoder 오염 위험 | 부호화 전에 buffer를 비움; 동일성 panel 통과 |
| C04 | 보고 | 고정 epoch 손실 순서의 과장 서술 | C04 §4에 정정 덧붙임 |
| C05 | 경험(이상치) | Hex 5×5 폭 2에서 V on이 더 느림(질의당 진입 구간) | 원인 미확정, NEXT161 K |
| C06 | 구현(provenance) | 온도 실행 뒤 `evaluate160.py`가 바뀜 | 이전 판을 복원하고 SHA로 확인(`provenance160/`) |
| C04, C06 | 경험(반증·음성) | 짧은 경로 선택 일치 22–43%; 사전 온도 효과 없음 | 예비로만 유지 |
| C07 | 설계 결함 | selection root와 조기 종료 행이 같은 파일 | NEXT161 M |
| C07 | 보고 | Go lane 수 오기(8 → 10) | C07 §7에 정정 덧붙임 |
| C08 | 구현(제어기) | 강제된 첫 구간이 q̄를 정해 1.5배 초과 37건 | 이번 회차는 한 실행 파일 유지, NEXT161 J |
| C09 | 측정 규약 | 두 작은 lane에서 질의당 진입 구간 ≈ 수당 예산 | 민감도 분석 보고, NEXT161 K |
| C10 | 구현 | 부모 우선순위 읽기가 Origin159 배치를 읽지 못함 | 수정, 회귀 시험 추가 |
| C10 | 구현(의미) | 학습 사건이 등록 단위와 다른 양을 잼 | 등록 단위로 수정(C09 checkpoint에 포함) |

| 주장 | 증거 상태 |
|---|---|
| package V의 값 동일성 | 구현 검증(10,304/10,304 질의, native 단위 시험 61개) |
| package V의 CPU 절감 κ = 1.450 | 경험적, 유한 panel(짝지은 교차 측정, 대조 arm 0.999) |
| 같은 CPU 대국에서 V on 우세 | 경험적, 유한 panel(1,692판); 두 작은 lane은 진입 비용 비교 |
| 조기 종료 후 폭 순서 역전 | 경험적(23 lane, seed 3, 행 수 4단계) |
| 작은 폭의 N = 32 결손, N = 128 동등 | 경험적(lane당 test root 256개) |
| lane별 frontier 폭 | 경험적; selection과 조기 종료의 행 공유 결함 있음 |
| deadline polling의 동일 정지 | 모의실험(R03) + 고정 반복 동일성(C02) |
| root minimum의 init-only 0 | 경험적 전향 검증(8,832 질의) |
| q̄ 결함 | 경험적으로 확인, 미수정 |
| 짧은 경로 선택, 사전 온도 | 경험적 반증·음성 |
| 커널 × package V 결합 약 0.54배 | 추론(다른 panel 비율의 곱) |
| P2 | 미해결, 미승격 |

## 9. 게시·백업·복구·중복 정리

각 단계는 Git commit, 원격 push와 원격 HEAD 대조, 부모(Origin159) 이후의 증분 bundle(`HEAD ^PARENT`), raw
manifest(SHA 주소 CAS 객체; 부모159 store와 SHA가 같은 객체는 복사하지 않고 참조)로 게시했다. 백업 위치는
`/mnt/extdrive/QuartzResearch/quartz_origin160_backups`(349 MB; C10 시점 raw 4,955 파일, 356.3 MB). 새 bundle을
게시한 뒤 이전 bundle은 SHA 확인과 merge-base 조상 확인을 통과한 경우에만 지웠고(19개), manifest는 모두 남겼다.
Origin159 이하 회차의 store(159: 3.9 GB, 158: 2.4 GB, 157: 17 GB)는 재현에 필요한 부모 의존성이므로 지우지 않았다.
이번 회차에서 다른 회차와 겹치는 중복본은 없었다(SHA가 같은 객체는 처음부터 복사하지 않았다).

| 단계 | HEAD | 단계 | HEAD |
|---|---|---|---|
| R01 | 6dcf968f | C01 | 561d6c39 |
| R02 | 49f58096 | C02 | 8dec30b3 |
| R03 | f14cd825 | C03 | dbedb024 |
| R04 | 6237f129 | C04 | 6a3c5010 |
| R05 | f0107dfc | C05 | 92d89ead |
| R06 | 52846296 | C06 | 9f0037f8 |
| R07 | a3da4625 | C07 | d7c3578d |
| R08 | 13ea54e1 | C08 | 7fc8867f |
| R09 | 37475e42 | C09 | dec4d2c2 |
| R10 | c4ad338e | C10 | f6b996e9 |

복구 검사(C10): 부모 branch clone에 C10 bundle을 적용해 HEAD·tree가 manifest와 원격 HEAD와 일치했고, raw entry
4,955개(356.3 MB)를 store에서 꺼내 모두 다시 해시했다(실패 0). 남은 bundle은 C10 하나였고 앞선 19개 단계 HEAD가
모두 복원 HEAD의 조상이었다(0.9 CPU-s, 5.1 s wall). C10 뒤의 마감 commit(보고서·증거·harness 정본), 최종
attestation commit, 최종 bundle과 복구 검사, 남은 bundle 목록은 `FINAL_ATTESTATION160.json`과 백업 드라이브의
`ATTESTATION160.jsonl`, `RESTORE160_FINAL_ATTESTATION.json`에 기록한다(commit은 자기 자신의 해시를 담을 수 없다).

## 10. 그림 (`figures/`)

그림은 게시된 branch의 `FIGDATA160.json`과 `figures160.py`로 클라우드 컨테이너의 기록되는 계산 셀에서 그렸다.

- `fig160_1_package_v.png` — (a) family별 κ(V off / V on 질의 CPU, N = 128)와 95% 구간, R01 예측, 사전 등록 구간.
  (b) 같은 CPU의 typed regret 차이(V on − V off), 폭 2·32와 N = 32·128.
- `fig160_2_learning.png` — 학습 행 수에 따른 held-out 손실, 폭 2·8·32, 200 epoch 고정(점선)과 조기 종료(실선).
- `fig160_3_frontier.png` — test root typed regret 차이(폭 h − 폭 32), N = 32와 128, 조기 종료 학생 2,048·4,096행과
  Origin159 고정 epoch 값, 점선 δ = 0.010.

## 11. 다음 회차 계약 (`NEXT161.md`)

고정 사실: package V는 값 동일하며 기본값, 조기 종료한 폭 32가 기준, 작은 폭은 N = 32에서 뒤지고 N = 128에서
같음, root minimum은 init-only를 없앰, 짧은 경로 선택과 사전 온도는 은퇴, P2 미해결. 방향: J(첫 구간이 q̄를
정하지 않는 deadline 제어기), K(값 동일한 질의당 진입 비용 절감: TT 예약 재사용, 모델 bind 한 번), L(V on 프로그램의
새 perf 분해와 다음 비용 몫), M(selection과 분리된 조기 종료 행, step-down 검정, bytes·bind CPU 병기), N(조기 종료한
폭 32 학생으로부터의 증류로 작은 학생의 N = 32 격차 줄이기).

## 12. 산출물

R01–R10, C01–C10 문서와 `*_CHECK.json`, `EVIDENCE160.json`(기계 판독용 증거), `MATHHARNESS160.json`,
`MUTATIONS160.json`, `WEIGHT_TRANSITIONS160.json`, `HARNESS_SUMMARY160.json`, `EVENTS160.json`, `NEXT161.md`,
`OVERLAY_APPEND160_KO.md`, 이 보고서, `FIGDATA160.json`과 그림 3개, `C07_LANES.json`, `C09_LANES.json`,
`C09_SENSITIVITY.json`, 이식 가능한 패키지 ZIP(`verify_offline.py` 포함).
