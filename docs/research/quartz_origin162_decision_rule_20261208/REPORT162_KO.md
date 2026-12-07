# Quartz Origin162 보고서 — 최종 수 선택 규칙, lazy transposition table, 학생 재측정, V3 gate, 연구선별 수렴 판정

작성: 2026-12-08 (KST). 브랜치 `research/quartz-origin162-decision-rule-20261208`, 부모 Origin161 `a6511dd1`.
모든 실험·빌드·게시·백업은 워크스테이션(Ryzen 9 5900X 12코어/24스레드, RTX 3070 8 GB)에서 Desktop Commander
shell로 실행했다. 다른 사용자의 작업(부하 3–5)이 함께 돌았고, 그 프로세스는 건드리지 않았다. 그림과 portable
패키지는 게시된 브랜치를 클라우드 컨테이너로 가져와 만들었다.

## 1. 요약

이번 회차는 Origin161이 남긴 두 결함, 즉 온도 0 최종 수 선택 규칙과 수 예산 안의 진입 비용을 고치는 데서
출발했다. 매 단계마다 novelty/significance, production deploy 가능성, 수렴 단계를 판정했다.

* **Origin161 진술 하나를 정정한다.** Origin161은 수 예산에 "매 탐색의 모델 읽기"가 들어 있다고 썼다. 이는
  틀렸다. 진입 구간의 비용은 탐색마다 256개 bucket을 새로 채우는 transposition table이다(R01).
* **결정 규칙.** 엔진은 방문 수 동률에서 prior가 가장 낮은 수를 둔다. 23 lane × 256 test root에서 V2의 macro
  typed regret은 0.0949(N = 32)와 0.0661(N = 128)이다. 같은 탐색에서 최종 수만 바꾼 hybrid 규칙은 이를 0.0162
  [0.0128, 0.0197](17%)와 0.0089 [0.0082, 0.0097](13%) 낮춘다. 어느 게임 계열도 +0.0002 넘게 나빠지지 않는다.
  hybrid 규칙은 n* ≥ 2 동률에서 평균 가치로, n* ≤ 1에서 prior로 고르고 엔진 override는 유지한다. NEXT162가 제안한
  prior 규칙은 방문된 수끼리 동률인 hex·tictactoe·connect4에서 손해를 본다(최대 +0.0128).
* **하지만 대국에서는 이 이득이 보이지 않는다.** 수당 CPU가 같은 대국에서 규칙 단독은 V2에 0.494
  [0.465, 0.521]이다(동시 8개 worker 부하의 frozen protocol). 부하가 큰 8개 lane을 저부하로 다시 둔 합성 추정은
  0.525 [0.499, 0.551]이다. go13_cn과 go13_kr에서는 규칙 쪽이 무너진다(0.05–0.17). 비우세 쪽 prior가 위치와
  무관하게 pass를 가장 좋아하는 frozen 신경망 결함이 있고, one-visit fan-out에서 규칙이 그 pass를 둔다.
* **lazy bucket.** 값은 같다(I1, replay, 1,165,824개 결정의 E4). 진입이 4배 짧아지고, 동시 프로세스 수에 따라
  커지던 진입이 사라진다. go5_cn에서 16개 동시 실행 시 V2의 진입은 수 예산의 2.57배였는데 lazy에서는 0.05배다.
  macro 질의 CPU는 31%(N = 32), 13%(N = 128) 준다. 다만 N = 128에서 23 lane 중 16개가 더 느리다(13–19줄 판에서
  5–16%). macro를 끌어올리는 것은 lane이 하나뿐인 tictactoe·connect4·hex 계열이다.
* **V3 gate.** 게시 head 클린 빌드는 처음에 C02 실행 파일과 비트 단위로 달랐다. 원인을 정확히 찾았다. 테스트
  전용 where 절이 새 줄에 들어가 뒤 함수의 panic 위치 줄 번호가 한 칸씩 밀렸다. 이를 한 줄로 고치자(`df1e0aec`)
  비트 단위로 같아졌다(856 통과, 0 실패, 89 ignore). frozen 기준에 따른 수준은 다음과 같다. lazy bucket D3,
  V3 bundle D3, 규칙 단독 D1(대국), prior 규칙 D1(typed regret 계열 손실), 학생 D1 21 lane·D0 2 lane이다.
* **V3의 대국 우위는 대부분 부하에서 나왔다.** V3는 frozen protocol에서 V2를 0.582 [0.554, 0.611]로 이겼다.
  그러나 V2의 진입이 수 예산의 절반 이상인 8개 lane을 저부하로 다시 두면 합성 점수는 0.507 [0.479, 0.535]다.
  frozen 기준으로 V3는 D3이지만, 기본값으로 켜는 것은 아직 권하지 않는다.
* **C06 수치를 C07에서 정정했다.** 보고 필드 `last`는 방문 규칙의 마지막 최대값이라 엔진이 override한 질의에서
  엔진의 수와 다르다. 이를 V2 기준선으로 쓴 C06은 hybrid 효과를 18% 과대평가했다(0.0196 → 0.0162). 엔진의
  수를 기준으로 하면 Origin161 C07 결정 1,165,824개와 하나도 다르지 않다. C06의 판정은 모두 그대로다.
* **학생과 폭.** 규칙을 바꿔도 Origin161 결론이 유지된다. 좁은 L(폭 2–8)은 N = 32에서 L-w32보다 0.0053
  나쁘다(V2에서 0.0058). 학생 arm의 차이는 ±0.002 안에 있고 해상되지 않는다. 폭 64/128은 0.003–0.004 낫다.
  N = 128에서 인증 학생이 아끼는 탐색 CPU는 많아야 10.7%다. 인증 학생은 같은 CPU 대국에서 L-w32에 0.473
  [0.449, 0.498]로, 마진 0.45를 0.001 차이로 넘지 못했다.
* **GPU.** 이번 회차의 GPU 사용은 C03 진단 60 GPU-s뿐이다. R06/R07에서 사전 고정한 재학습 규칙이 발동하지
  않았다(P9 반증). C03은 7개 lane에서 value head가 차례별로 갈린다는 결함을 찾았다. NEXT163은 이 결함을 고치는
  GPU 재학습을 첫 작업으로 둔다.
* **수렴 판정: 더 집중적인 연구가 필요하다.** R09 규칙을 기계적으로 적용했다. 탐색 비용과 CPU 예산 계약은
  converged, 학생은 converging이다. 진입 구간, 배포, 결정 규칙, 인증, flat-prior는 exploring이다. 예측 16개 중
  9개가 맞았고 5개가 반증됐으며 2개는 검증하지 않았다.

## 2. 실행 환경과 절차

* 워크트리 `/home/cosmosapjw/quantum/research/quartz_origin162_decision_rule_20261208`(독립 연구 branch)에서만
  작업했다. 원 저장소와 완료된 기준 worktree는 건드리지 않았다. 실행 산출물은
  `…/quartz_origin162_decision_rule_run_20261208`에 있다.
* R01–R10(이론·설계)과 C01–C10(구현·측정)의 20단계를 거쳤다. 단계마다 다음을 수행했다.
  * commit, push, 원격 head 검증
  * 증분 git bundle과 raw CAS 백업, 그리고 그 manifest
  * drift watchdog
  * novelty/significance/deploy/수렴 판정
* 네이티브 측정은 C02 실행 파일(`f4b04a4a…`) 하나로 했다. 기본값이 꺼진 스위치 세 개를 썼다.
  * `QUARTZ162_LAZY_TT=1`
  * `QUARTZ162_TIE ∈ {last, prior, q, hybrid}`
  * `QUARTZ162_V3=1`(= V2 + lazy + hybrid)
* 비교 기준은 Origin161 릴리스(`QUARTZ161_V2=1`)다.
* 통계 추정은 Origin161과 같다. lane 평균을 계열 평균으로 묶고 여섯 계열을 같은 무게로 평균했다. 불확실성은
  game-cluster bootstrap(2,000회, seed는 SHA-256)으로 계산했다. 사전 고정 문장의 "95% 구간"에 따라 상·하한은 양측
  95% 구간의 끝을 썼다.

## 3. 단계별 결과와 판정

| 단계 | 내용 | N | S | D | 수렴 |
|---|---|---|---|---|---|
| R01 | 최종 수 규칙과 진입 구간 지도, Origin161 "모델 읽기" 정정 | N1 | S2 | D0 | exploring |
| R02 | one-visit fan-out(FPU 0, 음의 Q)과 동률 기제, hybrid 규칙 후보, calibration pilot | N2 | S2 | D0 | narrowing |
| R03 | lazy bucket 설계(값 동일), 비용 모형(C02에서 반증) | N1 | S2 | D0 | narrowing |
| R04 | 스위치별 동일성 기준 I1–I6 | N0 | S1 | D0 | narrowing |
| R05 | 한 번의 탐색으로 모든 규칙을 읽는 재측정 설계(E1–E4) | N0 | S2 | D0 | narrowing |
| R06 | flat-prior 세 가설 진단 설계 | N2 | S2 | D0 | exploring |
| R07 | GPU 계획(상한 probe, 조건부 재학습) | N1 | S2 | D0 | exploring |
| R08 | V3 gate 기준 G1–G7 | N0 | S2 | D0 | narrowing |
| R09 | 연구선별 수렴 규칙(해상도, 한 단계 제한) | N0 | S1 | D0 | narrowing |
| R10 | 계약: 예측 16개 고정, 순서, 계산 예산 | N0 | S2 | D0 | narrowing |
| C01 | 기준 동일성과 기계 검증 계약 | N0 | S1 | D0 | narrowing |
| C02 | 네이티브 스위치 세 개; I1–I6 각 1,472/1,472, replay 368/368 | N1 | S2 | D2 | narrowing |
| C03 | 7개 lane에서 value head가 차례별로 갈림(RTX 3070 60 GPU-s) | N2 | S2 | D0 | narrowing |
| C04 | 사전 규칙상 재학습 없음; 7개 lane의 규칙 이득은 비우세 쪽에 있음 | N1 | S2 | D0 | narrowing |
| C05 | lazy/V3 시간, 예산 계약, 동시 실행 진입 probe | N1 | S2 | D2 | exploring |
| C06 | frozen 신경망 test root 규칙 효과(C07에서 기준선 정정) | N1 | S3 | D2 | exploring |
| C07 | 규칙별 학생 재측정, 기준선 정정, V2 정확 재현 | N1 | S2 | D0 | converging |
| C08 | 대국 전 gate, 빌드 재현 결함 수정 | N0 | S2 | D3 | narrowing |
| C09 | 같은 CPU 대국, 저부하 반복, 대국 뒤 gate | N1 | S2 | D3 | exploring |
| C10 | MathHarness162, 예측 감사, 수렴 판정, NEXT163 | N0 | S2 | D0 | exploring |

## 4. 결정 규칙 (R02, C06, C07, C09)

**기제(R02).** V2의 PUCT는 FPU 0을 쓴다. 뿌리의 자식 Q가 음수면 방문하지 않은 수가 더 좋아 보인다. 그래서 N번
시뮬레이션이 N개의 서로 다른 수를 한 번씩 연다(one-visit fan-out). 엔진은 이때 방문 수의 마지막 최대값,
즉 prior가 가장 낮은 수를 둔다. 방문된 수끼리 동률이면 prior가 낮은 수가 대체로 Q가 높다.

**test root 효과(C06, 엔진의 수 기준).**

| 규칙 − 엔진 | N = 32 | N = 128 |
|---|---|---|
| hybrid | −0.0162 [−0.0197, −0.0128] | −0.0089 [−0.0097, −0.0082] |
| prior | −0.0086 [−0.0122, −0.0047] | −0.0065 [−0.0083, −0.0042] |
| q | −0.0128 [−0.0163, −0.0095] | −0.0032 [−0.0037, −0.0026] |
| hybrid − prior | −0.0076 [−0.0119, −0.0038] | −0.0024 [−0.0045, −0.0007] |

* 계열별 hybrid 효과(N = 32): chess −0.0098, connect4 −0.0066, go −0.0098, gomoku −0.0517, hex −0.0117,
  tictactoe −0.0072. N = 128에서 가장 나쁜 계열도 hex +0.0002다.
* 이득의 54%를 gomoku15_free 한 lane이 가져간다. 이 lane에서 regret은 0.484에서 0.182로 줄었다. N = 32에서
  root의 90%가 one-visit fan-out인데, Origin161의 flat-prior 목록에는 없던 lane이다. 그 결과 "동률이 많은 lane이
  이득의 절반 이상"이라는 P2c·P3b는 반증됐다(22–24%).
* go9_jp(+0.022)와 go13_kr(+0.005)에서는 규칙이 손해를 본다. fan-out root에서 frozen 신경망의 최선 수가 위치와
  무관하게 거의 고정되어 있다(go9_jp 31·17·26번 수, go13_kr 62번 수와 pass). 엔진 규칙의 "가장 덜 좋아하는 수"는
  사실상 무작위 합법수라서, 고정된 나쁜 수보다 낫다.
* 시험 root 0–63은 R02 pilot의 첫 실행이 잘못 읽은 적이 있다. root 64–255만으로도 hybrid는 −0.0141
  [−0.0174, −0.0109]이다.

**대국(C09).** frozen protocol에서 규칙 단독(lazy 없음)은 V2에 0.494 [0.465, 0.521]로 G6를 통과하지 못했다
(D1). 저부하 합성 추정은 0.525 [0.499, 0.551]이다. go13_cn과 go13_kr에서는 규칙 쪽이 수의 11–12%와 34%를
pass로 두고(엔진 규칙 쪽은 7–8%), 거의 모든 완료 패배가 player −1에서 나온다. test root에서는 pass가 한 번의
결정이지만 대국에서는 반복된다. 그래서 typed regret에서 작던 손실(+0.005)이 대국 붕괴로 커진다.

## 5. lazy bucket과 진입 비용 (R03, C02, C05)

* **설계.** bucket의 slot 배열과 64 KiB Bump arena를 처음 삽입할 때 만든다. 값은 바뀌지 않는다. lazy 모드에서는
  slot prefetch를 건너뛴다.
* **R03 비용 모형은 틀렸다.** 모형은 만져지는 bucket 수를 B(N+1)로 보았다. 실제 엔진은 자식마다 노드를 넣어
  N = 32에서도 256개 중 232개를 만진다(C02).
* **시간(C05, Origin161 C05 protocol, 부하 11.7–16.1에서 측정).**

  | 비율(macro) | N = 32 | N = 128 |
  |---|---|---|
  | V2 / lazy 전체 질의 CPU | 1.448 [1.411, 1.487] | 1.156 [1.113, 1.200] |
  | V2 / lazy 진입 CPU | 4.285 [4.187, 4.390] | 3.903 [3.794, 4.000] |
  | Origin161 V2 / V3 | 1.437 [1.392, 1.484] | 1.142 [1.103, 1.183] |

  계열별(N = 32 → 128) 비율은 다음과 같다. tictactoe 3.33 → 2.24, connect4 1.89 → 1.15, hex 1.34 → 1.07,
  chess 1.06 → 1.00, go 1.06 → 0.96, gomoku 0.98 → 0.91. go5_cn은 256개 중 234.5개 bucket을 만지는데도
  N = 32에서 1.41배 빠르다. 탐색 중에 만들어지는 bucket이 진입에서 채우는 bucket보다 싸다는 뜻이지만, 그 이유는
  아직 밝히지 못했다.
* **예산 계약(G4).** Origin160 C08 예산의 8,832 질의에서 1.5배를 넘은 질의는 V3 0건, V2 11건이다. 3배를 넘은
  질의는 둘 다 0건이다. 다만 V3는 큰 판에서 같은 예산으로 시뮬레이션을 4–11% 덜 한다.
* **동시 실행 진입(go5_cn, 1 ns 예산).**

  | 동시 프로세스 | V2 진입 | lazy 진입 | 비 |
  |---|---|---|---|
  | 1 | 123 µs | 28 µs | 0.228 |
  | 8 | 437 µs | 34 µs | 0.077 |
  | 16 | 2,054 µs | 41 µs | 0.020 |

## 6. 학생과 폭 (C07, C08)

| 양 (test root, macro) | 엔진 규칙(V2) | prior | hybrid(V3h) |
|---|---|---|---|
| L 폭 2–8 − L-w32, N = 32 | 0.0058 [0.0022, 0.0095] | 0.0074 | 0.0053 [0.0017, 0.0090] |
| KS − L, 폭 2–8, N = 32 | −0.0000 | −0.0011 | −0.0008 |
| L-w64 − L-w32, N = 32 | −0.0031 [−0.0057, −0.0005] | −0.0020 | −0.0032 |
| L-w128 − L-w32, N = 128 | −0.0043 | −0.0041 | −0.0041 |

* 규칙은 모든 신경망의 regret을 거의 같은 양만큼 낮춘다. 좁은 학생의 격차는 짝지은 비교로 −0.0005
  [−0.0010, −0.0001]만 준다(P7 반증: 예측은 25% 이상 감소).
* 인증(Holm step-down, δ = 0.010)에서 폭 32 미만으로 배포되는 lane은 V2 19개, V3h 21개다. 그중 15개가 KSW-w2다.
* 엔진 규칙의 인증은 Origin161과 결정·점추정이 똑같은데도 한 lane(gomoku15_omok)에서 바뀌었다. bootstrap 반복
  집합의 seed가 회차 태그로 바뀌면서 Holm 경계의 lane이 뒤집힌 것이다.
* κ = 학생 / L-w32 탐색 CPU(N = 128): chess 0.893, chess960 0.905, gomoku9 0.924이고 나머지 18개 lane은
  0.957–1.018이다.

## 7. Gate와 대국 (C08, C09)

| 대상 | G1 | G2 | G3 | G4 | G5 | G6 (frozen protocol) | G7 | 수준 |
|---|---|---|---|---|---|---|---|---|
| lazy bucket | 통과 | 통과 | — | 통과 | 통과(macro) | — | 통과 | **D3** |
| hybrid 규칙 단독 | 통과 | 통과 | 통과 | — | — | 0.494 실패 | 통과 | **D1** |
| prior 규칙 | 통과 | 통과 | 실패 | — | — | 미실시 | 통과 | **D1** |
| V3 bundle | 통과 | 통과 | 통과 | 통과 | 통과 | 0.582 통과 | 통과 | **D3** |

* 학생: 대국 하한 0.449 < 0.45라 D2(가정)였던 3개 lane이 D1로 내려갔다. 결과는 D1 21개, D0 2개(go5_cn,
  gravity_connect4)다.
* G1 재현성: 첫 빌드(`b882da0c…`)는 C02 실행 파일(`f4b04a4a…`)과 달랐다. C02 빌드에 쓴 원본을 patch로 다시
  만들어 차이를 확인했다(`7c696b68…`). 테스트 도우미 한 줄의 줄바꿈이 유일한 차이였다. 그 줄을 합친 commit
  `df1e0aec`에서 클린 빌드하자 비트 단위로 같아졌다. 따라서 C02–C07의 모든 측정은 게시된 소스가 만드는 실행
  파일로 한 것이다.
* **대국과 부하.** frozen protocol은 Origin161 C09와 같다. 8개 worker를 C08 재빌드 옆에서 돌렸다.
  * V2의 진입 중앙값이 수 예산의 절반 이상인 lane이 8개다. tictactoe에서는 예산보다 크다(1.05배). 이는 NEXT162
    §3가 점검 없이 금지한 비교다.
  * 점수를 계산하기 전에 저부하 반복을 결정했다. 결과는 아래 표와 같다.

  | 대국 | 부하 protocol, 8개 lane | 저부하, 8개 lane | 전체(8개는 저부하) |
  |---|---|---|---|
  | V3 vs V2 | 0.603 [0.570, 0.637] | 0.507 [0.475, 0.539] | 0.507 [0.479, 0.535] |
  | 규칙 단독 vs V2 | 0.493 [0.459, 0.525] | 0.519 [0.489, 0.551] | 0.525 [0.499, 0.551] |
  | 학생 vs L-w32 | 0.473 | 0.471 | 0.474 [0.449, 0.498] |

* **배포 권고.** frozen 기준으로는 V3와 lazy bucket이 D3다. 그러나 다음 세 가지 이유로 기본값으로 켜는 것은 아직
  권하지 않는다. 첫째, 저부하에서 V3의 대국은 V2와 비긴다. 둘째, 두 lane이 규칙 때문에 무너진다. 셋째, lazy
  bucket은 N = 128에서 16개 lane을 느리게 한다. frozen gate는 이 세 가지를 담지 못했다. NEXT163이 gate를
  고친다(저부하 대국, lane 단위 패배 한계, lane 단위 시간 한계).

## 8. 게임·네트워크별 결과와 한계 (`LANES162.json`)

* 작은 판(tictactoe, gravity_connect4, hex5, go5_cn, go9 일부): lazy bucket의 CPU 이득이 가장 크다. 반면 대국의
  V3 우위는 대부분 부하 아래 V2의 진입 비용이다.
* 13–19줄 판(go13, go19, gomoku15, rapfi15): 규칙의 typed regret 이득은 크다(go19_cn·kr −0.05, gomoku15_free
  −0.30). 그러나 lazy bucket은 N = 128에서 5–16% 느리다. go19 대국은 160수 제한에서 거의 모두 중단되어 점수에
  기여하지 않는다.
* 신경망 결함은 세 가지다. 7개 lane(go13_cn·kr, go19 세 개, gomoku15_caro, rapfi15)에서 value head가 차례별로
  갈린다. gomoku15_free는 양쪽 차례 모두 fan-out한다. go9_jp와 go13 lane에서는 fan-out root의 prior가 고정
  선호를 가진다. 이 결함이 규칙의 이득과 손해를 함께 결정한다.

## 9. 정정

1. **Origin161 "모델 읽기"(R01):** 진입 비용은 탐색마다 transposition table을 채우는 비용이었다.
2. **C06 기준선(C07):** 보고 필드 `last` 대신 엔진의 수를 V2 기준선으로 써야 한다. override 질의는 C06 frozen
   패널에서 100개, C07 패널에서 8,390개였다. hybrid 효과는 0.0196에서 0.0162로 바뀐다. 판정은 바뀌지 않는다.
   정정은 C06.md 끝에 덧붙였고, 게시된 `C06_CHECK.json`은 그대로 두었다.
3. **빌드 재현성(C08):** 위 §7의 한 줄 수정이다.
4. **판정 문구:** C06의 S3 근거 "macro regret의 5분의 1"은 정정 뒤 "6분의 1"이다(C06 덧붙임).

## 10. MathHarness162

* 계보와 이벤트:
  * `harness161.py`에서 파생했다(`make_harness162.py`). 계승 context는 1,171 + 20 = 1,191개다.
  * 이벤트는 20개다. 10개가 panel을 가진 admitted 이벤트이고 10개는 진단이다. raw component는 105개, 그중
    공유가 69개다.
  * dry 요약과 실제 materialization 요약이 같다.
* 점수와 가중:
  * lazy bucket 전체 CPU 절감 +0.250(N = 32, 0.309에서 clip), +0.135(N = 128)
  * V3 대국 +0.054
  * 규칙 효과 +0.0162, +0.0089
  * 규칙 단독 대국 0(구간이 0.5를 포함)
  * 학생 대국 −0.0018
  * 최대 KL은 0.0011 nats(한계 0.025)다.
* V3 대국 이벤트는 부하 protocol 점수를 쓴다. 저부하 민감도는 증거 파일에만 있으므로, R08의 strength 근거가
  그만큼 과대평가되어 있다.
* 단계 판정은 metadata로만 저장되고 점수에 들어가지 않는다. 원래의 P2는 승격되지 않았다.

## 11. Drift watchdog

20단계 모두 `DRIFT162.jsonl`에 기록했다. 기록 항목은 다음과 같다.
* anchor 파일의 SHA-256 재확인(Origin156 anchor, 기반 zip/patch)
* mission과 그 단계의 mission_link
* P2 상태

mission 문장은 C01에서 R01 정정("모델 읽기" → "탐색마다의 table 채우기")을 반영해 고쳤다. 그 뒤로는 바뀌지
않았다.

## 12. 단계별 commit과 원격 증거

| 단계 | head | 단계 | head |
|---|---|---|---|
| R01 | c820442d | C01 | 6ec93685 |
| R02 | 934111dd | C02 | c1fef581 |
| R03 | b2e079be | C03 | e5d9759e |
| R04 | 539e9313 | C04 | a49de41f |
| R05 | 9634afe7 | C05 | c6b7cee4 |
| R06 | 2c457738 | C06 | 14e6435d |
| R07 | c7cd0d78 | C07 | 99393838 |
| R08 | 64d6e210 | C08 | 92bd4f5e (사이에 pre-gate `df1e0aec`) |
| R09 | 909b26a4 | C09 | 04afb955 |
| R10 | e00e972a | C10 | a85536a1 |

매 단계 `git ls-remote`로 원격 head가 같음을 확인했다. close commit과 최종 attestation head는
`FINAL_ATTESTATION162.json`에 있다.

## 13. 백업, 복원, 중복 정리

* 백업 위치는 `/mnt/extdrive/QuartzResearch/quartz_origin162_backups`다. 단계마다 증분 bundle(부모 Origin161
  `a6511dd1` 기준)과 raw CAS manifest를 만들었다.
* 새 bundle은 앞 bundle을 모두 포함한다. 앞 단계 head가 새 head의 조상인지 확인한 뒤에만 이전 bundle을 지웠다.
* 복원 점검(C10 뒤): 부모 branch만 복제한 뒤 C10 bundle을 받으면 게시 head와 tree가 같다. raw 파일 1,601개
  (353.5 MB)를 각자의 store(origin162, parent161)에서 다시 만들어 hash를 확인했다. 실패는 0건이다. 앞 단계 head
  20개가 모두 복원 head의 조상이다.
* 중복 정리(`DEDUP162.json`): store의 객체 996개가 모두 어떤 manifest에서 참조된다. 삭제한 객체는 0개다.
  부모 store의 객체는 그대로 둔다(복원에 필요).

## 14. 수렴 판정 (메타인지)

R09 규칙을 `convergence162.py`가 계산했다. 각 선의 열린 질문 목록은 출처와 함께 파일에 있다.

| 연구선 | 이전 | 이번 | 근거 |
|---|---|---|---|
| 탐색 비용(값-동일 미세 최적화) | converged | converged | 이번에 다루지 않음 |
| 진입 구간 | — | exploring | 새 기제, bucket당 비용 차이 미해명, 큰 판 회귀 |
| CPU 예산 계약 | converged | converged | V3 0건 / V2 11건, 해상도 아래 |
| 배포 | converged | exploring | 대국 점수의 부하 몫, fixed-favourite prior에서 규칙의 대국 붕괴 |
| 결정 규칙 | exploring | exploring | 효과는 크고 설명되지만 P2c·P3b 반증, 새 신경망 결함 |
| 학생 | narrowing | converging | 규칙의 영향 −0.0005, 2r 아래 |
| 인증 | converging | exploring | bootstrap seed에 따른 경계 lane 뒤집힘(열린 질문 증가, R09 엄격 적용) |
| flat-prior | — | exploring | value-side 비대칭, gomoku15_free, 고정 선호 prior |

**회차 판정: 더 집중적인 연구가 필요하다.**

결정 규칙과 진입 구간은 엔진 수준에서 고쳤다. 다만 그 효과가 대국 강도로 이어지는지는 아직 막혀 있다. 막는 것은
신경망 결함(fan-out lane의 prior)과 gate의 부하 민감성이다. 엔진을 더 손보는 것보다 신경망 수리가 먼저다. 회차
사이의 예측 놀람 비율은 0.36으로 Origin161(0.22)보다 높다. 이것도 아직 수렴 단계가 아니라는 신호다.

## 15. 비용 (과학 계산, 엔지니어링, 백업을 따로)

* 과학 계산:
  * 네이티브 15,325 CPU-s: one-pass frontier 9,368, 대국 4,490과 저부하 반복 280, 시간 426, 예산 278,
    동일성 136, 진입 probe·R02 pilot 347
  * C03 진단: GPU 60 s, host CPU 3,981 s
  * 대체된 R02 pilot 실행: 38 CPU-s
* 엔지니어링: release 빌드 374 s(C02), 333 s와 493 s(C08 1·2차), 테스트 132 s와 143 s(wall)
* 게시·백업·검증: 20개 checkpoint에 7.7 CPU-s와 70 s(wall), 복원 점검 0.6 CPU-s

## 16. NEXT163 요약

1. **fan-out lane 신경망 수리(GPU):** 차례 균형 value target으로 수리한다. 대상은 7개 lane과 gomoku15_free다.
   go9_jp·go13의 고정 선호 prior도 먼저 점검한다.
2. **gate 개정:** 대국을 저부하로 두고 수마다 진입을 기록한다. lane 단위 패배 한계와 lane 단위 시간 한계를 둔다.
3. **큰 판 lazy bucket:** 두 실행의 profile, prefetch를 유지하는 lazy 변형, table 재사용, lane별 규칙을 시험한다.
4. **수리된 신경망에서 규칙 재측정**
5. **반복 수에 안정적인 인증**
6. **중단:** 학생 arm 추가와 값-동일 미세 최적화. N = 128에서 인증 학생이 아끼는 탐색 CPU는 많아야 10.7%라서,
   신경망을 더 줄이기 전에 탐색 자체의 비용이 줄어야 한다.

## 17. 그림

* `fig162_1_rules.png`: 규칙 효과(calibration과 test, C06 게시값 표시), 계열별 효과
* `fig162_2_value_side.png`: value head의 차례 분리와 비우세 쪽 동률
* `fig162_3_entry.png`: bucket 수와 R03 모형, 계열별 시간 비, 동시 실행 진입
* `fig162_4_games.png`: 두 규칙에서의 폭별 격차, 대국 점수
* `fig162_5_judgments.png`: 단계 판정

## 18. 한계

* 저부하 반복은 진입 비중이 큰 8개 lane만 다시 두었다. 나머지 15개 lane의 대국은 부하 protocol 값이다.
* 학생 κ는 C06–C07 one-pass 패널(8개 worker)의 탐색 CPU로 쟀다.
* R09의 열린 질문 수는 단계 문서와 NEXT163에서 손으로 목록을 만들어 세었다.
* lazy bucket의 bucket당 비용 차이와 큰 판 회귀의 원인(prefetch를 끈 것인지, 탐색 중 할당인지)은 가르지 못했다.
* go19 대국은 수 제한 안에서 끝나지 않는다.
* P2는 계속 별도·미승격이다.
