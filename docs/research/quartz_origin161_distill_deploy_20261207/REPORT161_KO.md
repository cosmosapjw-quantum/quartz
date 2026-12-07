# Quartz Origin161 보고서 — V2 bundle의 배포 판정, GPU 학생 신경망, 결정 규칙 결함, 연구선별 수렴 판정

작성: 2026-12-08 (KST). 브랜치 `research/quartz-origin161-distill-deploy-20261207`, 부모 Origin160
`57ece99d`. 모든 실험·학습·빌드·게시·백업은 워크스테이션(Ryzen 9 5900X 12코어/24스레드, RTX 3070 8 GB)에서
Desktop Commander shell로 실행했다. 그림과 portable 패키지는 게시된 브랜치를 클라우드 컨테이너로 가져와 만들었다.

## 1. 요약

이번 회차의 요청은 세 가지였다. GPU를 본격적으로 쓰는 것, 매 단계마다 novelty/significance와 production
deploy 가능성을 판정하는 것, 연구가 수렴 중인지 메타인지적으로 판별하는 것이다.

* **탐색 비용과 CPU 예산 계열은 끝났다.** `QUARTZ161_V2=1`(package V + root minimum + robust deadline +
  allocator residency)은 1,472개 고정-N 질의에서 Origin160과 결정이 같다. Origin160 C08 예산의 8,832개
  CPU-예산 질의에서 1.5배 초과는 1건(진입 비용 초과, 계약상 허용), 3배 초과는 0건이다. 같은 세션의 Origin160
  설정은 각각 36건, 24건이었다. 같은 결정에서 질의 CPU는 N = 128에서 7.1% [4.5%, 9.6%] 줄었고(비율 V/V2 =
  1.076), page fault는 모든 lane에서 0이 됐다. R09 규칙으로 다시 계산하면 같은 종류의 변경으로 더 얻을 수 있는
  몫의 상한은 질의 CPU의 2.1%로, 기준 5%보다 작다.
* **V2 bundle은 D3(기본 배포)다.** 게시된 head에서 클린 빌드한 실행 파일이 C02 실행 파일과 비트 단위로 같고,
  네이티브 테스트 전체(846개 통과, 0개 실패, 89개 ignore)가 통과했다. 같은 수당 CPU의 대국에서 V2는 Origin160
  릴리스를 0.535 [0.504, 0.567]로 이겼다.
* **학생 계열은 음의 결론으로 좁혀졌다.** GPU로 1,518개 학생(23 lane × 66)을 학습했다. 학습 쪽 대리 지표에서는
  stake 가중(LW)과 앙상블 증류(KS, KSW)가 효과를 냈지만, 네이티브 탐색 결정에서는 L과의 차이가 0.003 이하로
  사라졌다. 폭을 줄인 학생이 아끼는 탐색 CPU는 많아야 9.8%(chess960)이고 13개 lane에서는 측정되지 않았다.
  인증된 학생은 같은 CPU 대국에서 L-w32에 0.476 [0.448, 0.502]로 마진 0.45를 0.002 차이로 넘지 못했다.
  폭을 늘린 학생(64, 128)은 폭 32보다 typed regret이 0.0025–0.0043 낮았다.
* **C09 진단에서 결정 규칙 결함을 찾았다.** 이 결함은 Origin160 릴리스와 V2가 같이 가진 것이다. 온도 0에서
  방문 수가 같으면 prior가 가장 낮은 수를 고른다. 23개 lane의 736개 국면에서 N = 32는 298개(40%), N = 128은
  171개(23%)가 동률이었고, 그중 468/469개에서 최저 prior 수가 선택됐다. 시뮬레이션 없이 답하면 package V는
  prior상 가장 가능성이 낮은 합법수를 둔다(727/736). 수당 예산에는 매 탐색의 모델 읽기가 들어 있어, 부하가 크면
  작은 예산에서는 두 엔진 모두 탐색 없이 답한다. go5_cn에서 V2가 진 원인이 이것이었다.
* **수렴 판정**(R09 규칙 재적용): cost converged, budget converged, deployment converged(D3), selection
  converging, students narrowing, 결정 규칙 exploring. 탐색 비용을 더 줄이는 연구는 멈추고, 결정 규칙과 동결
  네트워크의 prior 품질에 집중해야 한다. P2는 계속 별도·미승격이다.
* **비용**: 네이티브 과학 계산 14,371.0 CPU-s(Origin160 21,480.8), GPU 학습 3,868.6 GPU-s와 폐기된 첫 C04 시도
  486.6 GPU-s(Origin160 1,423.7), 백업·검증 23.4 CPU-s와 복원 검사 1.8 CPU-s(Origin160 16.2 CPU-s).

## 2. 실행 환경과 절차

* 원 저장소(`quartz`)와 Origin160 기준 worktree는 건드리지 않았다. 작업은 독립 worktree
  `quartz_origin161_distill_deploy_20261207`과 run 디렉터리 `..._run_20261207`에서만 했다.
* 20개 단계(R01–R10, C01–C10)는 모두 같은 checkpoint를 거쳤다. 단계마다 후보 등록, drift watchdog(역사 anchor
  3개 재확인, 보호 bytes, mission link, P2 상태), commit, 원격 push와 head 대조, 증분 git bundle, raw 파일의
  SHA 주소 CAS 백업, readback 순서다. 새 bundle이 검증되고 이전 head가 새 head의 조상으로 확인된 뒤에만 이전
  단계 bundle을 지웠다.
* 단계마다 novelty(N0–N3), significance(S0–S3), deploy level(D0–D3), 수렴(exploring / narrowing /
  converging / converged)을 판정해 `JUDGMENTS161.jsonl`과 후보 기록에 남겼다. 판정 기준은 R01에서 고정했다.
  이 판정들은 MathHarness161에서 점수에 들어가지 않는 metadata로만 쓴다.
* 앞당겨 실행한 작업은 해당 단계 문서에 밝혔다. C03의 U 추출은 이론 루프 중에, C06 regime panel은 C05
  게시 전에, C07 평가는 C04 lane이 끝나는 대로 lane별로 실행했다. C09 진단(4절)은 대국을 마친 뒤 추가했다.
* 이 연구와 무관한 작업(metroflow, rodas5p 빌드)이 00:55–01:12에 load average를 50–98까지 올렸다. 그
  프로세스들은 건드리지 않았다. C05 timing은 사전에 고정한 시작 규칙(load < 16)으로 01:17–01:20에 돌았다.
  C09 대국은 C08 빌드(4 job)와 같은 시간에 8 worker로 돌았고, 이 부하가 go5_cn 결과에 영향을 줬다(5절).

## 3. 단계별 결과와 판정

| 단계 | 핵심 결과 | N | S | D | 수렴 |
|---|---|---|---|---|---|
| R01 | package V의 잔여 비용 지도(메모리 작업 26%)와 판정 기준 | N1 | S2 | D0 | narrowing |
| R02 | robust deadline 규칙(guard + 기하 상한): 재생 8,832 질의에서 1.5배 초과 0, 최대 1.17배 | N2 | S2 | D1 | converging |
| R03 | allocator residency: page fault 0, 작은 lane CPU 3–11% 감소. Origin160 C09 과주행은 대부분 machine load | N0 | S1 | D2 | converging |
| R04 | Holm step-down 폭 인증(정지 행과 분리된 calibration root): 17 lane vs 14 | N1 | S2 | D0 | narrowing |
| R05 | stake 가중이 raw proxy 격차의 14–36%를 줄임; frozen-teacher 증류 반증 | N2 | S2 | D0 | exploring |
| R06 | 누출 없는 비표지 집합 U; U를 쓴 KSW가 raw 격차의 32–41%를 줄임 | N1 | S2 | D0 | exploring |
| R07 | 같은 CPU에서 폭의 손익분기 규칙; GPU 서빙은 순차 탐색에서 50–7,000배 느림 | N1 | S2 | D0 | narrowing |
| R08 | 7개 기준 production gate; Origin160 package = D1(예산 꼬리) | N0 | S2 | D0 | converging |
| R09 | 연구선별 수렴 규칙(기하 꼬리 상한 + 부호 반전·놀람 조건) | N2 | S3 | D0 | converging |
| R10 | 실행 계약 고정, 예측 9개, 계산 예산 | N0 | S2 | D0 | narrowing |
| C01 | CONTRACT161과 기준 identity | N0 | S1 | D0 | narrowing |
| C02 | 네이티브 스위치, 빌드 `988608b7`, 테스트 65/0, identity 1,472/1,472 × 5 arm | N1 | S2 | D1 | converging |
| C03 | U 663,515 위치(23 lane), 누출·무결성 검사 통과 | N1 | S1 | D0 | narrowing |
| C04 | GPU 학생 1,518개; 공유 action index의 네이티브 prior 규약 발견·반영 | N1 | S1 | D0 | narrowing |
| C05 | V/V2 = 1.076 [1.047, 1.106] (N = 128), 결정 동일, fault 0; κ₆₄ 1.01, κ₁₂₈ 1.05–1.09 | N1 | S2 | D2 | converging |
| C06 | V2 예산 기준 통과(1/8,832, 3배 초과 0) | N1 | S2 | D2 | converged |
| C07 | 네이티브 결정에서 학생 arm 효과 ≤ 0.003; 폭 64/128이 32보다 나음; 20 lane에 학생 인증 | N2 | S2 | D0 | exploring |
| C08 | 게시 head 클린 빌드가 C02와 비트 동일, 전체 테스트 846/0; bundle D2(대국 대기), 학생 D2 7·D1 13·D0 3 | N0 | S2 | D2 | converging |
| C09 | V2 vs V 0.535 [0.504, 0.567] → bundle D3; 학생 0.476 [0.448, 0.502] 마진 미달; 동률 규칙·무탐색 답 결함 진단 | N1 | S3 | D3 | narrowing |
| C10 | MathHarness161(15 admitted + 7 diagnostic, KL 7.9 × 10⁻⁵); 예측 7/9; R09 판정 | N1 | S2 | D0 | converging |

20개 단계의 판정 분포: novelty N0 5, N1 11, N2 4; significance S1 4, S2 14, S3 2; deploy D0 13, D1 2, D2 4,
D3 1; 수렴 exploring 3, narrowing 8, converging 8, converged 1.

R10에서 고정한 예측 9개 중 7개가 맞았다. 틀린 두 개는 모두 학생 계열이다. P6(KSW가 LW보다 낫다)은 KSW − LW가
+0.0014 [−0.0010, 0.0037]로 반증됐다. P7(폭 64/128은 폭 32와 ±0.003 안에서 같다)은 폭 64가 N = 32에서 −0.0031
[−0.0057, −0.0005]로 더 나아 반증됐다.

## 4. 게임·네트워크별 결과와 한계

배포 학생은 C07 인증과 검증을 통과한 폭 32 미만의 학생이다. 학생 gate는 C08/C09의 수준이다. V/V2 CPU는 같은
결정에서 package V 질의 CPU를 V2로 나눈 값이다. 대국 점수 옆 괄호는 완료된 대국 수다. 동률 위치는 32개 개시
국면 중 최다 방문 수가 동률인 국면 수다(V2, 동결 L-w32). lane별 수치에는 구간이 없다. 추론적 진술은 C05–C09의
여섯 계열 macro로만 한다.

| lane | 배포 학생 | 학생 gate | V/V2 CPU (N = 128) | V2 vs V | 학생 vs L-w32 | 동률 위치 N = 32 / 128 |
|---|---|---|---|---|---|---|
| chess | KSW-w2 | D2 | 1.023 | 0.550 (60) | 0.388 (49) | 11 / 5 |
| chess960 | KSW-w2 | D2 | 1.054 | 0.493 (69) | 0.500 (64) | 3 / 2 |
| go13_cn | KSW-w2 | D1 | 1.044 | 0.417 (24) | 0.461 (89) | 16 / 16 |
| go13_jp | KSW-w2 | D1 | 1.022 | 0.566 (83) | 0.406 (69) | 0 / 0 |
| go13_kr | KSW-w2 | D2 | 1.053 | 0.550 (20) | 0.519 (54) | 16 / 16 |
| go19_cn | KSW-w2 | D1 | 1.092 | — (0) | — (0) | 16 / 16 |
| go19_jp | KSW-w2 | D1 | 1.055 | 0.000 (2) | — (0) | 16 / 16 |
| go19_kr | KS-w4 | D1 | 1.103 | 0.667 (3) | — (0) | 16 / 16 |
| go5_cn | 없음 (L-w32 유지) | D0 | 1.037 | 0.271 (96) | — | 24 / 16 |
| go9_cn | KSW-w2 | D2 | 1.050 | 0.609 (92) | 0.522 (92) | 16 / 6 |
| go9_jp | L-w16 | D1 | 1.012 | 0.611 (95) | 0.430 (79) | 30 / 0 |
| go9_kr | L-w2 | D1 | 0.962 | 0.517 (87) | 0.569 (87) | 16 / 2 |
| gomoku15_caro | LW-w2 | D2 | 1.093 | 0.521 (96) | 0.458 (96) | 16 / 16 |
| gomoku15_free | L-w8 | D1 | 1.032 | 0.417 (96) | 0.583 (96) | 0 / 0 |
| gomoku15_omok | KSW-w4 | D1 | 1.089 | 0.479 (96) | 0.406 (96) | 13 / 1 |
| gomoku15_renju | LW-w2 | D1 | 1.098 | 0.406 (96) | 0.562 (96) | 14 / 1 |
| gomoku15_std | KSW-w2 | D1 | 1.063 | 0.531 (96) | 0.573 (96) | 4 / 0 |
| gomoku7 | 없음 (L-w32 유지) | D0 | 1.120 | 0.562 (96) | — | 0 / 0 |
| gomoku9 | L-w4 | D2 | 1.081 | 0.542 (96) | 0.531 (96) | 16 / 12 |
| gravity_connect4 | 없음 (L-w32 유지) | D0 | 1.101 | 0.531 (96) | — | 3 / 5 |
| hex5 | KS-w16 | D1 | 1.122 | 0.562 (96) | 0.490 (96) | 31 / 7 |
| rapfi15 | KSW-w8 | D2 | 0.994 | 0.490 (96) | 0.510 (96) | 16 / 16 |
| tictactoe | KS-w16 | D1 | 1.082 | 0.635 (96) | 0.443 (96) | 5 / 2 |

한계는 다섯 가지다.

* go19 세 lane은 대국이 거의 모두 수 제한(ply limit)에 걸려 기력 근거가 없다.
* go13_cn과 go5_cn의 V2 열세는 기준 쪽 사정에서 나왔다. go13_cn에서는 package V가 예산을 18–19% 넘겨 썼다.
  go5_cn에서는 기계 부하로 진입 비용이 예산을 넘었다(5절).
* go9_kr(0.962)과 rapfi15(0.994)는 V2가 package V보다 질의 CPU를 더 쓴 lane이다.
* 학생이 탐색 CPU를 측정 가능하게 줄인 lane은 7개다(chess 1.091, chess960 1.109, go13_kr 1.055, gomoku9 1.066,
  gomoku15_caro 1.042, go9_cn 1.036, rapfi15 1.012; L-w32/학생 비율). 나머지 13개 lane은 D1이다.
* 7개 lane(go13_cn, go13_kr, go19 세 lane, gomoku15_caro, rapfi15)에서는 동결 네트워크의 prior가 한쪽 차례에서
  거의 균일하다. 이 lane들의 절대 regret과 기력은 탐색보다 결정 규칙을 더 많이 반영한다.

## 5. C09 진단: 부하, 동률 규칙, 시뮬레이션 없는 답

대국을 마친 뒤 go5_cn의 V2 열세(0.271)를 추적하는 진단을 추가했다(107.3 CPU-s, 과학 계산으로 집계). 게이트
입력은 하나도 바꾸지 않았다.

*부하.* 첫 seed의 go5_cn 32판(같은 개시, 예산 0.80 ms/수, 수 제한, seed, 실행 파일)을 1, 8, 16개 사본으로 동시에
다시 두었다. 시작 시 load average는 0.3이었다.

| 동시 사본 | V2 점수(사본 평균) | 진입 CPU / 예산 중앙값 (V2 / V) | 수당 시뮬레이션 중앙값 (V2 / V) |
|---|---|---|---|
| 1 | 0.419 | 0.20 / 0.23 | 100 / 94 |
| 8 | 0.156 | 1.31 / 1.33 | 1 / 0 |
| 16 | 0.096 | 3.27 / 3.30 | 1 / 0 |

C08 테스트 빌드 옆에서 같은 32판을 다시 두었을 때 V2 점수는 0.563이었다. 한 수의 진입 구간에는 매 탐색의 모델
읽기(`per_search_exact_bytes`)가 들어 있다. 경합이 크면 진입 비용만으로 예산을 넘는다. 그러면 package V는
시뮬레이션 0회로 멈추고, V2는 root minimum 계약 때문에 1회를 돌린 뒤 멈춘다. 본 대국의 go5_cn 수당
시뮬레이션 중앙값은 25–47로 유휴 상태의 3분의 1이었다. 본 대국에서는 수별 진입 비용을 기록하지 않아, 이
영역에 들어간 수의 비율은 알 수 없다.

*탐색 없이 둘 때의 답.* 온도 0의 결정은 root 간선 방문 수의 `max_by_key`다(src/mcts/root.rs). Rust의
`max_by_key`는 마지막 최댓값을 돌려주고, 측정된 선택은 prior 내림차순으로 저장된 간선에서 마지막 최댓값을 고른
결과와 같다. 그래서 시뮬레이션 0회에서 package V는 prior상 가장 가능성이 낮은 합법수를 둔다(23 lane의 736
국면 중 727). V2는 1회 시뮬레이션 뒤 prior 최댓값 수를 둔다(go5_cn 32국면 중 30). go5_cn 동결 네트워크의
prior 최댓값은 pass인 경우가 많다. 16개 사본에서 V2의 수 3,608개 중 1,678개가 pass였고, V는 3,830개 중
482개였다. 면적 계가에서는 상대가 돌을 계속 놓는 동안 pass하는 쪽이 진다. 경합 아래 이 lane의 대국은 두
탐색이 아니라 두 고정 답 규칙을 비교한 셈이다.

*인증 크기에서의 동률.* 같은 규칙은 최다 방문 수가 동률인 모든 탐색 결정에 적용된다. 736개 국면에서 N = 32는
298개(40%), N = 128은 171개(23%)가 동률이었다. 동률 간선의 prior는 모두 서로 달랐고, 각각 297개와 171개에서
prior가 가장 낮은 간선이 선택됐다. N = 128 동률 171개 중 112개는 각 시뮬레이션이 새 간선을 연 N-way 동률이다.
go13_cn, go13_kr, go19 세 lane, gomoku15_caro, rapfi15에서 각각 16개 국면이고, N = 32에서도 같은 국면이다.
이 국면들에서 동결 네트워크의 최대 prior는 0.004–0.016이다. 나머지 16개 국면에서는 0.996–0.999였다
(gomoku15_caro는 0.46–0.57). 조사한 세 lane(go19_cn, gomoku15_caro, rapfi15)에서 평평한 국면은 정확히 기보
길이가 홀수인 국면, 즉 한쪽 차례였다.

*의미.* C02–C09의 모든 비교는 양쪽이 같은 규칙을 썼으므로 쌍대 결과(identity, timing, 예산, arm·폭 효과, 두
대국)는 만들어진 엔진에 대해 유효하다. N ≤ 128의 절대 regret과 기력에는 이 규칙의 비용이 들어 있다.
prior가 평평한 lane일수록 그 비용이 크다. 폭이 좁은 학생이 이 규칙으로 더 잃는지(prior가 평평할수록 동률이
많다)는 아직 검증하지 않았다. 동률을 prior 순으로 깨고 무탐색 답을 prior 최댓값으로 바꾸면, 이 국면들의
23–40%에서 고정-N 결정이 바뀌고 package V와의 identity가 설계상 깨진다. 그래서 이번 회차에서 고치지 않고
Origin162의 첫 gate cycle로 넘긴다.

## 6. Origin160과 비교

| 항목 | Origin160 | Origin161 |
|---|---|---|
| 같은 결정에서 질의 CPU (N = 128) | package V가 이전 설정보다 1.450배 빠름 | V2가 package V보다 1.076배 빠름(두 비율의 곱은 약 1.56배; 직접 측정한 값은 아님) |
| CPU 예산 꼬리 (8,832 질의) | 1.5배 초과 37건 | 1.5배 초과 1건, 3배 초과 0건 |
| 배포 수준 | D1 (예산 기준 미달) | D3 (모든 기준 통과) |
| 같은 CPU 대국 | V on 대 off 0.574 [0.545, 0.602] | V2 대 Origin160 릴리스 0.535 [0.504, 0.567] |
| 학생 | 폭 32가 좁은 학생보다 N = 32에서 0.003–0.008 나음 | 학습 방식(LW, KS, KSW)의 네이티브 효과 ≤ 0.003; 폭 64/128이 32보다 나음 |
| 예측 적중 | 놀람 비율 0.357 | 7/9 적중, 놀람 비율 0.222 |
| 네이티브 과학 CPU | 21,480.8 CPU-s | 14,371.0 CPU-s (−33%) |
| GPU 학습 | 1,423.7 GPU-s | 3,868.6 GPU-s (2.7배) + 폐기 486.6 GPU-s |
| 백업·검증 | 16.2 CPU-s | 23.4 CPU-s (+ 복원 검사 1.8 CPU-s, 47.9 s) |

Origin161의 네이티브 CPU 내역은 frontier 9,178.0, 대국 2,872.7, 비표지 추출 1,156.2, timing 604.3, regime 243.0,
identity 209.5, C09 진단 107.3 CPU-s다. GPU 내역은 C04 학생 학습 2,390.3, R05/R06 pilot 1,478.3 GPU-s다. 공유
action index 결함으로 폐기한 첫 C04 시도(486.6 GPU-s)는 따로 적었다. 엔지니어링 비용(C08 클린 빌드 433 s, 전체
테스트 119 s)과 백업·검증 비용은 과학 계산과 섞지 않았다.

## 7. MathHarness161 가중치와 mutation registry

`harness161.py`는 `harness160.py`에서 파생했다(식별자 160 → 161, 부모 SHA `7c29b42a…`/`a6344c0d…`). 그 뒤
Origin161 단위를 손으로 등록했다: R02 예산 꼬리, R03 bundle CPU, 학생 arm과 상향 폭의 regret 차이, 인증 수와
GPU 초(진단), gate 수준(`deploy` namespace, 점수 없는 metadata), C09 결정 규칙 진단(진단). 22개 사건 중 15개가
점수에 들어갔고 7개는 진단이다. KL은 최대 7.9 × 10⁻⁵ nats(한계 0.025)다. dry 요약과 실제 materialization이
같다(`equals_dry_run = true`).

| namespace / unit / 계약 | 후보 | 점수 | 가중치 |
|---|---|---|---|
| cost / complete_cpu_saving_V2_vs_V / N = 128 | N161-R03 | +0.0703 | 0.0528 |
| cost / complete_cpu_saving_V2_vs_V / N = 32 | N161-R03 | +0.0440 | 0.0517 |
| regime / overshoot_share_reduction_over_1_5 | N161-R02 | +0.0040 | 0.0502 |
| strength / score_rate (V2 vs V) | N161-R08 | +0.0036 | 0.0501 |
| decision / upward_vs_w32 / N = 128, 32 | N161-R07 | +0.0034, +0.0028 | 0.0501 |
| decision / vs_L_same_width (LW) / N = 32, 128 | N161-R05 | +0.0009, +0.0007 | 0.0500 |
| decision / vs_L_same_width (KS, KSW) / N = 32, 128 | N161-R06 | +0.0001, +0.0008 | 0.0500 |
| strength / score_rate (학생 vs L-w32) | N161-R04 | +0.0000 | 0.0499 |

mutation registry(`MUTATIONS161.json`)는 역사 맥락 1,171개(Origin160에서 상속한 1,151개 + Origin160 최종 후보
20개)를 유지한다. 역사 구성요소의 실패 상태 승격과 새 경험 credit은 0건이다. 가중치 변화는
`WEIGHT_TRANSITIONS161.json`(8개 계약)에 있다. 20개 단계 판정은 metadata로만 들어가고 점수에는 들어가지 않는다
(`judgments_enter_scores = false`). 원래 P2는 승격되지 않았다.

## 8. Drift watchdog

20개 단계 모두에서 watchdog이 통과했다(`DRIFT161.jsonl`, 20행). 매 단계에서 역사 anchor 세 개를 다시 확인했다:
`docs/THESIS.md`(`7241ad0c`), `docs/CONTROLLER_NOTES.md`(`15f3a198`),
`docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md`(`3bcaa435`)이고 SHA-256이 모두 같았다. 보호
bytes는 바뀌지 않았다. mission("전체 지불 계산량 대비 root 결정 품질, 일반 내부 PUCT, 결정을 바꾸지 않는 배포 가능한
탐색 비용 감소, 과적합하지 않은 비교자 대비 학생 품질, 같은 전체 CPU에서 판정")과 각 단계의 mission link를
기록했다. P2 상태는 20개 단계 모두 "별도·미승격"이었다.

## 9. 단계별 commit과 원격 증거

각 단계 commit은 원격 push 뒤 `git ls-remote`로 head를 대조했다(`PUBLICATION161.jsonl`).

| 단계 | head | 단계 | head | 단계 | head | 단계 | head |
|---|---|---|---|---|---|---|---|
| R01 | `8af60df1` | R06 | `e41dd672` | C01 | `9a8b775b` | C06 | `a3812337` |
| R02 | `c128fed5` | R07 | `09597622` | C02 | `c0e88ef8` | C07 | `1578b460` |
| R03 | `3cd03975` | R08 | `9fcc4a87` | C03 | `427f8c0e` | C08 | `97dc844c` |
| R04 | `678903da` | R09 | `20428bdd` | C04 | `3e5a0d29` | C09 | `367addf7` |
| R05 | `8c34e834` | R10 | `9f2a38ac` | C05 | `5bd96b81` | C10 | `9984f0d5` |

C10 뒤에 close commit(이 보고서, NEXT162, 증거, harness materialization)과 FINAL commit(패키지·그림·복원 검사
attestation)이 이어진다. 두 head는 `FINAL_ATTESTATION161.json`과 원격 브랜치에 있다.

## 10. 백업, 복원, 중복 정리

* 단계마다 증분 git bundle과 raw 파일의 SHA 주소 저장(외장 드라이브 `/mnt/extdrive/QuartzResearch/
  quartz_origin161_backups`)을 만들고 다시 읽어 확인했다. 백업 비용은 20개 단계 합계 23.4 CPU-s, 96.3 s wall이다.
* 복원 검사(`RESTORE161.json`, C10)는 다음을 확인했다.
  * Origin160 부모 브랜치만 복제한 저장소에 C10 bundle을 가져와 복원했다. 복원한 head와 tree는 원격 head
    `9984f0d5`와 같았다.
  * C10 manifest의 raw 파일 5,427개(798.8 MB)를 저장소에서 꺼내 다시 해시했다. 실패는 0건이었다.
  * 이전 19개 단계 head가 모두 복원 head의 조상이었다. 그래서 checkpoint에서 지운 19개 단계 bundle은 남은 C10
    bundle의 중복이었다.
  * 비용은 1.8 CPU-s, 47.9 s wall이다.
* 중복 감사(`DEDUP161.json`):
  * Origin161 객체 저장소에는 4,116개 객체(773.3 MB)가 있다.
  * manifest가 참조하지 않는 객체는 0개, 부모 저장소와 겹치는 객체도 0개다.
  * 삭제한 객체는 0개다. 참조된 객체는 각 기록에 고유하다. Origin160 이하의 이전 누적 백업은 이번 복원이 부모
    저장소를 쓰므로 그대로 두었다.

## 11. 수렴 판정 (메타인지)

R09 규칙: 회차별 이득이 g_{r+1} ≤ q g_r로 줄면, 같은 종류의 변경으로 더 얻을 수 있는 몫은 g_r q/(1 − q) 이하다.
이 꼬리 상한을 계열별 기준 θ_S와 비교하고, 부호 반전과 놀람 조건을 함께 본다(`CONVERGENCE161.json`).

| 계열 | 근거 | 판정 |
|---|---|---|
| cost | 이득 0.220 → 0.310 → 0.070, q = 0.227, 꼬리 상한 0.021 < 0.05, P3 적중 | **converged** |
| budget | init-only 79 → 1.5배 초과 37 → 1건(3배 초과 0), P2 적중 | **converged** |
| deployment | D1 → D3, P8·P9 적중 (C09 놀람 기록) | converged |
| selection | Holm step-down 고정, arm별 14–16 lane 인증 | converging |
| students | 네이티브 이득이 해소된 arm 없음, P6·P7 반증 | narrowing |
| decision rule | C09에서 새로 열림: 동률 40%/23%, 최저 prior 선택 468/469, 무탐색 답 = 최저 prior 727/736, 기력 효과 미측정 | **exploring** |
| P2 | 별도 gate | 미승격 |

판정을 읽는 방법은 다음과 같다. Origin159–161을 움직인 두 질문, 곧 탐색 한 번의 비용과 CPU 예산 계약은 답이
났다. 같은 종류의 변경을 한 회차 더 해도 얻을 수 있는 몫은 질의 CPU의 약 2%로 추정된다. V2 bundle은 동결된
기준을 모두 통과했다. 학생 계열에서는 CPU를 아끼려고 네트워크를 줄이는 방향이 사실상 닫혔다. 좁은 네트워크가
아끼는 CPU는 많아야 9.8%이고 대개 측정되지 않는다. 기력에 대한 질문은 열려 있다.

이번 회차에서 가장 중요한 메타인지적 판단은 C09 진단이다. 이 측정 체계의 결정 단계 자체에 결함이 있었다.
최다 방문 수가 같으면 prior가 가장 낮은 수를 고르고, 탐색이 없으면 가장 가능성이 낮은 수를 둔다. 이 결함은
이번 회차와 Origin160 실행 파일의 모든 측정에 양쪽으로 똑같이 들어가 있었다(Origin159 실행 파일은 확인하지
않았다). 그래서 비교 결론은 유지되지만, 절대 regret과 기력,
그리고 폭과 학생에 관한 결론 일부(P6, P7, 상향 폭 이득)는 이 규칙을 고친 뒤 다시 재야 한다. 따라서 연구 전체는
수렴하지 않았다. 집중 연구가 필요한 곳은 결정 규칙(동률 처리, 무탐색 답, 진입 비용 안의 모델 읽기)과 동결
네트워크의 prior 품질(7개 lane에서 한쪽 차례가 균일 prior)이다. 탐색 비용을 더 줄이는 미세 최적화는 멈춘다.

## 12. NEXT162 요약

`NEXT162.md`가 권위다. 순서는 다음과 같다.

1. 동률을 prior 순(다음은 수 번호)으로 깨고 무방문 root는 prior 최댓값으로 답하는 V3 후보를 만든다. 스위치는
   기본 off로 둔다. 자체 gate cycle에서 identity 기준을 "최다 방문이 유일한 곳에서는 V2와 같은 결정, 동률에서는
   prior 순 규칙"으로 바꾼다. 측정은 C07 test root의 쌍대 regret과 V3 대 V2 대국이다. 예측은 R10에서 실행 전에
   고정한다.
2. 모델 읽기를 수 예산 밖으로 뺀다(프로세스당 digest 기준 캐시). 또는 배포 부하에서의 진입 p99로 예산 하한을
   정한다. 동시 사본 1/8/16 실험을 다시 하고, 모든 대국에서 수별 진입 비용을 기록한다.
3. 같은 test root와 같은 학생으로 학생·폭 계열을 V3에서 다시 잰다(재학습 없음).
4. 7개 lane의 한쪽 차례 균일 prior를 조사한다(차례 인코딩, 학습 데이터 균형). 결함이 있을 때만 GPU로 재학습한다.
5. 1–3이 끝날 때까지 탐색 비용 미세 최적화와 새 학생 arm은 하지 않는다.

## 13. 그림

* `fig161_1_budget_tail.png`: 예산의 x배를 넘는 질의 수. V2, 같은 세션의 Origin160 설정, Origin160 C08 기록(C06).
* `fig161_2_students.png`: (a) 같은 폭에서 LW, KS, KSW − L의 typed regret. (b) 모든 arm·폭 − L-w32(N = 32), 폭
  64/128 포함(C07).
* `fig161_3_deploy.png`: (a) 계열별 질의 CPU V/V2(N = 32, 128; C05). (b) 20개 단계의 판정.
* `fig161_4_decision_rule.png`: (a) go5_cn에서 동시 사본 수에 따른 V2 점수와 진입 CPU/예산. (b) lane별 최다 방문
  동률 국면 수(N = 32, 128)와 한 번씩 방문한 N-way 동률(C09 진단).

그림은 클라우드 컨테이너에서 게시된 브랜치의 `FIGDATA161.json`으로 그렸다(`figures161.main`, claude-science 그림
스타일 helper).

## 14. 한계와 정정

* 결정 규칙 결함의 기력 효과는 아직 재지 않았다. 빈도만 쟀다.
* go5_cn 본 대국의 진입 비용은 기록하지 않았다(lifetime-only protocol log). 부하 영향은 재현 실험으로만 보였다.
* 학생 학습의 대리 지표 이득(raw-policy proxy)은 네이티브 이득이 아니다. KS/KSW를 네이티브 개선으로 쓰지 않는다.
* 정정 두 건은 게시된 문서에 덧붙여 적었다. C05의 "7.6% 절감"은 7.1%다(비율 1.076 → 1 − 1/1.076). C08의
  "좁은 네트워크는 탐색 CPU를 많아야 11% 아낀다"는 9.8%(chess960, 비율 1.109)다.
* C07 평가와 C09 대국은 이 연구와 무관한 작업과 같은 시간에 돌았다. lane별 CPU 비율에는 그 잡음이 들어 있다.
