

## Origin163 재개 (Origin162 C10 이후 덧붙임, 2026-12-08)

- 권위: `docs/research/quartz_origin162_decision_rule_20261208/NEXT163.md`, `MATHHARNESS162.json`,
  `EVIDENCE162.json`, `CONVERGENCE162.json`, `FINAL_ATTESTATION162.json`. Origin161 이하 정본은 계보로 유지한다.
- 정정 (Origin161 고정 사실 4의 마지막 문장): 수 예산 안의 진입 비용은 모델 읽기가 아니라 탐색마다 새로 채우는
  transposition table이다(R01). 이 문장은 틀렸다.
- 고정 사실 1 (결정 규칙): 23 lane × 256 test root, frozen hidden-32에서 V2의 macro typed regret은 0.0949
  (N = 32), 0.0661 (N = 128)이다. hybrid 규칙(n* ≥ 2 동률은 평균 가치, n* ≤ 1은 prior, 엔진 override 유지)은
  0.0162 [0.0128, 0.0197], 0.0089 [0.0082, 0.0097] 낮추고 어느 계열도 +0.0002 넘게 나빠지지 않는다. 다만 같은
  CPU 대국에서 규칙 단독은 부하 프로토콜 0.494 [0.465, 0.521](D1), 저부하 합성 0.525 [0.499, 0.551]이고,
  go13_cn·go13_kr에서는 비우세 쪽 prior의 고정 선호(pass) 때문에 대국이 무너진다(0.05–0.17).
- 고정 사실 2 (보고 필드): `memory.origin162.decision.last`는 방문 규칙의 마지막 최대값이다. 엔진의 수는
  `native`다. override(강제 승리, 재투자)에서 둘이 다르며, V2 기준선은 엔진의 수다(C07 정정).
- 고정 사실 3 (lazy bucket): 값이 같다(I1, replay, E4). 질의 CPU V2/lazy는 1.448 (N = 32), 1.156 (N = 128)
  macro지만 N = 128에서 23 lane 중 16개가 더 느리다(13–19줄 판 5–16%). 진입은 4배 짧고, 16개 동시 프로세스에서
  go5_cn 진입이 수 예산의 2.57배에서 0.05배로 줄어든다.
- 고정 사실 4 (gate): 게시 head 클린 빌드는 test 전용 한 줄 수정(`df1e0aec`) 뒤 C02 실행 파일과 비트 단위로
  같다(856/0/89). lazy D3, V3 D3(부하 프로토콜 대국 0.582; 저부하 합성 0.507), 규칙 단독 D1, prior 규칙 D1,
  학생 D1 21 lane·D0 2 lane. V3와 lazy bucket을 기본값으로 켜는 것은 아직 권하지 않는다.
- 다음 작업의 순서: fan-out lane 신경망 수리(GPU) → gate 개정(저부하 대국, lane 단위 한계) → 큰 판 lazy bucket →
  수리된 신경망에서 규칙 재측정 → 반복 수 안정적인 인증. 학생 arm 추가와 값-동일 미세 최적화는 멈춘다.
- P2(Gomoku7 full-NN evaluation ≥ 30% 감축과 원 비열등성)는 계속 별도·미승격이다.
