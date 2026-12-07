

## Origin162 재개 (Origin161 C10 이후 덧붙임, 2026-12-08)

- 권위: `docs/research/quartz_origin161_distill_deploy_20261207/NEXT162.md`, `MATHHARNESS161.json`,
  `EVIDENCE161.json`, `CONVERGENCE161.json`, `FINAL_ATTESTATION161.json`. Origin160 이하 정본은 계보로 유지한다.
- 고정 사실 1 (V2 bundle, D3): `QUARTZ161_V2=1`(package V + root minimum + robust deadline + allocator residency)은
  고정-N 결정이 package V와 같다. N = 128 질의 CPU는 7.1% 적다(V/V2 = 1.076 [1.047, 1.106]). page fault는 0이다.
  Origin160 C08 예산의 8,832 질의에서 1.5배 초과는 1건(진입 비용 초과)이고 3배 초과는 0건이다. 같은 CPU 대국에서
  Origin160 릴리스에 0.535 [0.504, 0.567]. 게시 head 클린 빌드는 C02 실행 파일과 비트 단위로 같고 전체 테스트
  846/0이다.
- 고정 사실 2 (학습 규약): 여러 합법 수가 같은 action index를 쓰면 네이티브 prior는 그 action의 확률을 수들
  사이에 고르게 나눈다. 학습기는 slot logit `l[a(m)] − ln n[a(m)]`을 써야 한다(C04).
- 고정 사실 3 (학생): 네이티브 탐색 결정에서 stake 가중·앙상블 증류의 효과는 0.003 이하다. 폭 64/128이
  폭 32보다 typed regret 0.0025–0.0043 낫다. 그 비용은 κ = 1.01–1.09다. 인증 학생은 같은 CPU 대국에서 L-w32에
  0.476 [0.448, 0.502]로 마진에 못 미쳤다.
- 고정 사실 4 (결정 규칙 결함, C09): 온도 0에서 최다 방문 동률은 prior가 가장 낮은 수로 결정된다(736 국면 중
  N = 32에서 298개, N = 128에서 171개 동률, 468/469개가 최저 prior). 시뮬레이션 없이 답하면 package V는 가장
  가능성이 낮은 합법수를 둔다(727/736). 수 예산에는 매 탐색의 모델 읽기가 들어 있다.
- 다음 작업의 순서: 결정 규칙(V3 후보, 자체 gate) → 모델 읽기를 예산 밖으로 → 학생·폭 계열 재측정 →
  7개 lane의 한쪽 차례 균일 prior 조사. 탐색 비용 미세 최적화는 수렴했으므로 멈춘다.
- P2(Gomoku7 full-NN evaluation ≥ 30% 감축과 원 비열등성)는 계속 별도·미승격이다.
