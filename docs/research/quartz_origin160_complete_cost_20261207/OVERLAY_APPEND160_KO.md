
## Origin161 재개 (Origin160 C10 이후 덧붙임, 2026-12-07)

- 권위: `docs/research/quartz_origin160_complete_cost_20261207/NEXT161.md`, `MATHHARNESS160.json`,
  `EVIDENCE160.json`, `FINAL_ATTESTATION160.json`. Origin159 이하 정본은 계보로 유지한다.
- 고정 사실: package V(`QUARTZ160_V=1`: deadline polling θ = ½, 시계 없는 fresh observer와 path-id root,
  결정적 interner hasher, 특징 bucket 표)는 10,304개 질의에서 Origin159와 결정이 같고, N = 128 질의 CPU를
  1.450배 [1.421, 1.480] 줄였다(C02, C05). 같은 CPU의 대국에서 같은 모델끼리 0.574 [0.545, 0.602]로
  이겼다(C09). 모든 Origin161 탐색의 기본값이다.
- 폭: 조기 종료한 폭 32가 기준이다. 이 기준 앞에서 작은 폭은 N = 32 typed regret에서 0.003–0.008 뒤지고
  N = 128에서는 차이가 보이지 않는다(C07). lane별 폭은 `FRONTIER160.json`을 따르되, 선택 root와 조기
  종료 행이 겹친 결함(C07 §6)을 고치기 전까지는 잠정값이다.
- root-minimum 계약(`QUARTZ160_ROOT_MINIMUM=1`)은 초기화만 한 답을 없앴다(0/8,832). deadline 제어기의
  첫 구간 q̄ 결함(C08 §3)과 질의당 진입 비용(C09 §3)은 Origin161 방향 J, K로 넘긴다.
- 은퇴(예비로만 유지): 짧은 경로 teacher 선택(C04), 사전 온도(C06).
- 계정: 1,131 inherited 문맥과 final159 후보 20개를 합한 1,151 문맥을 보존한다. 부모 우선순위는 같은
  namespace와 unit의 resource contract 기록 평균을 0.25배로 옮긴다(C10 수정).
- P2(Gomoku7 full-NN evaluation ≥ 30% 감축과 원 비열등성)는 계속 별도·미승격이다.
