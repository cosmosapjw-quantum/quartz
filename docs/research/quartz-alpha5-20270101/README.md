# QUARTZ alpha.5 · 개발 실행과 체스 운용 점검

[규약](PROTOCOL.md) · [계획](../../superpowers/plans/quartz-v1.3-production-alpha5-20270101/PLAN_KO.md) · [DAG](../../superpowers/plans/quartz-v1.3-production-alpha5-20270101/DAG.json)

|근거|해석|
|---|---|
|[증명](VALUE.md) · [훈련](TRAIN.md)|18회 GPU 훈련. 추가 가치 신호는 동가치 MSE를 낮췄으나 정책 개선은 일관되지 않았다.|
|[기한](DEADLINE.md) · [원형](LEGACY.md) · [동일 시간](REVIEW.md)|체스 복구 비용 감소, 기존 기력 및 계산비 동시 조건 미달.|
|[체스](CHESS.md) · [고정 작업](FIXED.json) · [이어 두기](RESUME.json)|Stockfish 상대 8전 전패, 자기대국 8판, GPU 갱신 18회, 동결 상대와 16판 및 다른 예산 64판.|
|[Elo](ELO.md) · [전환](TRANSITION.md)|외부 보정 없는 게임별 직접 대조. 1000점은 초기 Quartz와의 차이다. 전환 미발생.|
|[체크포인트](RESTART.md)|새 프로세스에서 9회 갱신 시점부터 복원해 18회째 상태를 재현했다. 다세대 큐 복구는 후속 과제다.|

현 상태에서는 짧은 감독형 실험만 권한다. alpha.4 개발 ZIP을 유지하고, 자동 승격과 장기 학습을 시작하지 않았다. 로컬 원자료와 체크포인트는 단계별 증분에 보존했다. Git에는 코드, 결과 및 원본 지문을 게시했다.
