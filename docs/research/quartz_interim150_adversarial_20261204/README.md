# QUARTZ interim adversarial benchmark

평가 기준: Origin150 `7730cae3b7e15756ede88cab3986d4306997f013`, 2026-12-04 KST.

현재 동결 계획의 1,760개 실행 기록과 234회 실제 신경망 학습을 완료했다. 기존 OpenSpiel TTT solver를 상대하는 추가 8개 cell을 별도 계획으로 동결했으며, 완료 후 최종 집계를 갱신한다. 원래 engine/controller/learner 및 MathHarness 가중치는 변경하지 않았다.

- [결과 보고서](REPORT.md)
- [전체 집계와 provenance](RESULTS.json)
- [설정별 점수표](SCORECARDS.csv)
- [다음 개발 우선순위](NEXT_AFTER_INTERIM150.md)
- [후보·소스 동결](FREEZE.json), [원래 동기 점검](DRIFT.json)
- [NN7 실제 학습 분석](NN7_ANALYSIS.json)
- [외부 엔진 판정 감사](EXTERNAL_AUDIT.md)
- [OpenSpiel 추가 동결 계획](OPENSPIEL_PLAN.json)

![Search, learning and cost comparisons](benchmark_summary.png)

대국 수는 독립 표본 수가 아니다. 미종료·동일 모델·판정 불일치·실행 실패는 분리했다. 위 보고서의 적용 범위와 통계 단위를 함께 읽어야 한다.
