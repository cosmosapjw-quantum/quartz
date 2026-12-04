# QUARTZ interim adversarial benchmark

평가 기준: Origin150 `7730cae3b7e15756ede88cab3986d4306997f013`, 2026-12-04 KST.

**1,768개 실제 실행 기록, 234회 실제 소규모 신경망 학습**을 확보했다. 기존 23개 native 설정에 학습 후 대국을 수행했고 Stockfish, GNU Go, Rapfi 및 OpenSpiel TTT를 실제 상대했다. 원래 engine/controller/learner 및 MathHarness 가중치는 변경하지 않았다. 미종료·동일 모델·판정 불일치·실행 실패를 분리하며 OpenSpiel의 종료 검사 오류와 별도 referee-adjudicated 결과를 함께 보존한다.

- [결과 보고서](REPORT.md)
- [전체 집계와 provenance](RESULTS.json)
- [설정별 점수표](SCORECARDS.csv)
- [수정한 다음 개발 우선순위](NEXT_AFTER_INTERIM150.md)
- [후보·소스 동결](FREEZE.json), [원래 동기 점검](DRIFT.json), [최종 drift 확인](DRIFT_FINAL.json)
- [NN7 실제 학습 분석](NN7_ANALYSIS.json)
- [외부 playing engine 판정 감사](EXTERNAL_AUDIT.md)
- [OpenSpiel 별도 판정과 종료 검사 오류](OPENSPIEL_ANALYSIS.md)
- [최종 백업 복원 검증 절차](verify_backup.py)

![Search, learning and cost comparisons](benchmark_summary.png)

대국 수는 독립 표본 수가 아니다. 검색 효과와 학습 효과, 완료 성적과 미확정 결과, 원시 오류와 별도 판정을 구별했다. 보고서의 적용 범위와 통계 단위를 함께 읽어야 한다. 다음 개발 우선순위는 상태·판정 계약, 학습 검증, evaluator에 따른 계산 제어 순서다.
