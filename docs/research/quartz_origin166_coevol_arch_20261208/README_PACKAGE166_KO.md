# Quartz PhysMath–MathHarness Origin166 휴대용 패키지 안내 (`README_PACKAGE166_KO.md`)

이 패키지는 **Quartz Origin166** (2026-12-08 KST, 브랜치 `research/quartz-origin166-coevol-arch-20261208`)의 전체 20단계(`R01–R10`, `C01–C10`) 연구 문서, 신규 Rust 소스 코드(`othello.rs`, `observer166.rs`, `controller166.rs`, `coevol166.rs`), 5종의 출판용 PNG 그림(`figures/fig166_*.png`), 17개 항목 검증 매트릭스(`VERIFICATION_MATRIX166.json`), `1,271`개 컨텍스트 `MathHarness166` 정본 및 `verify_offline.py` 오프라인 재현 검증기를 포함한 자기완결형 아카이브입니다.

## 빠른 오프라인 검증 방법 (표준 라이브러리 Python 3 전용, 네트워크 불필요)
```bash
python3 -B verify_offline.py
```
정상 실행 시 다음 4개의 `PASS:` 줄과 25개 단위 테스트 통과를 출력하며 `.pyc` 파일을 생성하지 않습니다:
1. `PASS: payload SHA-256 manifest`
2. `PASS: 3 original historical anchor blobs (last Origin166 drift record)`
3. `PASS: canonical C10 semantic replay, 20 candidates/1271 contexts/22 events/...`
4. `PASS: offline checks. No raw-data readback, new science or production replay is claimed.`

## 주요 포함 파일
- `docs/research/quartz_origin166_coevol_arch_20261208/REPORT166_KO.md`: 종합 한국어 연구 보고서
- `docs/research/quartz_origin166_coevol_arch_20261208/NEXT167.md`: 차기 Origin167 연구 계약서
- `docs/research/quartz_origin166_coevol_arch_20261208/EVIDENCE166.json`: 4-버킷 계산 회계 및 전체 결과 집계
- `docs/research/quartz_origin166_coevol_arch_20261208/PREDICTIONS166.json`: 15개 불변 예측 채점표 (9 성립 / 6 반증 / 0 미검증)
- `docs/research/quartz_origin166_coevol_arch_20261208/CONVERGENCE166.json`: 기계적 수렴 판정 (`more focused work needed`)
- `docs/research/quartz_origin166_coevol_arch_20261208/VERIFICATION_MATRIX166.json`: §17 17개 항목 인식론적 검증 매트릭스
- `docs/research/quartz_origin166_coevol_arch_20261208/MATHHARNESS166.json` 및 `MUTATIONS166.json`: 1,271개 컨텍스트 MathHarness 정본 (`max_kl = 0.001120 <= 0.025`, `P2` 분리·미승격)
- `docs/research/quartz_origin166_coevol_arch_20261208/FINAL_ATTESTATION166.json`: 최종 번들·복원·패키지 암호학적 인증서
- `figures/fig166_1_*.png .. fig166_5_*.png`: 실험 A–F 및 회계·예측·KL 요약 5종 고해상도 그림
