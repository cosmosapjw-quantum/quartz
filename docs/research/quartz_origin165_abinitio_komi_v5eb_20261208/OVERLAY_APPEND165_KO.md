## Origin165 추가 기록 (2026-12-08 KST)

- 브랜치: `research/quartz-origin165-abinitio-komi-v5eb-20261208` (부모 `Origin164` `be5b9645ffad`).
- 20단계(`R01–R10`, `C01–C10`) 완료, `MathHarness165` `1,251` 맥락(`dry == real`, 진단 점수 `0`, `P2` 분리·미승격), 사전 등록 예측 `11/15` 성립(`P1, P2_sep, P3, P5, P6, P7, P8, P9, P11, P12, P15`), `4`건 정직 기각(`P4, P10, P13, P14`).
- **100% Teacher-Free (`I9 = 0`) Ab-Initio 소규모 신경망(`w8`/`w16`, 64체크포인트)**: 6개 패밀리 테스트셋 후회 유의 감소(`-0.0110 / -0.0185`, fan-out `2.86x/2.56x` 감소), 동일 CPU 실전 대국에서 `V2_frozen32` 대비 **`0.635 (w8) / 0.672 (w16)`**(6/8 레인 승), 8-엔진 외부 대국 평균 **`0.344`**.
- **중국 바둑 `D4`-덤 교정 & 통합 `QUARTZ165_V5_EB`**: `go9_cn` `0.366 → 0.549` 완치, `reuse165 = D3`, `V5eb_rep16_165`는 `0.5941` 매크로(`21/23` 통과)이나 `13x13` 바둑(`go13_cn 0.333`, 승계 `go13_jp 0.326`)으로 정직하게 `D1 (G6)` 유지.
- `R09` 수렴 판정: `more focused work needed` (`5` 수렴, `1` 수렴 중, `3` 탐색 중: `abinitio_small_nn`, `flat_prior`, `deployment`). 다음 라운드 계약: `docs/research/quartz_origin165_abinitio_komi_v5eb_20261208/NEXT166.md`.
