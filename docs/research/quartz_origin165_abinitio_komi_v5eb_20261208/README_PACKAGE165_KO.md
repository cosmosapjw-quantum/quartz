# Quartz Origin165 포터블 연구 패키지 안내 (`README_PACKAGE165_KO.md`)

작성일: 2026-12-08 (KST)

이 포터블 ZIP 패키지(`Quartz_PhysMath_MathHarness_Origin165_20261208.zip`)는 Quartz Origin158 베이스 아카이브 위에 **Origin159–Origin165**의 전체 연구 기록, 정본 `MathHarness165` (`1,251` 누적 맥락), 20단계(`R01–R10`, `C01–C10`) 이론·실험 검증 산출물, 5개 고해상도 그림(`figures/fig165_1..5_*.png`), 오프라인 재현 검증기(`verify_offline.py`), 그리고 23개 하네스 단위 테스트(`test_harness165.py`)를 포함한 독립 검증 가능한 아카이브입니다.

## 핵심 Origin165 결과 요약
1. **100% Teacher-Free (`I9 = 0`) Ab-Initio 소규모 신경망 돌파 (`P7`, `P8`, `P9` 모두 성립)**:
   * `w32` 교사 모델이나 `OUT159/160` 정책·가치 레이블을 단 한 바이트도 읽지 않고(`I9 = 0`), 6개 게임 패밀리 8개 레인(`ABINITIO8_165`)에서 처음부터 자가대국(`Gen 0 → Gen 3`)으로 훈련한 소규모 `w8`·`w16` 모델이 테스트셋 `N=32` 후회를 유의하게 낮추고(`w8 -0.0110`, `w16 -0.0185`, 모두 `u95 < 0`, fan-out `2.86x/2.56x` 감소), 동일 완전 CPU 실전 대국에서 **`Gen 0` 대비 `0.689`/`0.680`**, 폭 32 기준 모델 **`V2_frozen32` 대비 `0.635` (`w8`) / `0.672` (`w16`, 6/8 레인 승리: `gomoku7 1.000`, `gomoku15_omok 0.979`, `connect4 0.917`, `hex5 0.771`, `chess 0.609`)**을 달성했습니다.
   * 분리된 8-엔진 외부 대국(`diagnostic_only=True`)에서도 `AbInitio_w16_G3`가 평균 **`0.344`**(`MoHex 7/8`, `GNU Go go9_cn 4/8`, `NN7 6/12`, `OpenSpiel 0.500`, `Pons 2/8`)로 `V2_frozen (0.179)` 및 `V5eb_rep165 (0.242)`를 상회했습니다.
2. **중국 규칙 바둑 `D4`-덤 교정 + STN 패스 장벽 (`P3` 성립, `go9_cn` 완치)**:
   * `go9_cn`이 Origin164 `0.366`(`G6` 실패)에서 **`0.549`**(`+0.183`, `G6` 통과)로 회복되었고, `go13_cn`의 GNU Go 중반 패스율이 `14x`(`0.260 → 0.0188`) 축소되었으나, `13x13` 바둑(`go13_cn 0.333`, 미보강 승계 `go13_jp 0.326`)이 `V5eb_rep16_165`(`0.5941` 매크로, `21/23` 통과)의 유일한 2개 `G6` 차단 요인으로 남아 정직하게 `D1 (G6)`로 기록되었습니다.
3. **통합 `QUARTZ165_V5_EB` 엔진 및 `reuse165` (`D3` 인증)**:
   * `git archive HEAD` 클린 리빌드 비트 동일성(`864/864` Rust 테스트 통과), `2.397x (N=32) / 1.707x (N=128)` 속도(`LARGE12 1.098x`), `G4 = 0/8,832`, `G5d` 4,600-쿼리 `31.968 MiB / +1.57 MiB RSS / 0 B rollback` 모두 통과했습니다.

## 오프라인 검증 실행 방법
```bash
unzip Quartz_PhysMath_MathHarness_Origin165_20261208.zip -d /tmp/verify_pkg165
cd /tmp/verify_pkg165/Quartz_PhysMath_MathHarness_Origin165
python3 -B verify_offline.py
```
정상 실행 시 4개의 `PASS:` 출력과 함께 `23`개 단위 테스트 통과, `.pyc` 0건이 확인됩니다.
