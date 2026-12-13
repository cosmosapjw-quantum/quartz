# QUARTZ Origin170 → Origin171 인계 문서 (HANDOFF_KO)

## 1. 검증된 출발점
- **브랜치**: `research/quartz-origin170-latency-20261213`
- **최종 검증 커밋(C10)**: `result.json` 및 `/mnt/extdrive/QuartzResearch/quartz_origin170_backups/RESTORE170.json` 참조
- **외장 디스크 백업**:
  - Git 번들: `/mnt/extdrive/QuartzResearch/quartz_origin170_backups/QUARTZ170.bundle`
  - 단계 영수증(20행, `R01–R10`, `C01–C10`): `/mnt/extdrive/QuartzResearch/quartz_origin170_backups/receipts.jsonl`
  - 원시 자산(96개 GPU 체크포인트, 152개 자가대국 패널, 바이너리, 로그): `/mnt/extdrive/QuartzResearch/quartz_origin170_backups/RAW170.tar.gz` + `RAW170.json`
  - 임시 클론 복원 영수증: `/mnt/extdrive/QuartzResearch/quartz_origin170_backups/RESTORE170.json`
- **이전 기준선 보존**: `/home/cosmosapjw/quantum/research/quartz_origin169_option_20261212` (`4f2432294b7d32d5e6fd49d37c9f84a053f6da8e`) 무변경 유지.

## 2. Origin170에서 확정된 사실 (다시 반복하지 말 것)
1. **N03 지연 병목은 해결됨**: `QZ170B01`/`QZ170R01` 바이너리 IPC + `CHESS_LUT` 벡터화 패킹 + 2단 헤더 프리인덱스 캐시 + 대칭 `HardBudget(8000 us)`로 Chess/Omok15/Go9 프론티어 지연을 5.3×–8.9× 단축(`1.15–2.09 ms`)했고, 전 7개 패밀리 p95 ≤ `7.81 ms`, 608판 17,612수 기준 8ms 초과율 **`0.062%`**(`11/17,612`)를 달성했다.
2. **N08 `spread` 2차 모멘트 헤드는 유효함**: 4개 독립 D4/Z2 중복제거 패널 × 3시드(72모델)에서 상대 대각 분산(`spread`)이 `mean`과 동일 파라미터 `matched_mean`을 **양쪽 소스 모두에서** 일관되게 앞섰으며(`fixed` `-0.0978/-0.0501`, `signed` `-0.0592/-0.1559`), 패널 간 표준편차를 `0.1852→0.0562` / `0.0732→0.0253`으로 크게 안정화했고, 중심 직교 회전 개입(`rot_dv = 0.347` vs `matched_mean 1.2e-8`)으로 기저 의존 2차 모멘트 활용을 인과적으로 입증했다.
3. **N07 `signed` 소스의 2패널 우세는 4패널에서 재현되지 않음**: 패널별 부호 `[-0.3645, +0.1363, -0.1416, +0.0213]`(2음 2양), 정책 CE와 확장 Chess(180수) 종결 가치 모두 `fixed`가 우세했다.
4. **N09 `HardBudget(8ms)` 대전의 핵심 실패 모드 규명**: 수당 경성 예산(시간 이월 없음)에서 `signed_switch`의 조기 중단 규칙이 Connect4/Hex5/Gomoku7/Chess에서 `1.6–4.5 ms`에 검색을 종료해 예산의 50–75%를 포기함으로써 대패했다(`128K 0.278`, `1.32M 0.301`, `Rapfi 0.438`). 반면 양측이 유사한 시간을 쓴 Othello6/Othello8/Omok15(wide NN)는 모두 `16W/16L = 0.500` 동률이었다.

## 3. 다음 회차(Origin171) 최우선 과제: DAG `N10`
1. **예산 비포기형(Budget-Conserving) 메타 컨트롤러 구현**:
   - 수당 `HardBudget` 모드에서는 잔여 시간이 블록 1개 이상 남았을 때 조기 중단(early-stop)하여 예산을 버리지 말고, `CpuFastBlock` vs `FocusTop2` vs `GpuFrontier` 간 **계산 자원 배분(what to compute)**에만 CPU `PlasticCTM` 관측기와 수학적 VOI 규칙을 사용하라.
   - 반대로 게임 전체 시계(`GameClock` / `DynamicBank`) 환경에서는 양측 컨트롤러에 **동일한 동적 시간 배분 규칙**을 적용해 대칭 비교하라.
2. **N08 `spread` 체크포인트의 실시간 대전 검증**:
   - C08에서 학습된 `spread` 체크포인트(`RAW170.tar.gz`의 `fit170_*_spread.pt`)를 동일 평가기 대전의 공용 평가기로 투입하고, N09 실측 쌍 표준편차 기준 검정력(`Δ=0.10`: ~60쌍, `Δ=0.05`: ~230쌍)에 맞춘 대국 수로 `N10` 조합 선택을 수행하라.
3. **미해결 문제**:
   - Go9 자가대국 미종결(`max_plies=160`에서도 0/48 종료) 해소 방안 진단(규칙·점수 판정 변경 없이 탐색/패스 기저 문제 분리).
   - `F5 (M=8)` 동시 다중 루트 코얼레싱 시 Omok15/Chess p95(`12.25–13.77 ms`)가 8ms를 넘는 병목 — `M=1` 또는 `M=2` 이하 코얼레싱으로 제한하거나 CUDA stream 파이프라이닝 검토.
   - 미복원 Origin167 게이트 `G_PROD_02/04(full)/05/06`: 원문 스펙이 저장소에 없으므로 사용자 승인 없이는 `NOT_VERIFIED` 및 production **`HOLD`** 상태를 절대 해제하지 말 것.

## 4. 시작 시 필수 확인 명령
```bash
git status -sb
./venv/bin/python -B docs/research/quartz_origin170_latency_20261213/verify170.py
cat /mnt/extdrive/QuartzResearch/quartz_origin170_backups/RESTORE170.json
```
