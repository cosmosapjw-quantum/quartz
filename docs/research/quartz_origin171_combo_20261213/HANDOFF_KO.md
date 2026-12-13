# QUARTZ Origin171 인계 문서 (`HANDOFF_KO.md`)

## 1. 기준선 및 불변 작업 트리
- **최신 완료 브랜치**: `research/quartz-origin171-combo-20261213` (기반: Origin170 `9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417`)
- **보존 대상 worktree (수정 금지)**:
  - `/home/cosmosapjw/quantum/research/quartz_origin169_option_20261212` (`4f2432294b7d32d5e6fd49d37c9f84a053f6da8e`)
  - `/home/cosmosapjw/quantum/research/quartz_origin170_latency_20261213` (`9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417`)
  - `/home/cosmosapjw/quantum/research/quartz_origin171_combo_20261213` (본 회차 완료 시점의 검증 worktree)
- **외장 디스크 백업 및 복원 영수증**:
  - `/mnt/extdrive/QuartzResearch/quartz_origin171_backups/QUARTZ171.bundle`
  - `/mnt/extdrive/QuartzResearch/quartz_origin171_backups/receipts.jsonl` (20개 단계 `R01–R10`, `C01–C10`)
  - `/mnt/extdrive/QuartzResearch/quartz_origin171_backups/RAW171.tar.gz` + `RAW171.json` (108 체크포인트, 222 봉인 패널, 바이너리, 로그, 단계 패킷)
  - `/mnt/extdrive/QuartzResearch/quartz_origin171_backups/RESTORE171.json` (임시 클론 `git fsck` + 218입력 바이트 동일 재생 검증 영수증)

## 2. Origin171에서 확정된 사실 (재작업 불필요)
1. **지연 스택(`N03`→`N10`)**: `QZ170B01`/`QZ170R01` + `CHESS_LUT` + 2단 캐시 + `HardBudget(8000 us)`은 2,144판 `64,858`수에서 `>8ms` `0.094%`, 전 스위트·전 7패밀리 `p95 <= 8.0 ms`, Wire 오차 `0.00e+00`로 완전히 봉인 검증되었다.
2. **예산 비포기 컨트롤러(`BudgetAlloc`)**: `HardBudget` 하에서 구 `SignedSwitch`의 조기중단 붕괴를 완전 해소했다(정확 후회량 TTT `0.3125→0.0625`, Othello6 `0.3125→0.0938`; 288판 실시간 대전 `0.6875`, 95% CI `[0.6337, 0.7118]`; `FixedV5Eb` 대비 128K `0.4877`, Wide169 `0.5006`, Combo171 `0.5078`, Rapfi `0.4531`).
3. **3×3 교차 학습 팩토리얼(108 GPU 체크포인트)**:
   - `alloc` 출처와 `spread` 헤드가 각각 직교 주효과 1위(`-0.0593`, `-0.0302`).
   - `alloc_spread`는 베이스라인 `fixed_mean`을 3/4 패널에서 가치·정책 모두 지배(`-0.10110`/`-0.11963`/`-0.00247`)하고 파라미터 대조 `alloc_matched_mean`을 3/4 패널에서 이긴다(`-0.04302`).
   - 단 `alloc_spread` vs `fixed_spread` 정책 CE는 `+0.00857` 미세 절충, `alloc_spread` vs `alloc_mean`은 비가산적 상호작용(`+0.01697`)으로 가치 동급(`+0.00336`)·정책 CE 개선(`-0.02184`), `SignedSwitch` 출처는 명확히 기각(`+0.07129`, CE `+0.13483`).
4. **Production 승격 상태**: **`HOLD` 유지**. `G_PROD_01/03/07/08` + `SB4`는 통과했으나 `G_PROD_02/04(full)/05/06`는 원문 스펙 부재로 `NOT_VERIFIED`.

## 3. 미해결 문제 및 차기 회차(Origin172) 작업 계약
1. **실시간 대전 순우위 미달 (`FixedV5Eb` 대비 동급 포화)**:
   - 원인: 현재 `BudgetAlloc`은 루트 1회 GPU 평가 이후 `CpuFastBlock` vs `FocusTop2Block` CPU 롤아웃만 배분하므로, 강한 평가기(특히 Rapfi NNUE 15×15 Gomoku `0.4531`)에서 `FocusTop2`가 광역 반격 탐색을 미세하게 좁히면서 순우위를 만들지 못한다.
   - 제안 가설 (`Origin172-H1`): `F4` 바이너리 GPU 호출이 `1.15–2.09 ms`로 단축되었으므로, `HardBudget(8000 us)` 내에서 **보정된 2차 GPU 프론티어 재평가(`GpuEval`) 배분** 또는 **넓은 분기 게임(분지수 > 50)에서의 `FocusTop2` 동적 차단 + 비대칭 PUCT 온도 제어**를 수학적 VOI 규칙으로 도입한다.
2. **Go9 CPU-롤아웃 비종결 (`0/48`)**:
   - 원인: `src/games/go.rs:1602-1631` `random_legal_move`는 빈 교차점이 남으면 `pass_action`을 선택하지 않으며 `ShortRollout(10)`이 이중 패스 전에 `0.0`으로 절단된다(규칙 수정 금지).
   - 제안 가설 (`Origin172-H2`): 게임 규칙을 건드리지 않고, `F4` 바이너리 `alloc_spread` 체크포인트로 **신경망 가이드 자가대국(NN-guided selfplay)**을 생성한다(`suite3`에서 이미 `alloc_spread` NN이 Go9에서 2판 종결 `1W/62D/1L`을 보임).
3. **Production 거버넌스 게이트 복원 (`G_PROD_02/04(full)/05/06`)**:
   - 임의 해제 금지. 사용자의 명시적 승인 및 공식 스펙 커밋 전까지 `HOLD`를 유지한다.

## 4. GPU 독점 실행 규칙 (로컬 sLLM 충돌 방지)
- RTX 3070 (8 GiB VRAM)에서 CUDA 훈련/대전을 실행할 때는 반드시 `ctxc cycle gpu-on <tag>` + `trap "ctxc cycle gpu-off <tag>" EXIT` + `gpu_guard171.py` 패턴으로 로컬 `llama-server` 유휴 모델 언로드 및 여유 VRAM `>= 6,000 MiB` 확인 후 실행한다.
