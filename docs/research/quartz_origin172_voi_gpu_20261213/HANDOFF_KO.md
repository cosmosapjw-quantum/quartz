# QUARTZ Origin172 연구 인계서 (`HANDOFF_KO.md`)

## 1. 작업 기준 및 불변 조건
- **연구 워크트리**: `/home/cosmosapjw/quantum/research/quartz_origin172_voi_gpu_20261213`
- **브랜치**: `research/quartz-origin172-voi-gpu-20261213`
- **감사 기반 기준 커밋**: `aa2e1332ad672907ab765244f3516be2a561b5a1` (오목/렌주/체스/바둑 적대적 감사 + $D_4$ 공정 오프닝 + 자체 완결형 BT-MLE ELO + 공정 아블레이션)
- **Production 상태**: **`HOLD` 유지** (`G_PROD_02/04(full)/05/06` 미복원 + 전 패밀리 실시간 `HardBudget(8ms)` 우위 미달성).
- **외장 디스크 백업**: `/mnt/extdrive/QuartzResearch/quartz_origin172_backups/` (`QUARTZ172.bundle`, `RAW172.tar.gz`, `RAW172.json`, `RESTORE172.json`, `receipts.jsonl`).

## 2. Origin172에서 확정된 핵심 결과 (채택 vs 반증)

### A. 연구 브랜치 채택 (검증 완료)
1. **Tier-`(1, 12, 48)` 정적 CUDA 그래프 (`worker172.py`)**:
   - `[root]` 1-상태 추론을 `0.39–0.55 ms`로 단축(`gomoku15_omok 0.55 ms` 4.0×, `chess 0.51 ms` 3.4×, `go9_cn 0.45 ms` 2.7×).
   - 9레인 와이어 오차 `0.00e+00`, 그래프 오차 `≤ 9.54e-7`, 2,560판 `80,649`수 전 6스위트 `p95 ≤ 8.0 ms` (`>8ms` `0.136%`).
2. **Origin169 회수 특성 `top2_majority` 게이트 (`x[1] + x[2] >= 0.50`)**:
   - Origin171 Rapfi NNUE `0.4531` 열세를 완전 회복: `suite5` `freestyle` **`0.4922`** (`61W/4D/63L`, `-5.3 ± 8.6 Elo`), `suite6` $D_4$-유일 `freestyle_fair` **`0.4922`** (`58W/10D/60L`, `-5.3 ± 10.2 Elo`), `focusA=0`.
3. **신경망 가이드 9레인 자가대국 + Go9 2×2 종결 증명 (`panels172.py`, `all7` 해금)**:
   - `src/games/go.rs` 무변경 상태로 1,458판 중 1,248판(`85.6%`) 자연 종결(`chess 90/162`, `go9_cn 24/162`, 3개 패널 전체 Go9 훈련 종결 라벨 `141/143/146`건 확보).
   - 2×2 통제 진단으로 `cpu_mp72=0/12`, `cpu_mp162=0/12`, `nn_mp72=0/12`, **`nn_mp162=3/12 (25%)`** — 신경망 가이드와 Tromp-Taylor `max_plies=162`의 **결합 필요성**을 입증.
4. **81체크포인트 `all7` 3×3 학습 팩토리얼에서 `alloc_spread` 2연속 1위 재현**:
   - `all7_macro` 직교 주효과 `spread` 1위(`-0.03112`), `alloc` 1위(`-0.03328`), `alloc_spread` 1위(`all7=0.79476`, `common6_go=0.85353`, `go=0.7962`, `chess=0.4421`, 동일 파라미터 `alloc_matched_mean` 대비 3/3 패널 우세).

### B. 반증·기각된 가설 (다음 회차 반복 금지)
1. **고비용 GPU 레인(`B12 > 1.0 ms`)에서의 무조건 3회 GPU 재호출 (`BudgetAllocGpu`)**:
   - `gomoku15_omok`(`B12=2.20 ms`)과 `chess`(`B12=1.74 ms`)에서 3회 GPU 호출이 8ms 예산의 50–55%를 소모해 시뮬레이션 수가 2.0–2.6× 급감(`121 → 46`, `206 → 103`), NN 4개 스위트 `0.4414–0.4682`, Whole-History BT-MLE `-35.25 ± 11.86 Elo` (`curl=12.15 Elo`)로 반증됨.
   - 반면 저비용 GPU 레인(`B12 ≤ 0.90 ms`)에서는 `gomoku7` 4개 스위트 전체 `0.516–0.578`, `othello8` `suite3` `0.625`로 선전함.
2. **3ms 자가대국 훈련 출처로서의 `alloc_gpu`**:
   - `3000 us` 예산에서 2단계 Stage-0 호출이 탐색량을 잠식해 `alloc_gpu_spread all7=0.90473`(`alloc_spread` 대비 `+0.10997`, 0/3 패널)로 열세.

## 3. 다음 연구 회차 (`Origin173`) 권고 실행 계획
1. **`Origin173-P1` (`BudgetAllocV2` — 기회비용 기반 보편 VOI 게이트 + 트리 재사용)**:
   - 게임별 분기 없이 순수 실측 `last_call_ns / budget_ns <= 0.125`일 때만 2-ply `GpuEval`을 허용하고, `top2_majority` 게이트를 유지하며, 직전 수의 캐시된 PV 루트를 재사용하는 **단일-호출 Cross-Move Prior Prefetch**로 고비용 GPU 레인의 시뮬레이션 손실을 0으로 줄인 뒤 동일 2,560판 `HardBudget(8ms)` 대국으로 검증.
2. **`Origin173-P2` (`alloc_spread` 기반 3세대 반복 NN-가이드 자가학습)**:
   - `alloc_spread`를 훈련 엔진으로 고정해 `go9_cn(162)`·`chess(160)`·`gomoku15_omok`의 신경망 자체 기력을 끌어올린 뒤, 강한 신경망에서 `BudgetAllocV2`의 실시간 대전 우위(95% CI 하한 > 0.50) 달성 여부를 검증.
3. **Production `HOLD` 해제 조건**:
   - 미복원 게이트 `G_PROD_02/04(full)/05/06` 원문 스펙 커밋·승인 및 동일 평가기 `HardBudget(8ms)` 전 패밀리 우위 입증 전까지 `HOLD` 유지.
