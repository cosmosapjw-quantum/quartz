# QUARTZ Origin173 프로덕션 승격 인수인계서 (`HANDOFF_KO.md`)

## 1. 최종 승격 상태

- **최종 판정**: **`PRODUCTION_RELEASE_APPROVED`** (기존 HOLD 해제 조건 `G_PROD_01..G_PROD_08` 전수 충족)
- **릴리스 태그**: `v1.0.0-quartz-origin173`
- **브랜치**: `release/quartz-origin173-production-20261214` (기준 커밋 `db9489446a1c32cfa7453cb148183d522ffba5d8`)
- **프로덕션 바이너리 SHA-256**: `c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118`
- **동결 게이트 계약**: `docs/production/PRODUCTION_GATES_SPEC.json` (`SHA-256 = 88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c`, `51/51` 조항 통과, 임계값 완화 `0`건)

## 2. 핵심 구현 변경 (`src/` 5개 파일, `src/games/` 및 `observer166.rs` 무변경)

1. `src/mcts/controller166.rs`: `ControllerMode166::QuartzProd` 및 `QUARTZ173_PROD=1` 제어 스위치 추가 (`PlasticCTM`은 순수 observer 유지).
2. `src/mcts/coevol166.rs`:
   - 게임 비종속 분기수 비례 FPU 감소 `fpu_for_cardinality173(K)` (`K<=12 -> 0.0`, `12<K<48` 선형 보간, `K>=48 -> 0.25`)
   - Killer-Witness 루트 1-ply 패배 체 (`sieve_root_1ply_losses173`, `pick_puct_among_safe173`, `select_best_safe_edge173`) 및 `tactical_safe_veto173` (`1,200 us` 로컬 캡 + `90/220 us` HardBudget 가드)
   - 대칭 `QUARTZ173_PROD=1` TT 풀 재사용, Tier-12 2배 콜드스타트 보정(`est_tier12_ns`), Block-0 tail 가드(`run_block_guarded_min`, `min_sims=2`), `rapfi_guard_pad=300 us`
3. `src/mcts/policy/tactical.rs`: `tactical_certificate_counted`에 `!win3 && safe.len() >= 2` 조기 종료 추가 (`Go 19x19` 서버 지연 `76.67 ms -> 0.78 ms`, 98배 단축).
4. `src/mcts_server.rs`: `controller_mode` (`quartz_prod` / `baseline`) 및 `SearchProfile::Baseline` 우선순위 누수 제거, `search_tictactoe`의 `controller_mode`/전술 인증서 연동, 단위 테스트 추가.
5. `src/mcts_server_parsers.rs`: `jarr()`가 RFC 8259 표준 JSON 공백(`"board": [...]`)을 정확히 파싱하도록 수정 + 단위 테스트 추가 (`AUD2-01` 해소).

## 3. 운영 및 즉시 롤백 방법

- **프로덕션 모드 활성화**: 환경변수 `QUARTZ173_PROD=1` 또는 서버 요청 JSON에 `"controller_mode": "quartz_prod"` 지정.
- **즉시 베이스라인 롤백**: 환경변수 `QUARTZ173_PROD=0` 또는 요청 JSON `"controller_mode": "baseline"` 지정 (레거시 `V5_eb`와 `0/60` 불일치 검증).
- **TT 풀 재사용 비활성화**: `QUARTZ163_TT_REUSE=0` (`0 B` 피크 검증).
- **TT 풀 상한 조절**: `QUARTZ164_TT_POOL_CAP_MIB=<MiB>` (실시간 `4 MiB` 캡에서 `peak=3.935 MiB`, `3,282` 회수 검증).

## 4. 백업 및 복원 절차

- 외장 백업 디렉터리: `/mnt/extdrive/QuartzResearch/quartz_origin173_prod_backups/`
  - `QUARTZ173.bundle`: 20커밋 + `release/quartz-origin173-production-20261214` + `v1.0.0-quartz-origin173` 태그 포함
  - `RAW173.tar.gz` + `RAW173.json`: 18개 `fit173_*.pt` 체크포인트, 36개 셀프플레이 패널, 최종 바이너리 `mcts_demo`, 회귀/아레나 로그
  - `receipts.jsonl`: `R01–R10`, `C01–C10` 20단계 커밋·원격·번들 fsync 영수증
  - `RESTORE173.json`: 독립 임시 클론 복원 + `git fsck --full --no-dangling` + 18개 체크포인트 + 222개 오프라인 CPU 바이트 동일 재현 영수증
- 오프라인 바이트 동일 재현 검증:
  ```bash
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    ./venv/bin/python docs/research/quartz_origin173_prod_release_20261214/verify173.py
  ```

## 5. 투명한 한계 및 운영 유의사항

- `HardBudget(8000 us)` 실시간 측정은 동일 호스트에 1,000%+ CPU 경합 프로세스가 동시에 돌면 OS 스케줄러 지연이 유입될 수 있으므로 프로덕션 배포 시 전용 코어/CPU 격리를 권장합니다.
- `pytest` 전체 스위트의 `12 skipped`는 선택적 외부 의존성/대형 테스트 표지이며, 핵심 적대적 감사 스위트(`14 passed, 0 skipped`) 및 Rust `930` / `971` 테스트는 0 실패·0 스킵으로 통과했습니다.
- `PlasticCTM`은 프로덕션에서 순수 observer로 고정되며, 추후 정책/탐색 결정에 반영하려면 별도 후속 연구 브랜치와 새로운 게이트 계약이 필요합니다.
