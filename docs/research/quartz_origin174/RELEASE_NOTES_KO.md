# QUARTZ `v1.0.1-quartz-origin174` Production Release

QUARTZ(**Q**-value **U**ncertainty-**A**daptive **R**oot-risk **T**ree search, **Z**ero-tunable)의 Origin174 프로덕션 패치 릴리스입니다.
기존 `v1.0.0-quartz-origin173`(`b66c03887ea3c16d7f7034089a3f86016999ec5b`)의 동결 51개 조항을 보존하면서, 독립 감사에서 지적된 6건의 결함(`[P0-01]`–`[P1-04]`)과 다중 시도(`attempt-1 -> attempt-2 -> attempt-3 -> attempt-4 -> attempt-5`) 검증 중 발견된 `Othello8`/`Othello6` Tier-12 디스패치 경계 결함 및 `C10` 문서 감사 결함(`[P1-A01-01..04]`)을 모두 해결했습니다.

## 1. 핵심 변경 및 결함 해결
- **`[P0-01]` RFC 8259 엄격 JSON 파서 교체 (`src/mcts_server_parsers.rs`)**: 공백(`"board" : [...]`), 키 순서, 중복 키, 범위 이탈, 종국 상태, Renju+fair 조합을 단일 패스 `serde_json`으로 검증하고 초기 보드 조용한 대체를 제거 (`probe_server.py` 40/40 PASS).
- **`[P0-02]` 실제 프로덕션 경로 통합 (`src/mcts_server.rs`, `src/mcts/coevol166.rs`)**: `--server`의 `quartz_prod`가 `--coevol166`과 동일한 `run_coevol_search_ex` 경로를 실행하며 `VirtualClock174` 기준 `117/117` bit-identical 일치. `QUARTZ174_REQUIRE_EVALUATOR=1` / `require_evaluator=true`에서 평가기 미탑재·다이제스트 불일치 시 silent `ShortRollout` 우회 대신 명시적 오류 반환.
- **Full-Frontier Saturation Principle (`leg_len > 11`)**: `attempt-1`(`Othello8` 경합 고갈) 및 `attempt-2`(`Othello6` 소형 프런티어 중반 PV Tier-12 오염) 실패 증거를 보존한 뒤 `should_allow_stage0_tier12_174`, `has_cpu_ceiling_gpu_slack174` 및 `leg_len > 11` 게이트로 수정하여 전 6개 스위트 2,560판 `0`개 레인 실패 달성.
- **`[P1-01]` 실제 종국 도달 및 검열 분리**: 2,560판 `--server` 대국에서 `2,557/2,560` 실제 종국(`0`개 zero-terminal 레인; 기존 Go9 224/224 미종료 해소), 잔여 3판은 600-ply(`400+200`) `cap`으로 분리하고 Manski `[L, U]` 구간을 보고.
- **`[P1-02]` 전 세대 대칭 누수 격리 및 정직한 헤드 선택**: `3773 -> 3766` 중복 검산 및 신규 누수 `0`건 평가셋 구축. `mean` 헤드가 `spread`보다 우수함을 확인하고 주력 출하 체크포인트를 `fit174_gen2_s1941_mean.pt`로 동결.
- **`[P1-03]` / `[P1-04]` 통계 엄밀성 및 계보 교정**: 결정론 규격과 표본 통계 분리, 순차 Hoeffding $\alpha_k = 0.05 / (k(k+1))$ (`k=3, \alpha_3=0.05/12=0.004167`) 적용, Origin173 `R01–C10` Git 검증 교정 대응표(`DAG_PROVENANCE_173_174.md`) 수록.

## 2. 4-영역 독립 검증 요약 (단일 바이너리 `d9879607b1cd4478...`)
- **제품 계약 (`G_PROD_01..08`)**: 동결 **51/51 조항 PASS** + Origin174 확장 7항목 PASS.
  - `G_PROD_01/02`: `PlasticCTM` AVX2/FMA `1.065 us/tick`, exact simple regret 통과.
  - `G_PROD_03`: Clean `git archive` 2회 독립 재빌드 bit-identical (`d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`).
  - `G_PROD_04`: 직렬 GPU 8ms 서버 (`197` 쿼리) `max_lane_search_p95_ms = 7.807 ms` (`e2e p95 = 8.388 ms`), `gt12 = 0`, `block0 = 0`, `VRAM = 1152.0 MiB`.
  - `G_PROD_05`: 1,200 쿼리 `TT_peak = 31.968 MiB`, `RSS drift = 4.07 MiB`, `QUARTZ163_TT_REUSE=0` 롤백 `peak = 0 B`, legacy V5eb `60/60`.
  - `G_PROD_07`: OpenSpiel Othello6/8 1,000판 `0` 불일치, 8개 외부 엔진 152 프로브 `0` 불법수, Rapfi 305-board Renju `0` 불일치, 적대적 감사 `14/14 (0 skipped)`.
  - `G_PROD_08`: Rust release `933/0`, Idea Foundry `974/0`, `pytest tests/` `992/0`, `verify173` `222/0`.
- **기력 검증 (2,560판 동일 평가기 `--server` 대국)**:
  - `CKPT_COMBO171` 4-컨트롤러 BT-MLE (2,880판 코호트): **`+109.12 Elo [+85.73, +132.50]`** (순수 `attempt-3` 단독 직접 3-컨트롤러: **`+102.20 Elo [+72.62, +131.79]`**).
  - **Suites 1–3 (`Wide169`, `Combo171 vs Fixed`, `Combo171 vs Alloc`)**: $k=3$ 순차 Hoeffding 하한 `lo_L > 0.50` (`0.5483`, `0.5215`, `0.5466`) **SUPERIORITY_ESTABLISHED**.
  - **Suites 4–6 (`Gen2 174`, `Rapfi Free`, `Rapfi Fair`)**: `G_PROD_06A` 모든 동결 게이트(`macro >= 0.50`, `lower95 >= 0.45`, `Rapfi >= 0.50`, `0` 레인 실패) 통과 (`0.5971`, `0.5680`, `0.5974`), 단 $k=3$ 최악경우 Hoeffding 하한은 `0.4947 / 0.4261 / 0.4555`로 **INCONCLUSIVE**(과장 주장 금지).
- **학습 검증 (`C07`, RTX 3070 8GB)**:
  - `G_PROD_06B` Teacher-free(`I9=0`) 다세대 공진화: `Gen0 (0.7611 / 2.3134) -> Gen2 mean (0.6097 / 2.0033)`, 7개 패밀리 활성 비열화 PASS.
  - 36-fit 동일 예산 파일럿 인과 대조($M=2$ 패널): 패널 간 효과 혼재(`mean MSE +0.0335`, `spread +0.0509`, `matched_mean -0.0095`) — 고검정력 인과 우위 미확증으로 정직하게 기록.

## 3. 소스 커밋, 모델/평가기 매니페스트 및 SHA-256
- **Tag**: `v1.0.1-quartz-origin174` (이 태그가 가리키는 불변 RC 커밋 및 트리는 `git rev-parse v1.0.1-quartz-origin174^{commit}` 및 `v1.0.1-quartz-origin174^{tree}`로 검증)
- **Canonical Binary (`bin/mcts_demo`)**: `d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`
- **Frozen Spec (`PRODUCTION_GATES_SPEC.json`)**: `88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c`
- **Primary Gen2 QCN (`models/fit174_gen2_s1941_mean.pt`)**: `a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca`
- **Reference Gen0 QCN (`models/fit171_p0_s1711_alloc_spread.pt`)**: `724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8`
- **CPU `PlasticCTM` Observers (7 LOFGO `.bin`, 8,652 B each)**: `chess=e54e21de81ee...`, `connect4=df6effff26fb...`, `go=4e1d6187d5e4...`, `gomoku=1b35c5187395...`, `hex=0bc2a2b433ed...`, `othello=c2526becfcc3...`, `tictactoe=0bce3b76e83d...` (전체 해시는 패키지 내 `docs/manifest.json` 및 `CHECKSUMS.txt` 참조)

## 4. 다운로드, 무결성 검증 및 클린 재현 빌드
```bash
gh release download v1.0.1-quartz-origin174 --repo cosmosapjw-quantum/quartz
sha256sum -c SHA256SUMS
mkdir -p pkg && tar -xzf quartz-release.tar.gz -C pkg
(cd pkg && sha256sum -c CHECKSUMS.txt)

# 클린 소스 아카이브 재빌드 (bit-identical)
mkdir -p pkg/src_build && tar -xf pkg/source/quartz-source.tar -C pkg/src_build
cd pkg/src_build
CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 \
  RUSTFLAGS="--remap-path-prefix=$(pwd)=/quartz_src" cargo build --release --bin mcts_demo
sha256sum target/release/mcts_demo ../bin/mcts_demo
```

## 5. 재현 검증 명령 (`pkg/src_build` 기준), 알려진 한계 및 롤백
```bash
# 1. RFC 8259 의미론 프로브 (표준 Python 3, 40/40)
python3 docs/production/origin174/probe_server.py ../bin/mcts_demo

# 2. 이식 가능한 Origin174 pytest 스위트 (pytest, numpy, torch 설치 환경)
QUARTZ174_BIN="$(pwd)/../bin/mcts_demo" pytest -v \
  tests/test_origin174_server.py \
  tests/test_origin174_parity.py \
  tests/test_origin174_arena.py \
  tests/test_origin174_training.py \
  tests/test_origin174_release.py \
  tests/test_origin174_evidence.py

# 3. Rust 릴리스 및 Idea Foundry 회귀 테스트
unset RAYON_NUM_THREADS
cargo test --release -- --test-threads=4
cargo test --release --features idea-foundry -- --test-threads=4
```
- **알려진 한계**: 상세 내용은 패키지 내 `docs/KNOWN_LIMITATIONS_AND_ROLLBACK.md` 참조 (Suites 4–6 Hoeffding 유보, BT-MLE 코호트 과거 에지 병합 공시, 36-fit $M=2$ 인과 미확증, `spread` 열세, `suite1:go9_cn` 3/2,560판 600-ply `cap` 검열, end-to-end p95 8.388 ms, 외부 GPL/상용 엔진 미포함).
- **롤백**: `QUARTZ163_TT_REUSE=0` 환경변수, 요청별 `"controller_mode":"baseline"`, 또는 `git checkout v1.0.0-quartz-origin173`.
- **라이선스**: 본 릴리스 자산은 QUARTZ 자체 작성 코드·바이너리·체크포인트·관측자·문서만 포함하며 제3자 GPL/상용 엔진 바이너리를 일절 재배포하지 않습니다.
