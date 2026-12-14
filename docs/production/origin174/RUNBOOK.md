# 실행·감사·복구·게시 운영서

## 기준점과 최초 확인

계획은 2026-12-14의 Origin173을 부모로 한다. `main`은 당시 3e303aef로 1,345커밋 뒤였다. 과거 버전에서 시작하지 않는다. 이번 계획으로 생산 코드나 기존 승인 문서는 바뀌지 않는다.

| 기준 | 값 |
|---|---|
| Root | 15f3a1986a00d548d3da56dab8233b336e931aee |
| Tag | v1.0.0-quartz-origin173 |
| Commit | b66c03887ea3c16d7f7034089a3f86016999ec5b |
| Tree | 9f487713f3537008798e5f7fa674fdd0ddff4b24 |
| mcts_demo SHA-256 | c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118 |
| docs/production/PRODUCTION_GATES_SPEC.json SHA-256 | 88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c |
| Origin173 backup | /mnt/extdrive/QuartzResearch/quartz_origin173_prod_backups |

**실행 경로.** 새 전체 worktree의 루트에서 시작한다. 계획 전용 sparse worktree에는 런타임이 없다. 아래 변수는 이후 명령의 공통 입력이다. 다른 호스트에서는 기존 경로와 원본 해시부터 대조한다.

```bash
set -euo pipefail
ROOT="$PWD"
D=docs/production/origin174
Z=docs/research/quartz_origin173_prod_release_20261214
HOMEQ="$HOME/quantum/research"
OLD="$HOMEQ/quartz_origin173_prod_release_20261214"
export Q173_RUN="${OLD}_run"
export Q173_RUN171="$HOMEQ/quartz_origin171_combo_20261213_run"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
test -x ./venv/bin/python
git status --short --branch
git worktree list
git rev-parse HEAD
git ls-remote --symref origin HEAD 'refs/heads/*origin17*' 'refs/tags/v1*'
git merge-base --is-ancestor b66c03887ea3c16d7f7034089a3f86016999ec5b HEAD
df -h . /tmp /mnt/extdrive
mountpoint /mnt/extdrive
nvidia-smi
./venv/bin/python "$D/check_plan.py"
./venv/bin/python "$Z/verify173.py"
sha256sum "$Q173_RUN/target/release/mcts_demo" docs/production/PRODUCTION_GATES_SPEC.json
rc=0
./venv/bin/python "$D/probe_server.py" "$Q173_RUN/target/release/mcts_demo" || rc=$?
printf 'old probe exit %s\n' "$rc"
```

기존 173의 예상 red는 정상 표기 20/20에서 2, 콜론 앞 공백 20/20에서 이미 점유된 0이다. 프로세스 오류는 이 반례가 아니다. 변경 후에는 양쪽 모두 2, rc=0이어야 한다. 규격은 [RFC 8259 §2](https://www.rfc-editor.org/rfc/rfc8259#section-2)다. 과거 자료가 없다면 원본 번들·RAW173과 Origin171 및 참조 자료를 검증 복원한다. CPU replay와 새 훈련을 혼동하지 않는다.

**GPU.** 2026-12-14 실측은 RTX 3070 8 GiB였다. AGENTS.md의 5070 Ti 기재는 실측과 다르다. 현재 장비, venv, PyTorch, 드라이버, GPU 점유자를 다시 확인한다. 내부 볼륨 가용량은 계획 작성 때 약 14GB였다. 외장 마운트의 실행권·파일 권한·여유·실측 속도를 확인하고 큰 raw와 보존본은 외장에 둔다. 디스크 부족을 이유로 다른 세션 worktree나 원자료를 삭제하지 않는다.

```bash
# 사용자 CUDA 작업 직전 GPU 상태와 소유자를 확인한 후 단독 서브셸로 실행
(
  set -eu
  owner="quartz174-check-$$"
  "$HOME/.local/bin/ctxc" cycle gpu-status
  "$HOME/.local/bin/ctxc" cycle gpu-on "$owner"
  trap '"$HOME/.local/bin/ctxc" cycle gpu-off "$owner"' EXIT
  ./venv/bin/python -Bu "$D/replay_gen0.py"
)
```

GPU가 이미 예약됐으면 다른 소유자를 해제하지 말고 독립 CPU 작업을 한다. 장기 작업은 6시간 이전 동일 소유자 갱신 후 종료 시 해제한다. 사용자 GPU 작업 중 로컬 언어모델은 호출하지 않는다. 재평가 스크립트는 173 버전의 docs/research를 기준으로 한다. 후속 코드가 바뀌면 QUARTZ_DOCS_ROOT를 검증된 173 checkout의 docs 절대경로로 설정한다. 171 훈련 패널과 173 모델은 Git만으로 모두 복원되지 않는다.

## 구현 작업 단위와 시험

각 노드에서 반례/실패 시험 → 기대한 이유로 실패 확인 → 최소 수정 → 집중 시험 → 영향 통합 시험 → 커밋·백업·게시 순으로 진행한다. R 단계에서는 명제·반례·수치 검산을 그 자리에 둔다. 역사적 파일은 입력 전용이다. 명령은 저장소 루트에서 실행한다.

| 소유 | 기존 참조 위치 | 신규 구현 제안 및 독립 확인 |
|---|---|---|
| C01 | 173 verify_production_gates173.py, decide173.py, adversarial_release_audit173.py | tools/quartz174/verify.py와 tests/test_origin174_evidence.py. verify(manifest, raw_dir)에서 파일 바이트를 다시 읽고 누락·0건·상충 시 nonzero로 끝낸다. 보고서의 PASS 플래그를 입력으로 승인하지 않는다. |
| C02 | src/mcts_server_parsers.rs jarr/jstr/jint, src/mcts_server.rs search_tictactoe/search_gomoku15 및 전체 move dispatch | typed MoveRequest → Result<ValidatedState, RequestError>. tests/test_origin174_server.py에서 공백·순서·숫자 범위·중복·필수 이력·오류 후 정상 요청을 외부 프로세스로 확인한다. |
| C03–04 | src/mcts/coevol166.rs, controller166.rs, src/mcts_server.rs | 공통 SearchRequest→SearchResult에 evaluator 식별, controller, 실제 방문·비용 trace를 둔다. tools/quartz174/parity.py와 tests/test_origin174_parity.py로 동일 고정비용 호출 비교, 타이머 예약·TT 무효화·legacy 분기를 확인한다. |
| C05–07 | 171 training171.py, 173 worker173.py, multigen_all7_173.py, lineage173.py | tools/quartz174/split.py, train.py, mutate.py와 tests/test_origin174_training.py. split manifest→동결된 표본 ID→train arm→평가 ledger. 중복 주입, 빈 mask, label 누수, seed 불일치, 복제 후보를 거부한다. |
| C08 | 173 arena173.py, engines_and_server173.py, quartz/elo.py | tools/quartz174/arena.py와 tests/test_origin174_arena.py. 양팔 load receipt·쌍 ID·종국 이력→W/D/L/C와 경계. 잘못된 idx가 leg[0]으로 대체되는 경로와 부분 쌍, 평가기 불일치, 전부 검열 입력을 탐지한다. |
| C09–P02 | 기존 CI tests-gate.yml, 173 replay, gate 명세 | tools/quartz174/verify.py, tests/test_origin174_release.py, docs/research/quartz_origin174/에 실행 계약과 재현법을 작성한다. 실제 CI에서 지원하는 항목과 로컬 GPU 전용 시험을 구분한다. |

새 파일명은 구현 제안이다. 동등한 기존 모듈을 활용하면 실제 경로를 영수증에 기록한다. 새 시험 작성 후 해당 항목을 실행한다.

```bash
cargo test --release origin174
cargo build --release --bin mcts_demo
./venv/bin/python "$D/probe_server.py" "${CARGO_TARGET_DIR:-target}/release/mcts_demo"
./venv/bin/pytest -q tests/test_origin174_*.py
./venv/bin/pytest -v tests/test_adversarial_audit_20261213.py
cargo test --release
cargo test --release --features idea-foundry
./venv/bin/pytest -q
git diff --check
```

필터가 0건이면 성공으로 세지 않는다. 최초 red와 최종 green 양쪽 로그를 남긴다. 재빌드는 173 g_prod_03_04_latency173.py의 clean archive 방식처럼 동일 toolchain, Cargo.lock, remap-path-prefix, LTO=false, codegen-units=8, incremental=0을 기록한다. 입력 ref를 최종 후보 SHA로 고정한다. 변경된 새 바이너리가 과거 바이너리와 같은 해시일 필요는 없다. 비교 대상은 동일 새 소스 두 번의 독립 빌드다.

## 단계별 영수증과 보존

- 실행 브랜치와 별도로 evidence 브랜치를 사용하거나 동일 원격의 독립 evidence ref에 영수증을 저장한다. RC 봉인 뒤 증거 기록 때문에 후보 SHA를 변경하지 않는다. 173 release branch와 tag, skeleton zip/patch 및 다른 사용자의 수정은 보존한다.
- 노드별 최소 필드는 attempt, node, state, parents, inputs_sha256, source_commit, tree, binary_sha256, evaluator_sha256, protocol_sha256, raw_manifest_sha256, commands, exit_codes, counts, output_sha256, findings, next, backup, remote_sha다. 해당 없는 항목은 이유를 적는다. 커밋 자신의 SHA나 영수증 자신의 해시를 내부에 넣지 말고 외부 후속 영수증으로 결합한다.
- 각 노드와 수정 단계에서 변경 파일만 명시적으로 stage하고 diff 검토 후 commit한다. 동일 SHA에서 로컬 bundle 및 raw 증분 백업과 일반 push를 병행하고 두 결과를 모두 확인한다. 원격은 git ls-remote로 대조한다. 실패 증거도 보존한다. 원격이 전진했으면 강제 push 없이 비교하고 통합한다.
- 외장 마운트의 신규 경로에 임시 bundle을 만든 뒤 git bundle verify, bundle list-heads, SHA-256 대조 및 fsync 후 원자적으로 교체한다. raw·체크포인트는 내용 해시로 중복 제거하고 단계별 manifest를 유지한다. 독립 복원으로 모든 보존 대상의 도달성을 확인한 뒤 동일 바이트 중복본만 정리한다. 서로 다른 증거·과거 태그·dirty worktree·활성 venv는 삭제하지 않는다.
- 각 노드가 보존·게시 확인되면 자동으로 다음 준비 노드를 시작한다. 장기 작업의 PID·진행량·로그·재개 위치를 기록하고 종료를 확인한다. 환경 차단은 다른 준비 노드를 중단할 사유가 아니다.

## 실패 전이와 종료

```text
attempt 1은 N00부터 시작
같은 실패를 반복할 때는 원인과 반례를 바꾸고 최소 수정 또는 이전 안전한 후보로 복귀
수정 후 attempt k+1에서 변경 입력 소유 노드와 모든 후손을 STALE 처리
변하지 않은 증거도 바이트·의미·의존성 검증 후에만 참조
준비 노드가 있으면 계속 실행하고 A01, A02를 매번 다시 수행
P02가 검증된 경우에만 RELEASED
```

예를 들어 `./venv/bin/python "$D/check_plan.py" C02`는 parser 변경의 후속 재검증 목록을 출력한다. 계약 변경은 R03 또는 해당 정의부터, 컨트롤러 수정은 C03, 데이터 키는 C05, 후보 교체는 C06, arena 통계는 R06 또는 C08부터 다시 검증한다. 직접 의존성이 표에 누락됐으면 무효화 범위를 넓힌다. 새 이론·알고리즘 연구 회차는 R01–10 전부 후 C01–10 전부를 다시 수행한다. 동일 회차의 국소 수정은 검증된 비영향 노드를 재사용한다.

P0는 불법 수·상태 손실·데이터 훼손·부정 승인, P1은 검색 불일치·누수·무효 통계·재현 실패, P2는 결과에 영향 없는 제한으로 분류한다. 같은 결함이 두 번 재발하면 독립 반증·최소 재현·대안 구현으로 전환한다. 임의 횟수 소진, 시간 경과, 일부 성공만으로 종료하지 않는다. 모든 허용 경로를 소진한 외부 권한·자원 부족이나 필수 조건을 충족하지 못한 경우 HOLD와 정확한 재개 명령을 남긴다. 과학적 음성 결과는 삭제하지 않는다.

## 최종 게시

제안 버전은 v1.0.1-quartz-origin174다. 공개 API 호환성 변화가 있으면 적합한 새 버전을 R10에서 결정한다. R10에서 고정한 출하 범위를 사후 하향하지 않는다. 이미 존재하는 tag는 이동하지 않는다. 승인 SHA가 바뀌면 A02를 재사용하지 않는다.

```bash
# A02를 통과하고 실행 권한이 있는 게시 노드에서만 사용한다.
# RC, TAG, NOTES, ASSETS는 approval.json과 검증된 패키지에서 읽는다.
: "${RC:?}" "${TAG:?}" "${NOTES:?}" "${ASSETS:?}"
test "$(git rev-parse "$RC^{commit}")" = "$RC"
test -z "$(git ls-remote origin "refs/tags/$TAG")"
git tag -a "$TAG" "$RC" -m "QUARTZ $TAG"
git push origin "refs/tags/$TAG"
test "$(git ls-remote origin "refs/tags/$TAG^{}" | cut -f1)" = "$RC"
gh release create "$TAG" --repo cosmosapjw-quantum/quartz --verify-tag --latest=false \
  --title "QUARTZ $TAG" --notes-file "$NOTES" "$ASSETS/SHA256SUMS" "$ASSETS/quartz-release.tar.gz"
gh release view "$TAG" --repo cosmosapjw-quantum/quartz --json url,isDraft,isPrerelease,assets
```

위는 새 태그의 최초 경로다. gh가 없으면 승인된 동등 API를 쓴다. 태그만 게시된 경우 동일 SHA인지 확인 후 누락된 게시부터 재개한다. 공개 자산은 허용 목록에 한정하고 모델·엔진 배포권 및 비밀정보를 검사한다. 별도 경로에 원격에서 git clone --branch와 gh release download를 수행한다. 내려받은 SHA256SUMS 자체도 승인 manifest와 대조하고 sha256sum -c, 설치, 기동, probe, 레인 검증과 rollback을 수행한다. 출시 후 결함은 새 패치 릴리스로 처리한다. main 병합, 기본 브랜치 변경, 실서비스 배포는 별도 권한이 있는 경우에만 실행한다. GitHub Release와 실제 서비스 전환은 다른 작업이다.
