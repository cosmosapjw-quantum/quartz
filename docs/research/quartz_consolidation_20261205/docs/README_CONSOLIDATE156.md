# Quartz Origin156 통합 백업·정리 실행기

`consolidate156.py`는 명시한 보존 파일 목록을 하나의 `tar.gz`로 만들고, 별도 프로세스에서 모든 멤버를 복원·검증한 뒤, 명시한 폐기 경로만 정리하는 표준 라이브러리 실행기다. 보존 대상 선택과 원격 실행은 root 작업이 담당한다. 이 산출물의 검증 범위는 로컬 파일시스템/Git fixture이며 실제 Quartz 통합 백업, 실제 46개 native 실행, 실제 디스크 회수 완료를 뜻하지 않는다.

## 실행 순서와 CLI

모든 경로 인수는 절대 경로다. 출력의 상위 디렉터리는 미리 존재해야 하며, 산출물은 배타적으로 생성한다. 기존 출력은 덮어쓰지 않는다. 실패한 산출물과 영수증을 보존한 뒤 별도 시도로 진행해야 한다.

1. 원 Origin156의 20단계 게시와 전체 복원을 확인한 `FINAL_CLOSURE156.json`을 확보한다. 기존 외장 복원·정리 계약 또는 USB 오류 뒤 승인된 명시적 SSD 복원 계약 중 실제로 완료한 branch를 사용한다. 유지할 primary checkout과 maintenance HEAD, 새 active data, P2 환경을 확정한다.
2. 보존 소스와 private overlay를 선택하고 현재 Git의 모든 refs 및 모든 등록 worktree HEAD를 bundle로 만든다.
3. bundle과 bundle receipt를 포함한 보존 파일 계획을 고정하고 archive를 생성한다.
4. 별도 프로세스로 archive 전체 SHA와 모든 멤버를 확인하면서 새 디렉터리에 복원한다. bundle은 빈 bare repository에 복원하여 refs와 worktree tip 객체도 확인한다.
5. 원래의 경량 runtime 실행기로 canonical primary/data의 M46 native probe를 수행한다. 이 실행은 archive 검증이 끝난 뒤 시작해야 한다. root가 별도로 계획한 복원본 runtime smoke도 독립적으로 보존한다.
6. 최종 명시적 폐기 경로를 계획하고 SHA로 고정한다. 성공한 원 closure와 새 portable runtime receipt를 gate에 지정한 뒤 cleanup을 한 번 실행한다.

```text
consolidate156.py bundle
  --repo ABS --bundle ABS --receipt ABS

consolidate156.py archive
  --plan ABS --plan-sha256 SHA256 --archive ABS --receipt ABS

consolidate156.py verify
  --archive ABS --receipt ABS --receipt-sha256 SHA256
  --output ABS --restore-dir ABS

consolidate156.py plan-cleanup
  --request ABS --request-sha256 SHA256 --output ABS

consolidate156.py cleanup
  --plan ABS --plan-sha256 SHA256
  --verification ABS --verification-sha256 SHA256
  --gates ABS --gates-sha256 SHA256 --journal ABS
```

각 실행은 `python -B /absolute/path/consolidate156.py ...` 형식으로 호출한다. Git bundle 생성을 제외한 archive·검증 작업은 Git을 쓰지 않으며, 검증 단계에서 bundle이 지정된 경우에만 새 bare 저장소에 로컬 Git을 실행한다. cleanup은 각 등록 worktree의 파일을 명시적 계획대로 제거한 뒤 `git -C COMMON_GIT_DIR worktree remove --force ABSENT_WORKTREE_PATH`로 해당 registry 항목을 해제한다. 이 순서는 실제 로컬 Git fixture로 확인했다.

## 보존 계획

```json
{
  "schema": "origin156_archive_plan/v1",
  "files": [
    {
      "source": "/absolute/regular/file",
      "archive_path": "data/relative-name.json",
      "role": "scientific_summary",
      "sha256": "OPTIONAL_64_HEX",
      "expected_stat": {
        "dev": 0,
        "ino": 0,
        "bytes": 0,
        "mtime_ns": 0,
        "mode": 420,
        "file_type": 32768
      }
    }
  ],
  "source_roots": ["/optional/allowed/source/root"],
  "policy": {}
}
```

`source_roots`, 각 행의 `sha256`, `expected_stat`는 선택 항목이다. 실제 source는 canonical regular file이어야 한다. symlink와 symlink를 통과하는 상위 경로는 거부한다. 보존할 symlink 관계는 root selector가 일반 JSON metadata로 기록해 계획에 넣는다. `archive_path`에는 절대 경로, `..`, 중복 경로, 파일/하위 경로 충돌을 허용하지 않는다.

`role`은 보존 이유를 기록한다. `git_bundle`과 `git_bundle_receipt` 두 값은 실제 Git 복원 검증을 활성화하므로 정확하게 사용해야 한다. 각 bundle에는 bundle SHA가 일치하는 receipt 멤버가 하나 필요하다. `MANIFEST156.json`과 `_verification_git156/`는 내부 예약 이름이다.

원 선택 단계의 stat에는 `ctime_ns`, `nlink`, `allocated_bytes`를 더 넣어도 된다. 선택 시점과 archive 생성 시점 사이의 이전 하드링크 정리를 허용하기 위해 선택 stat 비교는 `dev/ino/bytes/mode/file_type/mtime_ns`만 사용한다. 그러나 각 실제 archive read에서는 새로 측정한 전체 stat을 open 전후·read 전후·최종 seal 전후 모두 대조한다. 모든 보존 멤버의 실제 SHA256을 직접 산출하고 source 변경이 있으면 중단한다.

archive는 gzip level 1로 스트리밍한다. 압축 출력과 상위 디렉터리를 fsync한 뒤 전체 압축 파일 SHA를 읽어 확인한다. 모드와 ns 단위 mtime을 manifest 및 tar PAX header에 보존한다. private patch·untracked source overlay도 선택된 일반 멤버로 보존하며 이 실행기는 공개 게시를 수행하지 않는다. Git commit/ref history와 worktree별 미커밋 overlay는 별도 자료다. bundle만으로 미커밋 내용이 보존되었다고 판단하면 안 된다.

## 독립 복원 확인

검증은 archive 생성 receipt와 다른 PID에서 수행한다. fresh restore directory에 모든 regular member를 복원하며 SHA·bytes·mode·mtime·전체 멤버 집합을 manifest와 대조한다. 복원한 파일은 다시 열어 SHA·mode를 확인한다. bundle은 새 bare 저장소에 fetch하고 source refs 및 등록 worktree tip의 객체를 확인한다. ref 대상이 tree인 경우도 지원한다.

성공 상태는 `origin156_curated_archive_verification/v1` / `full_archive_and_restore_verified`다. 이 receipt에는 전체 manifest와 복원 Git proof가 포함된다. 실패 시 archive와 복원 도중 생긴 파일은 보존한다. restore scratch는 cleanup 동안 보호하며 root가 후속 절차로 정리한다.

## 폐기 계획

```json
{
  "schema": "origin156_cleanup_request/v1",
  "paths": [
    {
      "path": "/absolute/explicit/retired-root",
      "kind": "directory",
      "reason": "보존된 source와 요약 외의 재생성 가능한 과거 실행 자료",
      "identity": {"dev": 0, "ino": 0, "mode": 493}
    }
  ],
  "protected_roots": [],
  "allow_closed156_retirement": true
}
```

`kind`는 `worktree`, `directory`, `file`, `symlink` 중 하나다. `identity`는 선택 항목이다. 계획 단계는 각 명시적 root의 모든 경로 membership과 identity, literal symlink target, 부모 directory identity를 기록한다. 중첩된 폐기 root, 특별 파일, 내부 mount를 거부한다. 폐기하기로 명시한 과거 raw 데이터에는 전체 content hash를 요구하지 않는다. 보존 자료의 SHA 검증은 별도로 필수다.

primary 저장소 `.git`, P2 환경, uv base Python, 현재 mainOPS, canonical active data는 항상 보호한다. primary에서는 `results/artifacts/tmp/target`와 명명된 cache leaf, privately archived context 파일만 허용한다. 명명된 cache leaf는 `__pycache__`, `.pytest_cache`, `.ruff_cache`, `.mypy_cache`이며 `.git` 내부는 금지한다. Dropbox siblings는 명시적으로 계획한 `quartz_*` 항목만 허용한다. 이전155 backup symlink는 `kind=symlink`로 literal unlink하고 대상 파일은 건드리지 않는다.

Root의 추가 명시적 정리 범위로 다음 다섯 auxiliary 항목을 허용한다. archive 선택과 검증, 명시적 cleanup 계획은 그대로 필요하다. 이 immediate parent 아래에서는 목록 밖의 이웃 경로를 거부한다.

| 정확한 경로 | 보존 후 정리 범위 |
|---|---|
| `/home/cosmosapjw/Dropbox/FRG_Quartz_MCTS_and_Metacontrol.pdf` | Quartz 이론 packet 원본 |
| `/home/cosmosapjw/Dropbox/QUARTZ_FRG_THEORY_HANDOFF_20261130.zip` | Quartz 이론 handoff packet 원본 |
| `/home/cosmosapjw/storage_cleanup_20261205_workstation/disk_cleanup_quartz_targets_audit_20261205.json` | 중복 Quartz 정리 audit metadata |
| `/tmp/disk_cleanup_quartz_targets_audit_20261205.json` | 중복 Quartz 정리 audit metadata |
| `/home/cosmosapjw/storage_cleanup_20261202_round7_worktree_metadata/quartz_multigame_decomp_20261130` | 지정된 과거 Quartz worktree metadata |

현재156 source/RUN/HOT/HOTOPS/EXTERNAL 폐기는 `allow_closed156_retirement=true` 및 실제 closure gate가 함께 있어야 한다. 현재156 worktree가 목록에 있으면 마지막이어야 한다. archive, verification receipt, restore scratch, gate, plan, journal, 실행 중인 이 helper는 추가 보호된다.

다른 root의 하드링크를 먼저 제거하면 뒤 root의 `ctime/nlink`가 달라질 수 있다. 따라서 폐기 identity 비교는 `dev/ino/bytes/mode/file_type/mtime_ns`와 계획한 membership·link target을 사용한다. 하드링크별 추정 용량 합계와 실제 `statvfs` 가용 공간 증가는 다르므로 회수량은 root 작업의 최종 관측으로 보고한다.

## 성공 gate와 실패 의미

```json
{
  "schema": "origin156_cleanup_gates/v1",
  "original_closure": {
    "path": "/absolute/FINAL_CLOSURE156.json",
    "sha256": "EXACT_64_HEX",
    "require": {"status": "twenty_stages_published_external_restore_verified_duplicates_removed"}
  },
  "portable_runtime": {
    "path": "/absolute/SUMMARY156.json",
    "sha256": "EXACT_64_HEX",
    "require": {"status": "implementation_verified"}
  }
}
```

호출자가 추가하는 `require` 조건과 별개로 원 closure의 실제 schema·terminal success·R01..R10/C01..C10 순서·20회 drift 기록·Git 종료 상태·native/external restore 성공을 강제한다. CI all-green을 새로운 조건으로 추가하지 않는다. 실제 원 closure가 기록한 CI 결과를 유지한다.

USB/UAS 오류 이후 승인된 SSD 전환에는 `original_closure.require`에 실제 schema `origin156_ssd_operational_closure/v1` 및 status `twenty_stages_published_ssd_restore_verified_usb_copy_incomplete`를 지정한다. 이 branch는 exact HOT 경로, 독립 physical device 아님·USB completion 아님, SHA `afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0`인 원 full restorer, exact stopped-writer/불변 legacy C05 STATE, 전체 path·mode·post-probe 재검증, 20개 후보·9개 event를 추가로 요구한다. 같은 20-stage order/Git/native+external restore 조건도 유지한다. 여기서 external restore probe는 복원된 외부 게임 엔진의 실제 실행을 뜻하며 USB 저장 매체의 복원 성공을 뜻하지 않는다.

새 SSD closure는 과거 USB 복사 미완료를 보존하고 중복 정리를 이번 curated consolidation 이후로 미룬다. 따라서 과거 외장 성공 status로 이름만 바꾸거나, 호출자 `require`를 실패 상태에 맞춰 삭제를 승인하는 것은 허용되지 않는다. 이미 보존한 외장 branch의 동작과 실패 기록은 그대로 유지된다.

portable runtime은 실제 schema, 성공 상태, 46개 서로 다른 lane/seed receipt, F arm, query 1회, pending 없음, native exit 0, 새 fit/game/credit 없음, source 재확인, 전체 RUN 복원 주장을 하지 않는 상태를 요구한다. 또한 독립 archive 검증 뒤 시작된 실행이어야 한다. runtime retention의 모든 필수 파일은 cleanup 직전 현재 SHA/bytes/mode를 재확인하고 검증된 archive member와 연결한다. repo-scope 파일만 exact runtime HEAD:path의 복원 Git blob으로 대신 연결할 수 있다. 데이터의 archive coverage가 빠지거나 실행 이후 파일이 바뀌면 삭제를 거부한다.

cleanup은 전체 archive SHA와 보존한 모든 원 source를 재검증하고, 계획한 폐기 tree의 membership/identity 및 process path binding을 확인한 뒤 시작한다. 프로세스 census는 cwd, exe, absolute argument path, open fd, mapped file 중 계획한 경로에 연결된 항목만 보고하며 environment를 출력하지 않는다. 성공 gate와 probe receipt는 폐기 root 밖에 있어야 한다.

각 root 직전의 기록을 durable journal에 쓴 뒤, identity를 확인한 parent fd 기준으로 계획된 leaf만 unlink/rmdir한다. 이미 관측한 unlink는 부모 fsync보다 먼저 progress에 반영한다. 실패하면 실제 root 존재 여부와 완료된 root/entry 수를 기록하며 자동 재시도하지 않는다. 실패가 일부 삭제 뒤 일어났다면 `cleanup_failed`는 자료가 모두 남아 있다는 뜻이 아니다. journal과 stderr의 observed state가 기준이다.

## 로컬 검증 범위

`test_consolidate156.py`는 임시 fixture에만 작업한다. 실제 파일 SHA/mode/ns mtime 복원, 배타적 생성, symlink/traversal 거부, 멤버 tamper, 보존 source 변경, 계획 이후 새 파일, cross-root hardlink, literal symlink, 부모 inode mismatch, unlink 뒤 fsync 실패, 잘못된 closure gate, runtime byte/archive coverage 누락, 실제 Git refs/tree object/detached tip/bare restore/worktree unregister를 확인한다. Native 및 연구 receipt는 이 fixture 안에서 합성한 gate 데이터이며 과학 실험으로 집계하지 않는다.

실제 호스트의 용량·FUSE/NTFS 성능·mount 오류·실행 중 프로세스 존재·원 C10 closure·canonical M46 probe는 root의 실제 실행 receipt로 별도 확인해야 한다. helper는 `renameat2`, 일반 rename fallback, staging hardlink에 의존하지 않는다.
