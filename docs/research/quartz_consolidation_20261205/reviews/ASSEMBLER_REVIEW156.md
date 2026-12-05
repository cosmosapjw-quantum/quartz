# Origin156 curated archive assembler: bounded integration review

## 판정

아래 source 버전의 assembler, materializer index, generic archive/cleanup interface 사이에서 구체적인 integration blocker는 발견하지 못했다. 검토는 로컬 source 읽기와 스키마·호출 경계 대조에 한정한다. 새 테스트, 원격 실행, 과학 데이터 변경, archive 생성, cleanup을 실행하지 않았다.

| Source | SHA-256 |
|---|---|
| `portability_agent/assemble_consolidation156.py` | `8db5dbd0a456091b88e1d629a3866b2ee16fec4d0f420f8be3315348aeb48af4` |
| `portability_agent/materialize_retention156.py` | `4e2f7c7339a7592e250b94cf3501c936e2c4d3608a174277fe3c483e9f28ae9b` |
| `native_agent/consolidation156/consolidate156.py` | `8a58be5d65054fe13908faf6c7d834c5a898f7cdab0628aeb61209f992404185` |
| `portability_agent/close_ssd_operations156.py` | `1a55a2b98bdee685e1324646723fcb0505e2cceff3e9e7d81594573b4fb2765f` |

마지막 closure source는 assembler가 소비하는 `immutable_legacy_STATE`, `ssd_stage_evidence`, SSD recovery identity 필드의 producer interface만 확인했다. Closure 전체와 generic cleanup gate의 독립 검토는 native agent 담당이다. 앞선 별도 SSD source 리뷰의 이전 closure pin을 이 파일이 소급해 바꾸지 않는다.

## 실제 연결 확인

**Materializer → assembler.** `origin157_dependency_selection/v1`의 완료 status, maintenance HEAD, original C10 manifest SHA/head, `active_data_root`를 대조한다. `active_data`의 각 row는 C10 data SHA·size·mode와 대응하고, active tree의 data 파일이 index와 정확히 일치해야 한다. `runtime_retention`과 `exclusion_projection`은 `relative_to_dependency_index`로 찾기 때문에 producer에 남은 원래 절대 provenance path를 다시 열지 않는다. Projection identity에 선택적인 mode가 없을 수 있다는 producer 계약도 허용한다. `archive_only_data`는 원 C10 metadata와 대조한 뒤 원 DATA 경로의 명시적 archive row가 된다. 아직 읽지 않은 payload를 byte 검증 완료라고 선언하지 않는다.

**Assembler → archive.** `origin156_archive_plan/v1`의 `files` 각 항목이 generic `validate_rows`/`archive`에서 요구하는 source, archive_path, role, expected_stat 및 선택적 SHA를 제공한다. 상대 archive path, 예약 이름, 중복·file/prefix 충돌, symlink source를 검사한다. 외부에서 제공된 history/sibling/legacy selection은 각 명시 inventory/root 안으로 제한된다. Generic archive가 실제 각 payload의 full SHA를 계산하고, 주어진 SHA·metadata와 비교한 뒤 durable archive를 만든다. Assembler의 완료 status는 목록 작성이며 archive·restore 성공이 아니다.

**SSD storage 전환.** 실행 인수 `--external156=HOT`는 현재 승격된 SSD의 publication/20 manifests/readback/closure를 읽는 경로다. SSD closure일 때 해당 경로가 정확히 HOT이어야 한다. Old USB156, USB155, probe, HOT, HOTOPS, old DATA, CURRENT156은 이 metadata 선택과 별개로 cleanup 요청에 포함된다. 따라서 HOT을 넘긴다고 old USB root 퇴역 요청이 사라지지 않는다. `usb_completion=false`·same-device와 full restore proof를 구분하는 새 SSD closure를 수용하며, 기존 USB 실패를 성공으로 바꾸지 않는다.

**Auxiliary 6개 → 정확한 5개 root.** Pinned `AUXILIARY_SCOPE156.json` SHA `6594df5116574fc1b7ac8ad395037167287ad2e000fd5fb6195777b17216dc24`의 6개 payload를 읽고 SHA·bytes·mode·identity를 확인한다. 삭제 요청은 별도의 정확한 5개 allowlist root로 제한된다. 같은 audit bytes는 한 payload와 source alias/provenance로 표현한다. 이 alias는 과거 원래 pathname을 모두 물리적으로 다시 생성했다는 뜻이 아니다. MQFT cross-project ZIP을 남긴다는 scope 선언을 요구하고, MQFT inventory 경로들은 protected root에 포함한다.

**Assembler → cleanup request.** `origin156_cleanup_request/v1`의 path/kind/reason/identity/protected_roots/allow_closed156_retirement가 generic `plan_cleanup` 입력과 맞는다. Request 생성은 삭제를 수행하지 않는다. 실제 실행 전에 generic helper가 새로운 tree seal과 독립 archive restore·fresh runtime gate를 요구한다.

## 삭제 경계 대조

- Primary repo 자체·조상과 `.git`, active materialization, OPS, 공유 Python 환경·uv Python, MQFT 경로, assembler output은 보호한다. Primary 아래 요청 가능한 것은 검증된 generated subtree·cache·명시된 private context뿐이며 generated subtree에 tracked 파일이 있으면 거부한다.
- 등록 worktree를 inventory에서 누락하거나 다른 삭제 root 안에 숨길 수 없다. 중첩된 일반 root는 명시적 조상 한 번으로 정리하고 disposition을 남긴다. CURRENT156 worktree는 마지막으로 정렬되며 generic helper도 같은 조건을 검사한다.
- Cleanup root의 symlink는 literal link 자체로 분류한다. Generic snapshot/unlink가 referent를 따라가지 않고 원 link target과 inode identity를 검증하는 계약과 맞는다. 보존 archive source의 symlink는 허용하지 않는다.
- `--external156=HOT` 중복과 explicit HOT/USB155 등의 중복은 path-keyed record에서 하나로 정리한다. old DATA를 퇴역하더라도 active materialization은 protected root로 남는다.
- Assembler는 원 native source/helper를 수정하지 않는다. Root가 실제 승인한 archive 위치·cleanup path 집합은 생성된 계획과 runtime gate에서 최종 판정해야 한다.

현재 완료 범위는 source/interface 검토다. 실제 AUXILIARY payload, 최종 archive 구성·SHA·크기, fresh restore/runtime, USB 및 SSD 사본 퇴역, CURRENT156 최종 삭제는 이 문서의 완료 주장에 포함되지 않는다.
