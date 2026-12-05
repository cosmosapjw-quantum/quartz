# Origin156 HOT 백업 adapter 인계

## 범위와 검토 대상

이 파일들은 origin155 storage adapter를156으로 옮긴 별도 계층이다. common156.py, restore156.py, stage 작성기, native source와 과학 RUN은 수정하지 않는다. 원격 명령, Git 명령, 실제 외장 백업 준비·게시·정리는 문헌/storage 담당자가 실행하지 않았다. Root의 change review 뒤 해당 환경에서 실행한다.

고정 값:

- ROOT: /home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205
- RUN: ROOT의 sibling quartz_origin156_amortized_memory_run_20261205
- HOT: ROOT의 sibling quartz_origin156_backup_hot_20261205
- OPS: ROOT의 sibling quartz_origin156_backup_hot_20261205_operations
- EXTERNAL = LOGICAL: /mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups
- Branch: research/quartz-origin156-amortized-memory-20261205
- BASE: 33dab1ff1a06b162fdb64c5401159fb22ff58026
- Frozen common156.py SHA256: 0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e

LOGICAL은 EXTERNAL과 같은 경로다. 별도의 symlink alias를 만들거나 사용하지 않는다. HOT과 외장은 서로 다른 device여야 하며, 준비 전에 historical CAS 총크기에5GB 여유를 더한 공간을 요구한다. 이번 R10의 CAS0도 허용하지만 CAS 개수 자체를0으로 고정하지 않는다.

## R10 bootstrap binding

prepare는 정확히 R01..R10이 게시된 뒤에만 시작한다. Root가 전달한 다음 identity를 코드 상수로 고정했다.

| 항목 | 값 |
|---|---|
| HEAD | 659a318b581b3edecd1cf5b333f833a650a7ab98 |
| Tree | 69cf916b415e8cb5b4ea9b47fb4baa7edf8394d2 |
| Manifest SHA256 | f045ef1bc6741932380d551943a0021823fcb615589c514953ad97c16bf6c03f |
| Delta bundle SHA256 | 3309cfb7a415b31db4251e47b22dcfbd4b5eb99b807cb6d9aaa494f44f1084a2 |

각 historical manifest, saved restore helper, BASE156.json, full base bundle와 최신 delta bundle의 byte SHA를 확인한다. Manifest/publication의 stage, head, tree, bundle, mathharness와 data 수가 일치해야 하고, 모든 단계는 동일한 BASE와 base bundle을 가리켜야 한다. 각 단계가 선언한 cumulative CAS verification count는 당시까지의 manifest union으로 다시 계산한다. Branch, live HEAD, live tree, BASE ancestry와 exact remote ref도 확인한다.

실제 source publication의 전체 bytes와 SHA는 STATE에 고정한다. Prepare 이후에도 adapter 자신의 SHA, common SHA, external directory의 device/inode, R10 source ledger, 이전 mirror 단계가 일치해야 한다. 어댑터 수정이 필요하면 STATE의 source pin을 임의로 우회하지 말고 root가 기존 상태와 수정본을 검토해야 한다.

## 백업 검증 범위

1. Prepare는 외장 metadata를 독립 regular copy로 HOT에 복사한다. 현재 RUN에서 동일 digest를 찾으면 그 bytes를 hash하여 seed할 수 있고, 나머지는 외장 CAS bytes를 직접 복사·hash한다. 모든 HOT historical CAS는 끝에 다시 full hash한다.
2. RUN에서 seed한 CAS의 외장 원본을 prepare에서 다시 읽지 않을 수 있다. 이 경우 외장에 대해 주장하는 것은 **게시된 R10의 full-byte 검증 기록과 현재 size/stat identity 유지**다. 새로운 외장 full-byte 검증으로 표시하지 않는다.
3. 각 coding checkpoint 전에 RUN의 새 digest를 HOT에 independent copy한다. Frozen common의 inherited-object hardlink 경로를 피하기 위한 단계다. Scientific writers는 해당 checkpoint 동안 quiescent해야 한다. 이후 frozen common이 HOT을 대상으로 current+historical unique CAS를 full hash한다.
4. Mirror는 HOT union을 다시 full hash한다. 새 외장 객체는 copy 중 hash와 독립 readback hash를 모두 수행한다. 기존 외장 객체의 stat이 이전 STATE와 같으면 bytes를 다시 읽지 않았다고 명시한다. 달라졌거나 index에 없으면 full hash한다.
5. Metadata·latest bundle·remote identity와 CAS stat을 확인한 뒤 외장 publication ledger를 마지막으로 확장한다. 정확히 이전 ledger에 한 단계만 추가할 수 있다.
6. 이전 cumulative delta bundle은 새 publication이 게시된 뒤, 그 bundle이 이전 원장에 정확히 등록되고 SHA와 ancestor 조건이 맞을 때만 제거한다. BASE, latest, unlisted bundle, historical manifest와 CAS는 이 경로에서 삭제하지 않는다.

stdout은 단계와 개수 위주로 출력한다. 필요한 per-object identity와 stat evidence는 파일 영수증에 보존한다.

## 호출과 실패 후 재개

ROOT에서, root 검토 후 실행할 명령 예:

    python -B docs/research/quartz_origin156_amortized_memory_20261205/storage_agent/hot_backup156.py prepare --execute

    python -B docs/research/quartz_origin156_amortized_memory_20261205/storage_agent/hot_backup156.py checkpoint C01 "stage note" --extra src/mcts/memory156.rs --execute

Python API:

    checkpoint(stage, note, extra=())

C01의 이전 단계는 R10, C02..C10의 이전 단계는 직전 coding 단계다. extra는 frozen common156.checkpoint에 그대로 tuple로 전달하며 기본값은 빈 tuple이다.

Frozen common이 HOT의 stage를 완성했는데 외장 mirror가 실패했다면 **checkpoint를 다시 실행하지 말고** mirror를 사용한다.

    python -B docs/research/quartz_origin156_amortized_memory_20261205/storage_agent/hot_backup156.py mirror C01 --execute

외장 ledger가 이미 새 단계로 게시됐지만 mirror receipt 복사가 실패한 경우 STATE는 이전 ledger를 유지한다. 재시도는 actual external ledger가 previous 또는 new인 경우만 허용하고, 새로 발견한 CAS는 full hash하여 완료한다. 원장이 다른 내용으로 분기하면 mutation 전에 실패한다. Partial bytes와 실패 영수증은 보존한다. 중단된 .partial 복사 파일을 자동으로 지우거나 덮어쓰지 않는다.

Prepare가 일부 bytes를 만든 뒤 실패하면 HOT/OPS를 보존하며 자동 재준비하지 않는다. 해당 상태는 root 검토 대상이다. CLI의 --execute는 실수 방지 장치이며 이 로컬 구현 인계가 원격 실행 완료를 뜻하지 않는다.

## C10 full external restore receipt의 정확한 계약

현재 theory용 restore156.py의 status=code_data_verified receipt는 cleanup을 통과하지 않는다. Root가 실제 final restore와 native/external probe를 수행하고 EXTERNAL/READBACK-C10.json에 아래 필드를 기록해야 한다. 아래 항목은 검사를 통과시키기 위한 수동 선언이 아니라 실제 실행 결과여야 한다.

| 필드 | 검증 조건 |
|---|---|
| status, stage | implementation_verified, C10 |
| head, tree | 최종 C10 publication과 일치 |
| manifest_sha256, bundle_sha256 | 최종 publication의 manifest_sha, bundle_sha와 일치 |
| publication | 최종 C10 publication row 전체와 동일 |
| backup_directory_used | 실제 EXTERNAL 경로 |
| cas_objects_checked | R01..R10,C01..C10 전체 manifest의 unique digest union 수 |
| current_unique_cas_objects | C10 manifest의 unique digest 수 |
| historical_only_cas_objects_verified | 전체 union에서 current unique를 뺀 수 |
| historical_union_unique_bytes | 전체 unique CAS의 manifest size 합 |
| data_paths_restored | C10 publication.data_files |
| data_file_modes_and_sizes_verified | data_paths_restored와 같음 |
| mathharness_sha256 | C10 publication.mathharness_sha |
| historical_manifest_identities | 20단계를 순서대로, 아래 entry 형태로 기록 |
| native_restore_probe.status | implementation_verified |
| native_restore_probe.returncode | 0 |
| external_restore_probe.status | implementation_verified |
| external_restore_probe.exit_code | 0 |

historical_manifest_identities 각 entry의 필수 필드:

    stage
    manifest
    manifest_sha256
    data_paths
    unique_cas_references

각 값은 해당 historical publication, manifest와 정확히 일치해야 한다. Root가 수행하는 native binding/gate/fit 검증과8개 external probe의 상세 receipt는 추가 필드/별도 artifact로 보존하고, 위 두 aggregate status는 모든 해당 probe가 성공한 실제 결과를 요약해야 한다. Cleanup은 이 두 aggregate 성공을 요구하며 현재 generic contract 자체가8개 lane 이름을 별도로 hardcode하지는 않는다.

## 최종 중복 정리

    python -B docs/research/quartz_origin156_amortized_memory_20261205/storage_agent/cleanup_hot_backup156.py --execute --quiescent

정리 전에 root가 checkpoint/restore/log writer를 종료해야 하며 stdout/stderr는 HOT/OPS 밖에 둬야 한다. Cleanup은 pinned adapter SHA, exact R10 provenance,20개 stage, 강한 C10 restore receipt, completed C10 STATE를 확인한다. HOT은 다시 full hash하고, 외장 CAS stat이 완료된 mirror STATE에서 바뀌지 않았는지 확인한다.

OPS의 STATE, 모든 receipt, 실패 .partial bytes와 log를 외장 hot_operations156/CLEANUP-C10-.../ops에 독립 복사하고 full hash한 뒤, BEFORE_DELETE와 identity inventories를 남긴다. 검증한 snapshot과 현재 경로가 그대로일 때만 고정된 HOT과 OPS 두 디렉터리를 제거한다. Git source, scientific RUN, parent155 backup/worktree, BASE나 external publication은 삭제 대상이 아니다. Same-UID /proc 관측은 모든 privileged/unreadable process를 포괄하지 않으므로 --quiescent는 root가 통제하는 writer의 종료 확인을 요구한다.

## 압축과 byte identity

Adapter는 파일 bytes를 압축하거나 재인코딩하지 않는다. Upstream에서 lossless log archive를 만들면 그 archive가 새로운 byte identity로 CAS에 들어간다. 원래 log bytes의 SHA와 decompression 검증을 별도로 보존해야 하며, 과거 manifest가 참조하는 원래 CAS를 compressed semantic equivalent라는 이유로 제거하지 않는다.

## 로컬 검증과 다음 gate

Keystone implementation의 isolation은 신규 storage_agent 디렉터리만 편집하는 것으로 확보했다. 이 scratch는 Git 저장소가 아니며 root의 명시적 No Git 지시를 지켜 Git 상태 명령도 수행하지 않았다. 기존 common156.py의 SHA는 앞뒤로 동일하게 확인했다.

변경 전 parent155는 C01을 거부하고 extra keyword를 받지 않았다. 이 두 실패를 실제로 관측한 뒤 구현했다. 임시 파일을 이용해 실제 manifest/CAS 검사, independent copy, 외장 ledger 게시 순서, mirror receipt 실패 후 재개, 강한 readback rejection, 전체 OPS archive와 exact-snapshot 삭제를 검증했다. 테스트는 실제 remote Git, 외장 device, 충분한 공간, 실제 bundle 복원/모델 실행을 증명하지 않는다.

다음 필수 event: root change-review → 정확한 source SHA 확인 → 실제 R10 prepare → C01 checkpoint. Final cleanup은 C10 full external restore 이후에만 실행한다.
