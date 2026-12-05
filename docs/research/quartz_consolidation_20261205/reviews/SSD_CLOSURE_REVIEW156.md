# SSD operational closure 및 정리 gate 독립 검토

**판정: 아래 exact source 범위에서 추가 concrete blocker 없음.** 이 문서는 source 대조와 기존 author fixture 로그 확인이며, 실제 C10 publication/full restore/closure 생성/삭제 성공을 뜻하지 않는다. reviewer가 추가 원격 작업이나 test suite를 실행하지 않았다.

| 대상 | SHA256 |
|---|---|
| `portability_agent/close_ssd_operations156.py` | `57bf4e3c07f55941c420bf80fbf1e37b9d7102c95cde382f20eac40dcf7e9903` |
| 변경된 `native_agent/consolidation156/consolidate156.py` | `8a58be5d65054fe13908faf6c7d834c5a898f7cdab0628aeb61209f992404185` |
| 보존된 이전 consolidate source | `e9d715d45e66b090b6ef78b7894d81975ad3de2d55978667278e255494f01680` |
| 실제 full restore producer | `afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0` |
| SSD checkpoint producer | `a7c7181a8ec7e9bbaa0697a3d5a6ab484e625d24443b5b4df1c7548a8b25e603` |

## 확인한 연결

새 closure는 exact C10 clean Git HEAD/tree/remote, 불변 parent155, 20개 publication/stage/drift, 20개 후보·9개 실제 event·정규화된 최종 가중치, 원 science identity를 요구한다. 상태는 `twenty_stages_published_ssd_restore_verified_usb_copy_incomplete`로 별도 정의하며 같은 SSD의 backend를 외장 또는 독립 physical device의 성공으로 표시하지 않는다.

`SSD_PUBLICATION_COMPLETE156.json`과 다섯 C06–C10 state, 네 C07–C10 dispatch/log identity가 실제 a7c718 producer schema와 맞는다. `barrier.syncfs_calls=1`, `directory_fsync=true`를 요구한다. legacy C05 STATE는 `eeed6b94e2a2cb14dbfa416be62eec08b0c737173603b931a705e66630a36df2`로 고정하여 읽기·재확인하며 변경하지 않는다.

`validate_restore`는 원 afa53 restorer의 실제 field 구조와 대조했다. C10 head/tree/publication/manifest/bundle/mathharness, 20개 historical manifest identity와 전체 CAS union accounting, current paths·mode·post-probe 재검증 수, native `returncode=0` 및 external `exit_code=0`을 확인한다. Saved common/restore source도 final manifest와 대조한다. 이 collector 자체가 CAS payload를 다시 전부 해시하는 것으로 주장하지 않고 원 pinned full restore의 실제 receipt를 소비한다.

초기 closure `595d78298797e749d9021abc0060b6484584f5188ca1bba1c443b4a09ed66193`를 읽었을 때, 기존 `cleanup_hot_backup156.check_readback`에서 수행하던 bundle/hash 및 mathharness identity 대조가 빠져 있었다. 두 identity 대조와 각 stage의 실제 durability barrier 조건을 추가하도록 요청했고 위 57bf source에서 반영을 확인했다. Author의 `SSD_CLOSURE_TESTS156_01.log`에는 이 반례들을 포함한 6개 fixture, 0.024초, exit 0이 기록돼 있다. reviewer는 재실행하지 않았다.

## 정리 helper의 변경 범위

원 e9d715 source와 AST·diff를 대조했다. `validate_original_closure`가 추가되고 `validate_gates`가 이를 호출한다. 기존 external closure branch를 유지하면서 새 SSD schema/status branch에는 실제 HOT 경로, independent-device/USB-completion false, pinned full restore, 정확한 stopped-writer·legacy-STATE identity, full path/mode/post-probe coverage와 scientific census를 요구한다. 두 branch 모두 원 20-stage order/Git/native+external restore 조건을 그대로 적용한다.

Archive 전체 SHA·멤버 복원 검증, runtime 필수 current-byte 및 archive/Git-blob coverage, portable M46 receipt, source 재검증, explicit tree/parent-fd unlink와 실패 관측 기록은 이번 storage branch 변경에서 바뀌지 않았다.

별도로 root가 승인한 `AUXILIARY_RETIREMENT` 다섯 literal 경로와 `safe_targets`의 해당 immediate-parent 제한이 추가됐다. 이는 FRG theory packet과 중복 audit metadata의 보존 후 정리 범위다. broad Dropbox/home/tmp 삭제 허용을 추가한 것이 아니다. 따라서 이번 변경은 storage gate뿐 아니라 이 좁은 auxiliary allowlist도 포함한다.

## 실제 실행에 남은 조건

Actual C10 publication, original full restore, exact-final-HEAD CI, SSD closure 생성은 root 실행 영수증으로 확인해야 한다. 이후 generic cleanup에는 새로운 단일 archive의 독립 전체 복원 검증과 그 이후의 canonical portable M46 실행이 여전히 필요하다. 현재 USB 오류는 이 문서나 새 closure의 성공 조건으로 소급해서 지워지지 않는다.
