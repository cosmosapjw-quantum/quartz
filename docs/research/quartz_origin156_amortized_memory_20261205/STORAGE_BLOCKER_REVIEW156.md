# C05 mirror 대기 중 checkpoint 경계 검토

**권고: 과학 작업과 별도 로컬 archive를 계속하되, C05 mirror가 완료될 때까지 live HEAD·원격 branch·HOT·STATE와 pinned 코드를 유지한다. 이후 원래 adapter로 C06→C10을 직렬 처리한다. 기존 adapter에는 이전 외장 mirror를 건너뛰는 local-only HOT checkpoint 경로가 없다.**

## 근거와 관측 범위

Root가 전달한 상태는 C05 Git 게시와 HOT 전체 검증 완료, 외장 ledger C04, PID1343511의 CAS `.partial`에 대한 `fsync` 장기 대기, 느린 disk-write 진행이다. C06 readiness와10,184개 member/source hash를 검증한 별도 local archive는 이미 있고 C07 teacher/student 실행은 진행 중이라고 전달받았다. 이 검토는 이 상태를 원격에서 다시 조회하지 않았다. 로컬 `storage_agent` 소스만 읽었으며 실행·상태·NAS 변경은 하지 않았다.

검토한 `hot_backup156.py` SHA-256은 `78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac`이다. 코드에 고정된 `common156.py` 예상 SHA는 `0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e`이며, 이번 검토에서 원격 common 파일을 재해시한 것은 아니다.

## 새 HOT checkpoint가 막히는 정확한 이유

1. `checkpoint()`는 `load_state()` 뒤에 `last_external_stage == predecessor`와 **HOT publication == STATE publication == EXTERNAL publication**을 요구한다. C06의 predecessor는 C05다. 따라서 현재 STATE가 C04이고 HOT만 C05인 상태에서는 C06 local checkpoint도 거부한다. `load_state()` 자체가 외장 directory identity를 조회하므로 이 호출은 완전히 로컬인 점검도 아니다.〔`hot_backup156.py`, `load_state()`, `checkpoint()`474–479〕
2. `mirror('C05')`는 처음에 C05 HOT package를 확정하고, **복사 후 다시** `verify_remote(C05)`를 호출한다. 이 함수는 branch 이름, live HEAD, `HEAD^{tree}`, BASE ancestry, origin의 정확한 branch ref를 검사한다. 현재 writer가 CAS 복사 중이라면 후반 검사는 아직 남아 있다. 이때 C06으로 commit하거나 해당 branch를 push하면 C05 mirror의 후반 검사가 실패한다. Uncommitted 작업 파일은 `HEAD^{tree}` 자체를 바꾸지는 않는다.〔`mirror()`394–405,437–445; `verify_remote()`237–244〕
3. 외장 publication은 모든 material/authority 검증 뒤 마지막에 확장된다. 이어 mirror 완료 receipt를 외장에 복사한 **후에야** `STATE156.json`을 C05로 쓴다. 외장 publication만 C05가 되었거나 특정 CAS 파일의 쓰기가 끝났다는 관측으로 다음 checkpoint를 시작할 수 없다.〔`mirror()`445–466〕
4. 직접 frozen common을 호출하거나 publication/STATE를 손으로 전진시키는 방법은 이 계약의 우회다. HOT에 C06까지 쌓으면 재시도는 `HOT latest stage` 또는 정확히 한 단계인 `publication_extension()`에서도 실패한다. 실행 중 mirror는 앞에서 캡처한 package와 뒤에서 새로 스캔하는 HOT metadata를 함께 사용하므로 HOT를 동시에 갱신하는 경로도 지원하지 않는다.〔`publication_extension()`365–369; `mirror()`398–401,429–440〕

## 기다리는 동안 가능한 작업

| 작업 | 데이터/adapter 관점의 조건 |
|---|---|
| 이미 승인되고 동결된 teacher·student·게임 실행 | 새 RUN 산출물에 쓰되, 실행 입력과 pinned source를 바꾸지 않고 live HEAD/branch를 유지한다. 현재 `mirror()`는 RUN을 다시 스캔하지 않는다. |
| 완료 결과의 분석·mutation 보고서 작성 | 기존 frozen 실험 정의를 바꾸지 않고 별도 산출물 또는 uncommitted 문서로 보존한다. 단계 commit/publication 완료로 표시하지 않는다. |
| 별도 로컬 archive와 full member/source hash 검증 | HOT/adapter OPS와 겹치지 않는 경로에서 수행하고 원본을 보존한다. 이것은 보충 보호이며 외장 stage publication을 대신하지 않는다. |
| C06 이후 checkpoint 또는 추가 mirror writer | 기존 writer가 끝나고 이전 단계의 STATE·원장 일치가 확인될 때까지 대기한다. |
| 중복 삭제·HOT/OPS 정리 | C10 외장 mirror 완료와 강한 external full-restore receipt 이후의 기존 cleanup 경로까지 보류한다. |

과학 실행을 계속할 수 있다는 판단은 **파일 의존성과 adapter 일관성**에 관한 것이다. 동시에 진행된 외장 I/O가 timing 실험에 완전히 중립이라는 주장은 아니다. 실제 겹친 실행 구간을 provenance에 남기고, 측정의 동시 실행 조건을 결과 해석에 보존해야 한다. 백업 writer를 이유로 새 실험 정의나 resource 조건을 소급 변경하지 않는다.

## 최소 변경 진행 순서

1. 현재 writer와 pinned `hot_backup156.py`·`common156.py`를 그대로 둔다. live C05 HEAD/ref와 HOT package를 전진시키지 않는다. 실제 과학 작업을 마치고 새 산출물은 별도 로컬 archive로 검증·보호한다.
2. writer가 성공하면 `mirror_complete`만이 아니라 C05 mirror receipt, STATE의 C05, HOT/external/STATE publication 일치를 확인한다. **C05 checkpoint를 재실행하지 않는다.**
3. 다음 checkpoint 직전 RUN/보고서 writer를 quiescent하게 만든다. `preseed_run()`과 frozen checkpoint는 RUN을 순회·해시하므로 이 구간의 동시 변경은 허용되지 않는다. 정상 stage 경로로 C06을 한 번 수행하고, 자동 mirror 완료까지 기다린 뒤 C07→C10을 같은 방식으로 이어간다.
4. 실제 readiness·실험 실행 시각과 지연된 게시 시각을 분리해서 기록한다. 나중 checkpoint의 manifest는 그때의 RUN bytes를 담는다. C06 readiness가 앞서 충족되었다는 근거는 이미 검증된 archive와 원본 receipt로 보존하며, 늦은 게시를 앞선 외장 게시처럼 소급 기술하지 않는다.
5. C10에서 external full restore와 native/external probe를 실제로 마친 뒤 원래 cleanup을 수행한다. 현재 archive/HOT는 그 전에 삭제할 중복으로 취급하지 않는다.

## mirror가 오류로 종료되거나 계속 느릴 경우

현재 offset24,940,520은 완료·내구성·readback 검증을 증명하지 않는다. `copy_verified()`는 `flush/fsync` 뒤에도 source 안정성, 복사 SHA, 독립 readback SHA와 rename을 수행한다. 느린 진행만으로 실패나 종료 시각을 판정할 수 없다.〔`copy_verified()`116–139〕

writer가 **종료된 뒤** 재개가 필요하면 먼저 정확한 실패 지점과 남은 `.partial`을 보존한다. 기존 `mirror C05`는 STATE가 이전 단계이며 외장 ledger가 previous/new인 receipt 실패를 처리하지만, 끊긴 CAS `.partial`은 `open('xb')`와 충돌하므로 무조건 재실행하면 되는 범용 byte-resume 기능은 아니다. 진행 중인 writer 옆에 두 번째 mirror를 시작하거나 partial을 자동 제거하지 않는다.〔`copy_verified()`124–129; `mirror()`403–404,463–465; 기존 receipt-failure 재개 시험〕

실험 종료 뒤에도 외장이 가용하지 않다면, 검증된 C05 HOT와 이후 로컬 archive를 보존하고 **외장 게시 미완료**를 정확히 보고하는 것이 현재 계약에서 가능한 경계다. 새 async adapter나 source-pin 변경은 지금 필요한 조치가 아니다. 실제로 기존 경로를 완료할 수 없는 장애가 확정되었을 때만, writer quiescence와 원본 보존 이후 별도 상태 전환 설계를 검토할 사안이다.
