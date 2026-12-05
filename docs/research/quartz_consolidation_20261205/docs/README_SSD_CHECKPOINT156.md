# Origin156 SSD checkpoint continuation

이 실행기는 USB/UAS 오류와 중단된 V3 시도의 실제 증거를 보존한 뒤, 기존 HOT 디렉터리를 명시적인 SSD checkpoint backend로 사용한다. 기존 `hot_backup156.py`, `common156.py`, `stage156.py`, 과학 결과와 원래 C07–C10 정의·C10 callback의 파일 바이트는 바꾸지 않는다.

## 실행

Root가 다음 위치에 소스를 배치하고 정확한 SHA를 검증한 후 한 번 실행한다.

```sh
/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python -B -u \
  /home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205/docs/research/quartz_origin156_amortized_memory_20261205/ssd_checkpoint156.py \
  --execute --quiescent
```

소스 SHA256은 `a7c7181a8ec7e9bbaa0697a3d5a6ab484e625d24443b5b4df1c7548a8b25e603`다. 다른 경로나 stage 재시작 인수는 받지 않는다. `python -B`와 assertions가 켜져 있어야 한다. 이 문서 작성 시점의 검증은 로컬 fixture와 source review이며 실제 배포·연구 단계 실행·복원 완료는 별도 root receipt가 기준이다.

## 유지하는 계약

시작점은 exact C06 HEAD `3efec7673ddd1237363584f4b7b2a3d3f72d61bd`, tree `d2b26e6b83a63fa65179042ff8e1c769a5d4472c`, manifest `c2bf7591c85f96f86845d16548589c77b4b43c59ee1b153b0563d568f7a233cc`다. C06 후보를 다시 등록하거나 checkpoint를 다시 만들지 않는다. 실제 stop/dispatch/plan/legacy STATE identity와 소스 pins를 확인한 뒤, 동기화와 전체 HOT CAS 검증을 통해 기존 C06 copy를 승격한다.

이후 `stage156.stage`의 원 C07–C10 후보 정의·lineage·상태·C10 callback을 사용한다. C단계가 동적으로 가져오는 `H.checkpoint`만 현재 프로세스에서 명시적인 SSD adapter로 교체한다. adapter는 다음 순서로 작동한다.

1. 정확한 이전 stage와 후보 admission 수, 소스 identity, legacy STATE 불변, 다른 Quartz stage/storage writer 부재를 확인한다.
2. 원 `H.preseed_run()`으로 현재 RUN digest를 HOT에 먼저 공급한다.
3. 별도로 import한 원 `common156.checkpoint`의 `BACKUP=HOT`을 사용한다. 원 drift·theory/design freeze·보호된 코드·부모 repo·Git commit/push·누적 CAS 검사와 이전 delta bundle 정리가 그대로 실행된다.
4. HOT device에 checked `syncfs`, directory fsync를 수행하고 `H.package(HOT, full_cas=True)`와 원 `H.verify_remote`를 실행한다.
5. 실제 성공한 stage만 새 SSD state에 기록한다.

기존 `H.load_state`, `H.mirror`, 외장 정리 함수는 호출하지 않는다. 기존 HOTOPS의 `STATE156.json`은 exact SHA로 읽고 매 단계 재확인하며 수정하지 않는다. 현재 RUN이 동결되어 있고 preseed와 checkpoint 사이에 다른 writer가 없다는 전제가 원 common의 외장 inherited-object fallback을 피하게 한다.

## 보존 위치와 공개 범위

- 공개 D: `ssd_checkpoint156.py`, 간결한 `SSD_STORAGE_POLICY156.json`만 새로 기록한다. 원문 커널 로그·process forensic 내용은 포함하지 않는다.
- 비공개 RUN: `verification156/storage_ssd_recovery/`에 stop/IO/failed dispatch/log, 이전 state snapshot, V3 audit 및 inherited plan, driver source의 exact bytes를 복사한다.
- 비공개 mainOPS: `ssd_recovery156/`에 `STARTED156.json`, `STATE-C06.json`–`STATE-C10.json`, stage 로그와 dispatch, 최종 receipt를 기록한다. 기존 실패 로그나 dispatch는 덮어쓰지 않는다.

정책은 `usb_copy_complete=false`, `independent_physical_device=false`, `same_device_failure_domain=true`를 명시한다. HOT copy는 원본과 다른 regular inode와 검증된 바이트를 갖지만 같은 SSD의 장애 영역을 공유한다. 외장 복사 성공으로 표시하지 않는다. 기존 finalizer의 외장 mirror/cleanup 표현은 새 storage policy와 후속 SSD operational closure가 저장 정책에 한해 명시적으로 대체한다.

## 완료 및 실패

성공 출력은 mainOPS의 `ssd_recovery156/SSD_PUBLICATION_COMPLETE156.json`이다. Schema는 `origin156_ssd_publication_complete/v1`, status는 `twenty_stages_published_ssd_full_restore_pending`이다. Exact C10 head/tree, 20 stages/drift, source pins, policy SHA, legacy STATE 불변을 포함한다. 이 상태는 복원 완료를 뜻하지 않는다.

그 다음 root가 SHA `afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0`인 원 full `restore156.py`를 `C10 --backup-dir HOT`으로 실행한다. 같은 원 source로 전체 historical CAS, code/data, actual native와 external-engine restore probe를 확인하고, 실제 `READBACK-C10.json`을 새 SSD closure가 검증해야 한다.

실패하면 이후 stage를 실행하지 않는다. `FAILURE156.json`은 실제 STAGES 및 HOT publication prefix를 읽어 저장하므로, 커밋이 이미 진행된 뒤 barrier나 readback이 실패한 경우도 숨기지 않는다. 실패 도중 생성된 EPOCH/RAW/POLICY 또는 stage prefix 때문에 같은 driver의 자동 재실행은 차단된다. 재시도는 실제 남은 상태를 진단한 별도 명시적 작업이어야 한다.

## 검증 범위

최종 소스와 테스트의 `py_compile`이 성공했다. 7개 focused local fixture는 preseed→원 checkpoint→barrier→full readback 순서, 원 legacy 함수 호출 금지, 커밋 뒤 syncfs 실패, full CAS 검증 실패, stage skip, 실패한 USB receipt 오표기, exclusive 증거 복사 및 실패 이후 다음 admission 중지를 확인했다. 실제 CAS/Git/network, 실제 native query 또는 연구 fit/game은 이 fixture에서 실행하지 않았다. C10 callback과 원 drift/guard 연결은 pinned source 대조로 확인했다.
