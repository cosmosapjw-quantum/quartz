# Origin156 curated-data M46 entry

`consolidation_runtime156.py`는 기존 `export_deployment()`를 호출하지 않는다. 배포 manifest·M46 model/fit, fixed RESULTS의 기록된 reconciliation, 작은 `R.guard()` closure를 검증하고 원래 `R.Native` 및 `R.L.check_inference`로46개의 calibration-root query를 실행한다. 모델별 `cpu_fresh156`, model-only binding, gate 없음,4logical iterations, physical cap128을 고정한다. 새 fit/game/strength evidence/harness credit은0이다.

## 입력과 두 번의 명시적 호출

모든 경로와 pin은 root가 실제 final C10에서 고정한다. 아래 command는 형식 예시이며 실행하지 않았다. `--output`은 repo/data와 서로 포함관계가 없는 **새 directory**여야 하며 부모 directory는 이미 존재해야 한다.

```text
<pinned-python> -B consolidation_runtime156.py --prepare \
  --repo <final156-checkout> --data <current156-RUN-or-curated-data> \
  --repo-head <exact-final-40hex-HEAD> \
  --deployment-manifest-sha256 <exact-original-64hex-manifest-SHA> \
  --output <new-mainOPS-prepare-directory>
```

첫 호출은 `RETENTION_RUNTIME156.json`과 `SUMMARY156.json`을 만든다. 연구 module import나 native query는 실행하지 않는다. Retention manifest는 source/data의 **relative path, SHA, bytes, mode**만 목록화하므로 다른 repo/data 경로로 복원해도 동일하다. 원래 deployment/result/fit JSON 안의 절대 provenance 경로는 기록으로만 취급하며 열지 않는다. 원래 export manifest SHA는 기존 receipt에 `9222320132066ceb060b364485b6b8a9b1ec711883bf46a601b4b86a67f99ccc`로 기록돼 있지만 실행자는 실제 final authority와 대조해 전달해야 한다.

```text
<pinned-python> -B consolidation_runtime156.py \
  --repo <primary-or-restored-sparse-checkout> --data <curated-data> \
  --repo-head <same-exact-final-HEAD> \
  --deployment-manifest-sha256 <same-original-manifest-SHA> \
  --retention-manifest <prepared-RETENTION_RUNTIME156.json> \
  --retention-sha256 <actual-prepared-file-SHA> \
  --output <new-mainOPS-probe-directory>
```

두 번째 호출은 동일 file closure를 다시 계산해 sealed manifest와 대조한다. 원본 `common156`의 경로만 메모리에서 먼저 rebind한 뒤 `research156`을 import한다. 원래 RUN basename은 요구하지 않는다. `R.guard()`는 그대로 실행하고, native/math source를 수정하지 않는다. Torch 버전은 원래 M fit records의 값과 같아야 한다. `python -O`는 거부한다.

46 query 전부와 최종 source/input stat 확인이 성공할 때만 summary `status=implementation_verified`다. Probe 로그·개별 JSON, native lifetime·PID/exit, 새 interpreter/package versions를 output에 기록한다. 중간 실패는 receipt를 남기고 종료하며 자동 retry하지 않는다. Raw timing은 실제 probe 관측으로만 기록하고 성능 비교에 사용하지 않는다.

## Sparse repo / curated data 생성 recipe

1. Original final HEAD와 필요한 history/anchor를 담은 self-contained Git bundle에서 repository를 복원한다. 새 repo의 HEAD를 정확히 같은 commit으로 둔다. Git object store가 있는 repo여야 한다. source files만 모아 둔 `.git` 없는 directory는 이 entry의 입력이 아니다.
2. `RETENTION_RUNTIME156.json.files`에서 `scope=repo`인 **정확한 경로 집합**을 sparse checkout에 materialize한다. 각 파일의 bytes/mode를 유지한다. 이 목록은152 helper, PLAN154 lane registry,156 frozen sources/contracts/PLAN/RELEASE/RESULTS, original deployment manifest/launcher와46model+46fit, manifest가 가리키는 모든 game rule source다. 임의로 `docs/` 전체나 모든 historical RUN을 복사할 필요는 없다.
3. `scope=data`인 경로만 새 curated-data root 아래에 같은 상대경로로 복사한다. 목록은 binary, GATE/TRACE/BLIND/ACQUISITIONS, PANEL156, CALIBRATION156, frozen155 F23와 epoch D23이다. model/teacher/gradient/acceptance의 원래 student RUN directory는 요구하지 않는다. 복사 시 symlink가 아니라 regular bytes와 mode를 유지한다.
4. 같은 pinned runner와 retention manifest를 보존한다. 새 data directory 이름은 자유롭다. 예전 repository/RUN 경로를 alias로 되살리지 않아도 된다. Required source와 game rules는 Git HEAD blob까지 검사한다.
5. fresh output으로 두 번째 호출을 실행한다. 실패 시 입력을 덮어써 원인을 감추지 않고 output을 보존한다. root가 실제46 probe exit0/summary/file hashes를 확인한 뒤 원래 raw 기록의 퇴역을 진행한다.

이 entry는 연구 전체의 보존 목록이 아니다. 157용5개 panel, full mutation registry/payload library, source history/dirty overlays,8개 external route의 assets와 runtime, historical P/Q8 capsule은 `consolidation_dependency156.md`의 별도 보존 목록이다. Runner manifest의 `separate_research_inputs`에는 P/Q8 좌표만 기록하며 이를 필수 실행 입력이나 완료된 복사로 세지 않는다.

## 환경 및 검증 범위

Current156은 실제 `quartz_p2_env_20261201`과 base CPython3.12.13을 사용한다. 이 환경은 과거 cache로 삭제하지 않는다. 최소 archive에는 해당 working runtime 또는 검증된 복원 가능한 dependency set이 있어야 한다. 이 runner는 site-packages 전체의 보존을 대신하는 package archiver가 아니다.

로컬 focused tests는 synthetic Git/data files를 사용한다. 그중 실제 frozen common/research152/156 소스를 import해 원래 `R.guard()`가 arbitrary curated-data basename에서 작동하는 것을 확인한다. 두 protocol spy tests는 query 계약과 실패 보존을 검증하며 실제 native/NN arithmetic 실험이 아니다. 원격 M46 real probes와 최종 compact archive restore는 root의 후속 실행으로 남아 있다.
