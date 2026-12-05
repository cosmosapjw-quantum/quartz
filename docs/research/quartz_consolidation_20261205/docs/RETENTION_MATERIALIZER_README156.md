# Active data materializer와157 dependency index

`materialize_retention156.py`와 고정된 sibling `consolidation_runtime156.py`를 함께 둔다. 이 helper는 **새 active data와 index만** 만든다. Archive 생성·삭제·Git mutation·native query·training·game·harness credit은 실행하지 않는다. 원래 C10 closure 이후, source writers가 quiescent일 때 root가 한 번 실행한다.

```text
<pinned-python> -B materialize_retention156.py --execute --quiescent \
  --repo <maintenance-checkout> --data <original156-data> \
  --repo-head <exact-maintenance-HEAD> \
  --deployment-manifest-sha256 <original-M46-manifest-SHA> \
  --runtime-retention <prepared-RETENTION_RUNTIME156.json> \
  --runtime-retention-sha256 <its-exact-SHA> \
  --c10-manifest <original-MANIFEST-C10.json> --c10-sha256 <its-exact-SHA> \
  --output <fresh-output-directory>
```

`--output`의 부모는 존재해야 하며 output은 repo/data와 서로 포함관계가 없어야 한다. 이미 존재하면 거부한다. 원래 C10 HEAD는 maintenance HEAD의 ancestor여야 하고, 요구하는 옛 source/data bytes는 C10 이후 바뀌지 않아야 한다. C06 summary는 설계 참고용일 뿐 실제 입력으로 허용하지 않는다.

## 생성물

| 생성물 | 의미 |
| --- | --- |
| `data/` | M runner의 작은 guard closure, frozen155 F/D46, 원 P/Q8 진단과 initial4/teacher2, G/T/B fit/gradient3, external35/runtime manifest, final mutation input snapshot |
| `RETENTION_RUNTIME156.json` | OPS prepare manifest의 원본 bytes를 독립 복사한 파일. SHA가 같으며 future runtime CLI는 이 파일을 사용한다. |
| `EXCLUSION157.json` | PANEL152–156에서 원래 L152가 만든 full/feature/semantic bytes의 base64. 원래 root SHA와 대조하고 −0.0/None을 보존한다. Lane별 reference를 사용해야 하며 cross-game 전역 exclusion으로 바꾸지 않는다. 원본 panel은 active 또는 archive-only 목록에 남긴다. |
| `COPY_PLAN156.json` | 복사 전의 immutable 선택 목록. 이 파일만 있다고 copy/archive 완료가 아니다. |
| `NEXT157_DEPENDENCY_INDEX.json` | active copy의 full SHA/size/mode readback, 원 `R.guard` import, external configured_protocols의35경로 검증 후에만 생성한다. 실제 engine decisions는0이다. |
| `STARTED.json`, `SUMMARY156.json` | PID·source/authority identity·copied count·failure traceback. 실패 prefix와 receipt는 삭제하지 않는다. |

M46 모델·fit은 original `D/deployment156`의 Git files로 유지한다. 새 `data/`에 다시 복사하지 않는다. 모든 source code·native build source/history는 pinned Git bundle에 보존해야 하며 `repo_dependencies`는 runtime/import/catalog에 필요한 subset 목록이다.

8개 진단은 `{go9_cn,gomoku15_renju} × {1565101,1565103} × {P,Q}`다. 각 원 gradient directory의 **C10에 존재하는 모든 파일**, original fit/model/init/teacher link를 보존한다. 성공한 `candidate_step_XX.bin`은 원 producer가 round-trip 뒤 unlink했으므로 일반적으로 존재하지 않는다. Candidate SHA/acceptance receipts를 보존하고 없던 bytes를 만들어 원본이라 부르지 않는다.

## 원본 source pointer의 명시적 해석

Catalog의 `/docs/research/...` source reference는 현재 repo의 동일 relative path로만 바꾸어 읽고 원 SHA/bytes를 확인한다. 원래 절대 경로는 열지 않는다. Registry는 parent155의 `RESURRECTION155.json`, payload library는 historical153의 `RESURRECTION153.json`이다. 실제791 payload의 canonical identity도 검사한다.

유일한 data exception은 finalizer가 만든 `current_harness_snapshot`의 정확한 경로 `verification156/mutation/MATHHARNESS_FINAL_INPUT156.json`이다. 이 source ref만 C10 data manifest의 SHA/bytes/mode와 대조해 active에 보존한다. 다른 임의 RUN/absolute source pointer는 자동 fallback 없이 blocker로 보고한다.

## Archive builder 인터페이스

Index schema는 `origin157_dependency_selection/v1`, 최종 성공 status는 `active_bytes_and_import_closure_verified_no_scientific_trials`다.

- `active_data`: `scope=data`, relative `path`, `sha256`, `bytes`, `mode`, `roles`. 실제 source는 index의 `active_data_root` 또는 복원한 data root다.
- `repo_dependencies`: 같은 file identity와 `scope=repo`. maintenance HEAD에 tracked이고 원 C10 이후 bytes가 동일하다.
- `archive_only_data`: 원 source-data의 relative path/SHA/bytes/mode 목록. Cost/binding structured JSON, game/teacher JSON,368fit records, acceptance/receipt, parent panel/provenance, 기존 deployment JSON receipts를 담는다. 이 목록만 생성했고 해당 bytes 전체를 다시 읽거나 active에 materialize하지 않았다. **Archive builder가 원 source-data에서 full hash하면서 직접 저장해야 한다.**
- `exclusion_projection`: SHA/bytes와 `relative_to_dependency_index=EXCLUSION157.json`. 원 절대 path는 당시 provenance이며 future157에서는 index 옆 relative path로 읽는다.
- `runtime_retention`: index 옆 `RETENTION_RUNTIME156.json`의 exact SHA/bytes/mode. Original OPS prepare 경로는 provenance만 남기고 future CLI가 열지 않는다. `deployment_manifest_sha256`와 repo-relative path도 index에 직접 들어 있다.
- `original_C10`와 `maintenance_repository`: 원 checkpoint와 새 helper branch identity를 구분한다. 새 subset archive를 원래 full C10 backup이라고 선언하지 않는다.

`.jsonl`, `.stderr`, 반복 logs 및 선택8 이외 student gradient npz는 archive-only 목록에 넣지 않는다. 이 목록은 deletion authorization이 아니다. 단일 archive·fresh restore·실제 M46 runtime probes가 완료된 뒤 root/native cleanup gate가 별도로 적용된다. 전체368 original gradient numerical audit는 삭제 후 다시 수행할 수 없다.

## 실제 실행과 로컬 검증의 구분

Local fixtures는 독립 copy/readback/mode, EEXIST/nooverwrite, 변경 source 및 실패 prefix 보존, C10 ancestor/maintenance branch, exact key bytes(−0.0·None), data snapshot allowlist, catalog canonical payload, external35 closure, P/Q8 link를 검증한다. 실제 C10 source files, full current catalog, engine/runtime import와 M46 native probes는 아직 이 worker가 실행하지 않았다. Root의 실제 materialization과 후속 probes에서 최종 확인해야 한다.
