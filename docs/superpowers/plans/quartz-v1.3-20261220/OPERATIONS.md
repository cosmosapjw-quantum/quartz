# 실행·재개·승인 계약

## 물리적 분리와 초기 확인

기준 worktree는 `$HOME/quantum/research/quartz_v12_convergence_20261215`이다. sibling `quartz_v12_convergence_evidence_20261215`의 evidence와 `quartz_v12_convergence_20261215_run`의 원자료는 읽기 전용이다. 원본은 sparse checkout일 수 있다. `git ls-tree` 및 `git show COMMIT:path`로 파일 유무를 확인하고, 새 worktree 안에서만 필요한 경로를 materialize한다. 누락된 Git 객체·부분 bundle 부모·별도 arrays와 models·최신 journal을 복구 목록에 명시한다.

- 신규 연구 경로 `$HOME/quantum/research/quartz_v13_20261220`, 실행 경로는 같은 위치에 `_run`을 붙인다. 연구 브랜치는 `research/quartz-v1.3-20261220`, 증거는 `evidence/quartz-v1.3-20261220`의 `runs/v13/`다. 두 브랜치 모두 새로 만들 때는 검증한 plan에서 시작한다. 각 브랜치에 해당 파일만 올린다. 동일 경로·브랜치가 이미 있으면 상태와 원격 이력부터 조사한다.
- 작업 전 `AGENTS.md`, `.agents/skills.json`과 프로젝트의 Foundry·성능·과학 검증 지침, 로컬 이론·코딩 하네스를 확인한다. 로컬 venv 재사용 시 패키지 해석 경로가 v1.2로 새지 않는지 `quartz.__file__`로 확인한다. 공유 venv 수정 금지. 전용 환경에서 lockfile과 현재 도구 버전을 남긴다.
- Ryzen 5900X, 64 GB, RTX 3070 8 GiB는 예상 환경이다. 실제 `nvidia-smi`, CUDA/PyTorch, CPU governor·affinity, 디스크와 기존 작업을 확인한다. CTXC의 실제 help·상태와 이전 `scripts/gpu_ticket.py`로 GPU lease를 확인하고 소유한 lease만 해제한다. 이전 절대 경로·다른 사용자의 watcher를 덮어쓰지 않는다. 저부하 확증과 훈련은 직렬화한다. CPU 계산, 복구, 문헌 검토는 독립이면 병행하되 확증 시간 창에 부하를 더하지 않는다.
- 단계별 ETA는 파일럿에서 초/블록·초/fit·압축 bytes·출력 증가율과 실패 복구 여유로 계산해 갱신한다. 명시적 외부 예산이 없으므로 유료 계산 자원은 사용하지 않는다. 장기 실행은 session·PID와 시작시각·로그·복구 지점·남은 표본·resume 명령을 기록한다. 기존 프로세스가 살아 있으면 중복 기동하지 않는다. 실행 중 상태만으로 노드를 완료하지 않는다.

## 한 노드의 트랜잭션

1. 원격 evidence의 마지막 승인된 journal tip 및 백업과 로컬을 대조한다. 계획 폴더와 원 규격의 SHA를 잠근다. 부모 결과와 실제 실행에 소비할 소스·데이터가 같은지 확인한다. 노드별 시도 번호는 재사용하지 않는 양의 정수다. 노드별 저장은 `$RUN/attempt-N/ID/`로 한다. 확증 번호 k, 실행 attempt N, 연구 회차를 서로 구별한다.
2. 원인 가설과 실패 재현 → 독립 반례/최소 시험 → 도출 또는 구현 → 해당 시험과 전체 영향 범위 검사 → 원자료 독립 재분석 → 변경·실패 원인과 결정 기록을 한다. 각 노드에 `drift.md`, `commands.jsonl`, `audit.json`, DAG 지정 산출물, 첨부 원자료 및 SHA-256 목록을 둔다. 명령 로그에는 cwd 별칭·실행 인자·입력·버전·시드·시각·종료코드·실행 시간·stderr 위치·출력 해시를 둔다. 인증정보·환경변수 덤프는 제외한다.
3. 유효한 부정 결과는 과학적 REJECTED와 노드 수행 완료를 병기할 수 있다. 필수 판정 실패는 FAILED, 식별 불가·실행 불가·검정력 부족은 HOLD다. 필수 연구 중 선택 주장의 검정력만 부족하면 실제 비교를 남겨 선택 주장은 UNRESOLVED로 둔다. 필수 게이트나 필수 실험을 건너뛰지 않는다. 문제 우선순위 P0는 잘못된 수·오염·무결성·증거 조작·배포 불가, P1은 필수 기준·재현·추적·호환성 실패다. THESIS의 명제 번호와 구별한다.
4. 각 노드 시도마다 변경한 연구 코드만 commit하고, 별도 증거 브랜치에는 공개 가능한 결과·실패·재현 스크립트·상대 경로·manifest를 commit한다. 각각 fast-forward push 후 `git ls-remote`로 재확인한다. 코드 변경이 없으면 기존 연구 SHA를 그대로 참조하고 새 증거 커밋을 만든다. 고정 후에는 RC를 바꾸지 않는다. 대형 원자료·모델·원생 DB·민감한 경로는 Git과 Actions artifact에 쌓지 않는다.
5. 노드까지 닫힌 원자료·소스·증거 커밋과 의존 파일의 검증 가능한 snapshot을 만든다. 전용 Debian 백업 위치를 우선 사용한다. 연결이 안 되면 프로젝트 외장 경로에 먼저 안전하게 저장하고 동기화 상태를 표시한다. 용량·권한·실제 마운트와 기존 백업 체계를 확인한다. `--delete`·덮어쓰기·공유 백업 정리 금지. 추가분 전송 시 부모와 전체 복원 순서를 기록한다. SQLite는 일관된 backup API나 검증한 정지 시점 snapshot으로 보존한다. 독립 위치에서 SHA 전수 대조, 변경 항목 복원, Git bundle prerequisites·읽기 시험을 수행한다.
6. **순환 해시 방지** 증거 본문 커밋과 백업 manifest를 먼저 확인한다. 이를 참조하는 한 줄을 journal에 append하고 별도 증거 커밋으로 push한다. 새 원격 tip과 마지막 journal 자체를 백업에 추가해 다시 읽고 ACK를 외부에 기록한다. 자신을 포함한 커밋 SHA를 요구하지 않는다. 네트워크 실패 시 미확인 상태를 남기고 원격 ref와 파일을 다시 확인해 누락 단계만 재개한다. journal까지 반영된 ACK가 있어야 다음 노드에서 유효한 완료로 사용한다.
7. 정리는 동일 프로젝트에서 자동 생성한 임시 사본으로 한정한다. 크기·SHA·역할이 같고 복구 검사에 성공했으며 보존본·부모 사슬·서로 다른 매체의 복제 수가 줄지 않을 때만 이전 중복 임시본을 제거한다. 삭제 전후 목록을 남긴다. 실패 데이터·유일본·이전 정식 배포·사용자 작업·출처가 불분명한 파일은 보존한다.

## 재개 검사기와 원인별 재시도

`check_plan.py`는 읽기 전용이다. `DAG.json` 고정 해시와 표·선행 관계·원 규격을 검사하고, 실행 시 다음 형식의 `journal.jsonl`에서 재개 가능 노드를 계산한다. 디렉터리별 실제 검증기·원격·backup ACK 확인은 C02에서 별도로 구현한다. 재개 시 외부 ACK를 이용해 기존 실행 루트와 journal을 복구하고 전체 스냅샷의 digest를 확인한다. 원격이나 필수 백업이 불완전하면 그 단계부터 복구한다. N00부터 C02까지도 직접 같은 계약을 이행한다.

| 필드 | 의미 |
|---|---|
| node, state, attempt | 노드 ID, DONE/FAILED/HOLD, 양의 정수. 같은 쌍 재사용 금지 |
| dag_sha256, prev | 고정 DAG SHA-256, 직전 이벤트의 LF 제외 UTF-8 원본 SHA-256. 최초 prev는 0을 64번 쓴다. JSON 한 줄마다 LF 필수 |
| parents | 직전 유효한 직접 부모 ID → 그 DONE 이벤트 SHA-256 객체. 부모 없으면 빈 객체 |
| source, evidence, backup_manifest | 소스와 증거 본문의 40자리 Git commit, 독립 snapshot manifest 64자리 SHA-256. 모두 소문자 hex |
| files | 노드 폴더 기준 ASCII 안전 상대경로 → SHA-256. 공통 3개 파일 및 DONE 시 지정 결과 포함. 대형 외부 파일은 별도 검증 대상 manifest에 전수 등록 |
| rc_sha256 | F01과 이후 DONE에는 봉인된 `freeze.json`의 SHA-256을 쓴다. source는 F01의 동일 커밋이다 |
| INVALIDATE | node, state, dag_sha256, prev, reason만으로 원인 노드 및 모든 후손의 무효화 이벤트를 만든다. 이전 줄을 수정하지 않는다 |

`--run`에는 외부에서 확인한 `--tip`을 함께 넘긴다. 검사는 파일의 비어 있지 않음과 해시, 의존 관계, RC 연결만 확인한다. 서명·Git 원격·원장 최신성·자료의 과학적 의미는 판정하지 않는다. 무효화 전 자료도 보존해야 한다. `--changed`는 영향 범위 예측만 하며 journal을 바꾸지 않는다.

~~~bash
D=docs/superpowers/plans/quartz-v1.3-20261220
SPEC=docs/production/PRODUCTION_GATES_SPEC.json
./venv/bin/python -B "$D/check_plan.py" --spec "$SPEC" --run "$RUN" --tip "$VERIFIED_EVENT_SHA256"
./venv/bin/python -B "$D/check_plan.py" --spec "$SPEC" --changed D02 M02
~~~

| 문제를 발견한 상황 | 원인까지 복귀하고 다시 확인할 항목 |
|---|---|
| 주장·가정·자료 분할·부하 정의 변경 | R01/R03/R08부터 새 회차. 새 통계 배정과 미노출 확증셋. 별도의 조건은 원 계획의 미달을 덮지 않는다. |
| 시간축 또는 분모 오류 | C03/C04부터 원시 로그 회귀. 측정 탓이면 재수집. 늦은 표본 삭제 금지. |
| IPC 오염·지연 | D01/D02에서 필요 구간을 고치고 D03에서 반복. 단순 timeout으로 성공 처리 금지. |
| 비용 모델·보상·관측 실패 | M01/M02/M03부터 철회 재생 및 대조. 단순 경로로 되돌려도 실측과 직접 대국을 한다. |
| 게임 규칙·호환성·강도 실패 | C05/C07 또는 M03/M04 중 최초 원인을 수정한다. 게임 코드의 우회 변경은 금지한다. |
| 누수·학습 악화 | L01의 분할과 L02의 제거 실험, 생성기 원인이라면 M03도 검사한다. 탐색 표본으로 수정 후 독립 새 패널을 쓴다. |
| 코드·모델·툴체인·RC 식별 변경 | 최초 원인 노드와 F01 이후를 모두 무효화한다. RC 재봉인 후 전 검사와 새로운 확증을 수행한다. |
| 원격 일부 성공·다운로드 오류 | 원격 실체와 동일 SHA를 확인하고 미완 단계만 처리한다. 공개 파일 결함 시 배포 실패 및 복구 공지 절차로 전환한다. |

기존 노드 재실행도 그 후손을 무효화한다. 표의 최초 원인과 DAG의 기본 복귀가 다르면 실제 원인을 우선한다. 잘못된 입력을 공유하는 형제 분기도 추가 무효화한다. 오직 인프라 중단이고 결과를 보지 않았으며 사전 등록한 재개 규칙과 바이트가 맞을 때만 같은 실험을 이어간다. 시도를 폐기하면 k를 재사용하지 않는다. 원본 확증 자료를 후보 생성기나 다음 훈련 보상으로 넘기지 않는다. 실패 형태를 설명하는 별도 fixture를 만든다.

동일 실패가 두 번 이어지면 독립 재현과 원인 분해, 세 번째부터는 다른 기전 또는 적격한 단순 후보로 옮긴다. 무변경 반복과 성공 표본만 고르는 행위를 금지한다. 이 숫자는 진단 전환점이다. 회차 종료 상한이 아니다. 막힌 분기 외의 유효한 노드는 계속 진행한다. 원 목표 변경, 과거 기각 아이디어의 가정 변경, 누락 자유도나 필수 기준 충돌만 연구자 판단 항목으로 분리한다.

## 실제 회귀와 출하

worktree 루트에서 확인할 기존 명령이다. 고정 환경과 의존성을 정리한 뒤 각각 종료코드·stdout/stderr를 보존한다. 새 도구의 구체적 명령은 구현한 CLI 및 실제 실행 로그에서 후속 handoff로 넘긴다.

~~~bash
git diff --exit-code aa2e1332ad672907ab765244f3516be2a561b5a1 HEAD -- src/games
git status --porcelain --untracked-files=all -- src/games
cargo test --release --locked -- --test-threads=4
cargo test --release --locked --features idea-foundry -- --test-threads=4
./venv/bin/python -B -m pytest tests/test_v12_evidence.py tests/test_v110_contract.py
./venv/bin/python -B -m pytest tests/test_adversarial_audit_20261213.py
./venv/bin/python -B -m pytest tests/
REBUILD_DIR=$(mktemp -d "$RUN/v13-rebuild.XXXXXXXX")
tools/release/clean_rebuild_check.sh "$RC_COMMIT" "$REBUILD_DIR" "$RC_BINARY_SHA256"
~~~

재빌드 스크립트는 하위 폴더를 지우므로 위에서 새로 만든 빈 경로만 사용한다. `report.json`의 실제 SHA와 내부 플래그까지 검사한다. 테스트를 추가해도 기존 14개 공격 시험은 별도 집계한다.

- F01 전에 프로젝트 버전들과 Cargo.lock, API 1.1, 등록된 모델·observer, 릴리스 문서·변경 이력·rollback 경로를 일치시킨다. F01의 manifest에 source·tree·빌드 환경·릴리스 binary·모델·reader·observer·평가 하네스·분석 코드·표본 봉인·k를 묶는다. 결과표·최종 manifest는 이후 evidence와 별도 배포 자산으로 둔다. C10 포장은 검증한 정확한 런타임만 포함한다.
- C09와 A01에서 구현자와 다른 검산자 또는 별도 독립 코드로 원자료를 다시 계산한다. 원 분석기 출력만 읽는 검토를 배제한다. A02는 빈 공간에서 네트워크 의존과 부모를 포함한 복구 시험을 한다. v1.2와 RC 설치를 나누고 in-flight 요청 정리, 모델과 worker 동시 교체, 이전 설치 복귀, 재승격을 시험한다. 배포와 실제 운영 트래픽 전환은 별개다.
- P01에서 사용자가 로컬 에이전트에 정식 배포까지 위임한 실행이고 권한·라이선스·정확한 승인 RC가 모두 확인된 경우에만 `release/quartz-v1.3.0-production-YYYYMMDD`와 annotated `v1.3.0`을 게시한다. 기존 태그·브랜치·Release가 있으면 먼저 확인한다. 다른 SHA면 HOLD한다. GitHub draft에 Linux x86-64 패키지, SHA256SUMS, 소스·모델 식별, gate 보고서, 문서·한계·rollback 및 재현 방법을 올리고 접근성을 검증한 후 정식 공개한다. 새 버전으로 과거 원격이나 main을 강제 변경하지 않는다.
- P02에서 원격 peeled SHA, 정식 상태와 첨부 목록을 다시 읽고 빈 경로로 재다운로드한다. 내부·외부 checksum, git archive, API version, 실제 두 GPU 평가, smoke·rollback, 최종 journal 백업을 재확인한다. 실패 시 공개 상태를 즉시 기록하고 검증된 v1.2를 복구 대상으로 안내한다. 게시 태그 재사용·공개 자산 몰래 교체 금지. 결함 수리는 새 패치 버전과 새 승인 절차로 분리한다. 원격 권한 등 실제 장애로 진행 불가하면 마지막 유효 상태와 재개 명령을 남긴다.
