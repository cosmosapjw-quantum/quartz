# 로컬 실행 인계 · QUARTZ v1.3

아래 전체를 로컬 에이전트에 넘긴다. 현재 상태는 실행 직전에 새 원장에서 다시 읽는다.

> QUARTZ v1.3을 출하 판정까지 이어서 수행하라. 연구 브랜치 research/quartz-v1.3-recovery-20261229와 증거 브랜치 evidence/quartz-v1.3-recovery-20261229를 사용한다. 이전 연구·증거 브랜치와 과거 원장, 중단된 C08 attempt-12, 배포 태그는 보존한다. 복구 DAG와 NODES_KO.md의 원 검증 및 추가 반증을 모두 충족하라. 한 노드에서 종료하지 말고 과학적 기각, 코드 오류, 환경 문제를 서로 다르게 처리하며 안전한 다음 작업을 계속하라. 정식 배포는 A01과 A02의 동일 RC 승인 및 게시 위임이 확인될 때만 허용한다.

## 1. 진입과 순서

```bash
set -euo pipefail
cd "$HOME/quantum/research/quartz_v13_repair_20261229"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R="$HOME/quantum/research/quartz_v13_20261220_run"
E="$HOME/quantum/research/quartz_v13_recovery_evidence_20261229"
T="$HOME/quantum/research/quartz_v13_recovery_run_20261229"
N=docs/superpowers/plans/quartz-v1.3-recovery-20261229
P=./venv/bin/python
git status -sb
git -C "$E" status -sb
git ls-remote origin refs/heads/{research,evidence}/quartz-v1.3-recovery-20261229
(cd "$N" && sha256sum -c MANIFEST.sha256)
"$P" -B -m tools.v13.recovery
"$P" -B -m tools.v13.recovery --changed B04
```

확인한 두 SHA가 로컬과 다르거나 미커밋 변경이 있으면 덮어쓰지 말고 차이를 대조한다. 출력의 ready 중 선행 조건이 확인된 노드부터 수행한다. `--changed`는 영향 집합을 보여주는 읽기 전용 명령이다. B00의 복원 자료는 T/isolated, T/baseline.git에 둔다. 외장 baseline.tar의 절대 링크 70개는 추출 후 복원본의 assets/observers로 다시 매핑한다. 기존 모델 바이트를 대조한 뒤 원본을 건드리지 않고 상대 링크로 바꾼다.

N00에서 T/smoke12.json, T/smoke13.json과 T/tier_*.json을 참조한다. 2026-12-29 실측 장치는 3070 Ti다. 장치 UUID·PCI·드라이버·전력 상태, CPU governor·SMT·affinity, GPU lease, 두 바이너리, 모델·관측기·worker 파일, 과거 81 fits 및 추적 불가한 구간을 전수 기록한다. 같은 장치명에 UUID만 틀린 입력을 거부하고 새 원장에서 검증한다. N01에서 과거 감사 수치를 독립 복구한 뒤 B01에서 중단본을 포함한 14개 일정 파일 목록을 대조한다. 목록에는 정상 완료 일정도 포함된다. 다음 k는 추정치로 고정하지 않는다.

## 2. 한 노드의 실행과 증거

1. 가설·source·parent tip·실행자·장치·입력 SHA·seed·시간 및 계산 한도를 먼저 고정한다. 기존 시도 폴더를 재사용하지 않는다. 필수 노드의 진짜 실행은 명령행과 종료코드를 보존한다. 중간 진단에는 T 아래 별도 폴더를 쓴다.
2. 코드가 필요하면 실패 테스트부터 작성하고 구현·재검산·검토를 마친 후 연구 브랜치에 정확한 소스만 커밋해 push한다. 미추적 파일도 검사한다. 성능이나 분할·통계 설계가 달라지면 실행 전에 영향 집합을 다시 계산한다. 원 계획과 새 DAG의 핀을 자기 판단으로 바꾸지 않는다.
3. R/attempt-N/ID에 DAG의 output, commands.jsonl, drift.md, node_review.json과 필요한 부속 파일을 둔다. C09/review.json과 검토자 기록 node_review.json은 다르다. node_review에는 node, source(40자리 HEAD), P0 및 P1 배열, independent_check, result, command_evidence(검증 로그 상대경로)를 넣는다. 독립 재생 없이 true를 쓰지 않는다. VERIFIED는 노드의 실행 계약 충족을 뜻한다. M03·M04·G03·L03·L04에서 수행한 선택적 주장만 REJECTED_OPTIONAL 또는 UNRESOLVED_OPTIONAL로 분리할 수 있다. 필수 항목 미실행과 P0/P1 잔존은 HOLD다.
4. 대형 원자료·모델·장치 식별자는 사설 매체에 두고 파일별 SHA와 실측 요약을 연결한다. 공개용 노드 폴더에는 검토된 소형 파일만 넣는다. 원자료가 폴더 안에 직접 생기는 기존 runner는 별도 저장소와 내용 주소 manifest로 먼저 분리하고 경로 검사를 보강한다. 발행 전 비밀·개인 경로·라이선스를 검사한다. 기존 node_close.py는 구 원장용이다.
5. 검토된 본문을 E/runs/v13/attempt-N/ID에 바이트 그대로 옮겨 evidence 브랜치에 명시적 파일만 커밋하고 push한다. 공유 Git 객체 저장소에 그 커밋이 있어야 한다. 아래 명령으로 먼저 본문 해시, 부모, 사본을 고정한다. witness와 원장을 두 번째로 게시한 뒤 실제 origin과 외장 사본을 대조한다.

```bash
# ID와 ATTEMPT는 실제 검토한 작업에 한해 지정한다.
"$P" -B -m tools.v13.receipts --node "$ID" --attempt "$ATTEMPT"
# R의 해당 witness.json과 recovery-v2/journal.jsonl만 E의 대응 경로에 추가한다.
# 차이를 검토하고 E에서 commit 및 push한 다음 실행한다.
"$P" -B -m tools.v13.receipts --ack
"$P" -B -m tools.v13.recovery
```

위 절차는 자동 승인기가 아니다. 두 번째 push가 끊기면 PENDING_ACK를 보존하고 원격과 비교한 뒤 같은 이벤트의 ACK만 복구한다. 새 source 및 evidence 전체 Git bundle과 사설 자료를 두 매체에 복원 검증한다. 새 백업의 완전성, 부모 의존성과 byte identity를 입증할 때만 완전 중복본을 정리한다.

## 3. 실패에서 복귀하는 방법

- 실패나 보류 시 먼저 해당 원자료·사유·분류·검사 결과를 백업·게시하고 `--node ID --attempt N --state FAILED --reason 설명` 또는 HOLD로 추가한다. 무효화는 `--node ID --state INVALIDATE --reason 설명`을 쓴다. 변경 전후에 원장 push와 ACK를 완료한다. 과거 실패 행을 수정하지 않는다.
- NODES_KO.md의 repair로 돌아가서 최소 반례, 원인 분리, 변경 1개, 같은 반례 재검증, 새 독립 표본 순서로 진행한다. 위반 원인을 해결하지 않은 재실행, 손상 행 삭제, 시드 변경 후 성공만 보존하기, 같은 k 재사용은 금지한다. 두 번 같은 원인이 반복되면 실패 분류를 재검토하고 대체 설계나 무효화 범위를 고친다. 새로운 식별 정보가 나오지 않으면 HOLD 사유와 계속 가능한 독립 경로를 명시한다.
- 현재 일부 runner는 첫 복구 시도의 번호를 고정한다. D03=4, M01=2, L02=5, C06·07=7, C08=13, F01=17, V01=16, G01·02=9, G03=8, L03·04=10이다. 번호 충돌이나 재시도 시 소비자 전부를 active 경로 기반으로 이동하고 과거 경로 주입 테스트 후 진행한다. symlink로 구 결과를 연결하지 않는다. A02용 독립 RC 백업은 외장 backups/recovery_20261229/rc에 구성한다. B00용 baseline.tar와 별개다.
- 새로운 C08·F01·확증·게시를 직접 시작하지 않는다. 각 진입 전에 `"$P" -B -m tools.v13.recovery --require "$ID"`와 해당 계약을 대조한다. C08은 B09까지의 전 부모가 유효하고 결함이 0일 때만 가능하다. 현재 M02 적응형 변이·M03 제거대조·G03 원명제 등의 미실행 항목은 새 실험과 독립 재검토로 해소한다. 결과 문자열만 바꾸지 않는다.

## 4. JSON 연결 계약

- B01/exposure.json은 next_k, 시작별 노출·철회·근거를 담는다. B06/power.json은 동일 k, seed, blocks_per_stratum(중복 없는 오름차순, 최소 192), resample_lengths(1 및 2 이상을 포함하며 각 B의 약수), replications≥10000, fatal_per_request(근거 있는 서로 다른 양수 2개 이상), hazard_basis_sha256(B06/hazard.json), inference_rounds_per_block=1, available_hours를 요구한다.
- B07/physics.json에 더해 architecture.json에 rc_binary_sha256, worker_sha256, lanes를 둔다. 각 lane의 실행 기록은 optuna_trials=0, overrides 빈 객체, controller=quartz_prod, observer_role=feedback_only, 동결 models 두 개와 공통 effective_config로 검증한다. 선언만 기록하지 않는다.
- B08/budget.json은 learning_k, panels, exploratory_only와 시간·저장소 근거를 담는다. B09/preflight.json은 P0·P1, next_k, design_sha256, rc_binary_sha256, v12_binary_sha256, gpu(nvidia-smi의 uuid,name,driver_version CSV 원문)를 실제 관측값으로 구속한다.
- B10/power_review.json은 pilot_sha256과 joint_lower, independence_supported, hazard_supported, score_variance_supported, common_burst_supported의 독립 근거를 첨부한다. B11/claims.json에는 commit과 approved_notes 및 각 문구가 참조하는 실험을 남긴다. 근거 없는 일반화는 삭제한다.

P02에서 원격 다운로드, 재현·롤백, 배포 후 출처와 사본이 검증되거나 확인 가능한 외부 장애가 남을 때까지 계속한다. 연구 push와 정식 release는 서로 다른 작업이다.
