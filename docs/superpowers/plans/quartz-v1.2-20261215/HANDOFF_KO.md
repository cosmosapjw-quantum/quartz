# QUARTZ 로컬 코딩 에이전트 실행 프롬프트

아래 지시를 전체 작업으로 받아 지금 로컬에서 실행하라. 목표는 현행 QUARTZ의 과학적 동기와 수학적 controller를 보존하면서 v1.2의 실제 성능을 입증하고 검증된 정식 배포까지 완료하는 것이다. 계획 문서 작성이나 한 노드 성공에서 종료하지 마라. 자체 감사에서 실패를 찾으면 직접 수정하고 검증을 반복하라.

## 1. 계획을 안전하게 읽고 기준선을 잠가라

다음 명령은 원본 worktree를 checkout하지 않는다. 먼저 경로와 origin이 실제 cosmosapjw-quantum/quartz인지 확인한다. 경로가 바뀌었으면 git worktree list와 외장 백업으로 동일 객체를 찾는다. 아래는 bash 기준이다.

~~~bash
set -euo pipefail
Q="$HOME/quantum/research"
W="$Q/quartz_v120_opt_20261215"
cd "$W"
git status --short --branch
git worktree list
git remote get-url origin
test "$(git remote get-url origin)" = https://github.com/cosmosapjw-quantum/quartz.git || exit 2
REF=refs/heads/plan/quartz-v1.2-production-20261215
D=docs/superpowers/plans/quartz-v1.2-20261215
git fetch --no-tags origin "$REF"
PLAN=$(git rev-parse 'FETCH_HEAD^{commit}')
test "$PLAN" = "$(git ls-remote origin "$REF" | cut -f1)"
test "$(git rev-parse "$PLAN^")" = d62739947d4f12ec414b863e4608133bcf973ce9
git diff --name-status "$PLAN^" "$PLAN"
git show "$PLAN:$D/PLAN_KO.md"
git show "$PLAN:$D/DAG.json"
git show "$PLAN:$D/check_plan.py"
git rev-parse HEAD
git diff --name-only aa2e1332ad672907ab765244f3516be2a561b5a1 HEAD -- src/games
git show 15f3a1986a00d548d3da56dab8233b336e931aee:README.md | head -n 25 || true
~~~

최초 전달받은 계획 SHA와 fetched SHA를 비교하고 차이가 있으면 diff를 검토해 근거를 남긴다. 인계받은 계획과 다른 코드를 검토 없이 실행하지 않는다. 이미 진행한 작업은 journal과 원자료를 검증해 재개한다. 첫 실행에서만 아래처럼 별도 브랜치와 worktree를 만든다. 같은 이름이 이미 있으면 기존 작업을 조사해 이어간다. SSH 또는 다른 경로를 사용할 때는 같은 저장소임을 검증하고 URL 검사만 맞춘다.

~~~bash
S="$Q/quartz_v12_convergence_20261215"
git worktree add -b research/quartz-v1.2-convergence-20261215 "$S" "$PLAN"
cd "$S"
PY="$Q/quartz_v110_release_20261215/venv/bin/python"
"$PY" -B "$D/check_plan.py" --spec docs/production/PRODUCTION_GATES_SPEC.json
~~~

출력은 계획 구조 검증이다. --done에는 원자료와 의존성까지 확인한 완료 노드만 전달하고 --changed에는 수정한 원인 노드를 전달한다. 예를 들어 --changed M02는 M02와 영향을 받는 하위 노드를 표시한다. 출력이 비어 있어도 배포를 승인하지 않는다. 이후 작업은 AGENTS.md를 따라 전용 venv와 고정 toolchain에서 시행한다.

## 2. 실행 계약

- PLAN_KO.md와 DAG.json 30개 노드의 작업·검사·산출물을 전부 이행하라. N00에서 기준선과 변경 이력을 확인하고 R01–R10 이론 전체를 수행한 후 C01–C10 코딩 전체, 중간 M01–M03과 G01–G02, A01–A02와 P01–P02를 선행 관계대로 마쳐라. 표를 읽는 행위를 단계 실행으로 세지 마라.
- 원래 QUARTZ의 root-risk·uncertainty·zero-tunable 동기를 매 턴 실제 코드와 대조하라. controller는 수학적 결정기이고 CPU 신경망은 피드백만 제공한다. 모든 대국은 양쪽이 동일한 신경망 또는 동일 Rapfi evaluator digest를 사용한다. 게임별 튜닝과 증류를 도입하지 마라.
- 로컬 a1fdf4e1의 C14R을 연구 비교군으로 보존하라. plan 브랜치는 v1.1.0 기반이다. 기본 S에는 허용된 공통 최적화만 이식한다. 원 규격의 games 동결과 충돌하는 전체 F는 보존하고 별도 승인된 규격이 있을 때만 배포 대상으로 삼는다. 우회 복사, 불변조건 삭제, 실패 조항 완화를 하지 마라.
- 첫 코드 작업은 방문확률 양쪽 누락, 잘린 응답, 오염된 evaluator, C14 철회 이력을 재현하는 실패 테스트다. 실제 수정과 raw trace를 남겨라. 자동 탐색과 회귀 검증의 차이, 가상 시계와 실제 왕복 시간, 처리량과 대국·학습 효과를 구분한다. 학습된 예측기는 실제 Rust 소비 경로와 제거 실험으로 기여를 검증한다.
- 각 노드마다 선행 증거 검증, 실행, 자체 감사, 수정·재시험, commit, 범위가 확인된 연구·증거 브랜치 push, 원격 SHA 확인, 외장 백업 및 복원 검증을 완료하라. 독립 노드는 가능한 동안 진행한다. 다른 작업의 파일·GPU·worktree를 건드리지 마라. 보고서에 원자료가 없는 수치를 PASS로 쓰지 마라.
- 같은 원인에 막히면 대체 가설이나 다른 구현을 실행하라. 성공할 때까지 같은 확증 데이터를 반복 선택하지 마라. 긴 작업은 run ID, PID, checkpoint, 다음 명령으로 재개 가능하게 유지하고 컨텍스트가 바뀌어도 이어가라. 자원·권한·데이터 때문에 더 진행할 수 없는 경우에만 미해결 사유와 실제 재개 명령을 남겨라.
- 이 프롬프트를 사용자가 정식 배포까지 실행하도록 직접 전달한 세션에서는 모든 필수 조건이 확인된 정확한 RC에 한해 새 release branch와 tag, GitHub Release, 자산을 게시하고 다시 다운로드해 검증하라. 계획 게시만 지시받은 세션에는 이 배포 권한이 없다. 기존 tag를 바꾸거나 main을 강제로 갱신하지 마라.
- 종료 보고는 RELEASE_VERIFIED, RC_VERIFIED 또는 HOLD 중 하나로 구분한다. 증거 URL·해시, 노드별 결과, 철회와 부정적 결과, 9개 lane의 실제 시간·강도·훈련, 배포물과 복구 위치, 잔여 위험과 다음 명령을 한국어로 전달하라. 미검증 상태를 임의로 승격하지 마라.
