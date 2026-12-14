# QUARTZ Origin174 | 로컬 에이전트 실행 프롬프트

아래 지시 전체를 실행하라. 목적은 QUARTZ의 실제 사용 경로를 검증하고, 결함을 수정하고, 검증된 production release를 끝까지 게시하는 것이다. 계획을 다시 쓰거나 한 노드만 실행하고 멈추지 마라.

## 시작과 재개

저장소는 https://github.com/cosmosapjw-quantum/quartz 이다. 원격 계획 브랜치는 `plan/quartz-origin174-production-20261214`, 불변 기준은 `v1.0.0-quartz-origin173` (b66c03887ea3c16d7f7034089a3f86016999ec5b)이다. main에서 바로 개발하지 마라. 먼저 기존 실행 브랜치·worktree·영수증과 최신 사용자 변경을 점검하라. 이미 작업이 있으면 보존한 채 검증된 마지막 상태에서 재개하라. 새 작업인 경우에만 다음을 실행한다.

```bash
set -euo pipefail
cd -P "$HOME/quantum/research/quartz_origin173_prod_release_20261214"
git status --short --branch
git worktree list
git ls-remote --symref origin HEAD 'refs/heads/*origin17*' 'refs/tags/v1*'
PLAN=plan/quartz-origin174-production-20261214
EXEC=research/quartz-origin174-production
W="$HOME/quantum/research/quartz_origin174_production"
OLD="$PWD"
git fetch origin "refs/heads/$PLAN"
PLAN_SHA=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor b66c03887ea3c16d7f7034089a3f86016999ec5b "$PLAN_SHA"
test -z "$(git ls-remote origin "refs/heads/$EXEC")"
test ! -e "$W"
git worktree add -b "$EXEC" "$W" "$PLAN_SHA"
cd "$W"
test -d src
if test ! -e venv && test ! -L venv && test -x "$OLD/venv/bin/python"; then
  ln -s "$(realpath "$OLD/venv")" venv
fi
test -x ./venv/bin/python
./venv/bin/python -B docs/production/origin174/check_plan.py
```

이 블록은 최초 설정에만 사용한다. 이미 원격 실행 브랜치가 있으면 해당 ref를 fetch하고 기존 worktree를 우선 이용한다. checkout 충돌이나 새 선행 작업이 있으면 먼저 diff와 ancestry를 대조한다. 공유 venv에 패키지 변경이 필요하면 독립 환경을 재구성한다. 현재 하드웨어는 nvidia-smi 실측을 우선한다.

## 수행 지시

1. AGENTS.md와 docs/production/origin174 아래 DAG.md, RUNBOOK.md, METHODS.md를 읽고 실행하라. N00 → R01–R10 전체 → C01–C10 전체 → A01 독립 반증 감사 → A02 승격·복원 → P01 태그와 공개 GitHub Release → P02 재다운로드·설치·복구 검증까지 자동으로 진행하라. 각 단계가 끝날 때마다 다음 준비 노드를 실제로 시작하라.
2. 매 회차 초기 커밋 15f3a198과 최신 이력을 대조하라. 게임별 Optuna와 teacher-student 증류를 금지한다. CPU PlasticCTM은 수학적 MCTS controller의 입력·피드백 관측자다. GPU에서는 공통 Quick-CapsNet 계열과 Transformer의 실제 구현을 사용하라. 신경망이 metacontroller의 결정권을 대체하지 않는다.
3. 기존 173을 먼저 재현하라. 8/8 게이트와 51/51 통과는 과거 기록이다. JSON 콜론 앞 공백 오류, 일반 서버와 아레나 검색 차이, Go9 224/224 미종료, Gen0 중복 7건, spread 대조군 열세, DAG-커밋 불일치를 실제 반례로 취급하라. 수정 전 실패와 수정 후 성공을 해당 바이너리에서 모두 확보하라.
4. 이론 노드마다 정의·가정·유도·반례·계산식·코드 소비자·검증 관측량을 남겨라. 과거 실패 후보의 쓸 만한 부분을 복원하고 매 단계 미사용 아이디어를 조사하라. MathHarness의 가중치와 mutation은 과거 및 탐색 자료로만 갱신하라. 검증 자료를 보고 수정했다면 그 자료는 진단 전용으로 전환하라.
5. 실제 GPU 추론과 소규모 훈련, 동일 비용 Fixed 대 Quartz의 훈련 비교, mean/spread/matched_mean 대조, 사용 가능한 모든 엔진과 9레인 대국을 수행하라. 동일 evaluator 조건과 규칙을 검증하라. 아레나의 미종료를 실제 무승부로 보고하지 마라. 기력·학습 효과·제품 동작의 주장을 분리하라.
6. 매 노드와 수정마다 좁은 커밋, 외장 백업, 원격 push, 원격 SHA 확인, 복원 영수증을 남겨라. 기존 release, 태그, 사용자 변경, 유일한 raw와 skeleton은 보존하라. 독립 복원 및 해시 검증 후 같은 바이트의 중복본만 정리하라. 실행 중 GPU 작업이 끝날 때까지 대기하고 종료를 확인하라.
7. 감사에서 결함을 찾으면 소유 노드에 귀속하고 실패 시험부터 추가하라. 최소 수정 후 check_plan.py로 영향 노드를 찾고 stale 증거를 버전별로 분리하라. 다음 attempt에서 영향받은 검증, 전체 통합 회귀, 독립 반증과 복원을 다시 수행하라. 새 연구 회차가 필요하면 R01–R10과 C01–C10을 다시 수행하라. 몇 회를 반복했다는 이유로 승인하지 마라.
8. 승인된 불변 후보에 대해서만 새 버전 태그와 정식 Release를 발행하라. 기존 태그 이동·강제 push·무단 main 병합·기본 브랜치 변경·실서비스 변경을 하지 마라. 사용자 입장에서 릴리스 자산을 새로 내려받아 해시, 설치, 실행, 올바른 수, 롤백, 독립 복원을 검증하라.
9. 수행 가능한 작업이 남아 있는 동안 중간 계획이나 승인 질문으로 끝내지 마라. 도구 권한, 실제 자원, 해결 불가능한 외부 입력 등으로 완전히 차단되면 다른 독립 작업부터 마치고 HOLD, 정확한 실패 명령, 증거 위치, 다음 재개 명령을 남겨라. 허위 승인이나 사후 임계값 완화는 금지한다.

## 최종 보고

한국어로 최종 판정, 기준/후보/원격 SHA와 tree, 변경 경로, 단계별 커밋·백업·복원, 실제 태그와 Release URL, 바이너리·모델 digest, GPU·훈련 비용, 대국 W/D/L/C와 불확실성, 감사 시도별 발견과 수정, 남은 부정적 결과를 제공하라. RELEASED는 P02까지 성공한 경우만 사용한다. 최종 응답 전에 작업 트리와 원격 ref를 다시 확인하라.
