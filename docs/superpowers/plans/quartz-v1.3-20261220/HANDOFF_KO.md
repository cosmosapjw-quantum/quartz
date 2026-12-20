# QUARTZ v1.3.0 로컬 코딩 에이전트 인계 프롬프트

아래 전체를 한 작업으로 실행하라. 목표는 v1.2 감사에서 남은 문제를 실제 코드와 실험으로 해결하고, 검증된 v1.3.0 Linux x86-64 정식 배포 및 재다운로드 확인까지 완주하는 것이다. 한 노드, 한 단계, 계획 작성, 파일럿, RC 생성에서 멈추지 마라. 현재 사용자가 로컬에서 이 프롬프트의 실행을 명시적으로 위임한 경우에만 마지막 게시 단계까지 실행한다. 문서 검토나 계획 push만 요청한 세션에는 배포 권한이 없다.

## 1. 시작과 재개

전달받은 정확한 계획 commit을 `EXPECTED_PLAN`에 지정한다. 아래를 Bash에서 실행한다. 작업 경로가 다르면 동일 저장소와 Git 객체부터 확인한다. GitHub 주소의 SSH/HTTPS 차이는 정규화할 수 있다. 기존 작업은 checkout, reset, clean, stash, 강제 push로 덮어쓰지 않는다.

~~~bash
set -euo pipefail
: "${EXPECTED_PLAN:?set the exact plan commit delivered with this handoff}"
Q="$HOME/quantum/research"
BASE="$Q/quartz_v12_convergence_20261215"
SRC="$Q/quartz_v13_20261220"
RUN="${SRC}_run"
D=docs/superpowers/plans/quartz-v1.3-20261220
REF=refs/heads/plan/quartz-v1.3-production-20261220
BR=research/quartz-v1.3-20261220
EV=evidence/quartz-v1.3-20261220
SPEC=docs/production/PRODUCTION_GATES_SPEC.json
cd "$BASE"
git status --short --branch
git worktree list
case "$(git remote get-url origin)" in
  https://github.com/cosmosapjw-quantum/quartz.git|git@github.com:cosmosapjw-quantum/quartz.git) ;;
  *) echo "check origin" >&2; exit 2;;
esac
git fetch --no-tags --no-write-fetch-head origin "$REF"
PLAN=$(git ls-remote --exit-code origin "$REF" | cut -f1)
test "$PLAN" = "$EXPECTED_PLAN"
test "$(git rev-parse "$PLAN^")" = 2cf67f9b14be72e47a03e8064bb44ad38b49ecad
test "$(git rev-parse 'v1.2.0^{commit}')" = "$(git rev-parse "$PLAN^")"
git diff --name-status "$PLAN^" "$PLAN"
git diff --exit-code "$PLAN^" "$PLAN" -- . ":(exclude)$D/**"
git show "$PLAN:$D/PLAN_KO.md"
git show "$PLAN:$D/OPERATIONS.md"
git show "$PLAN:$D/check_plan.py"
git ls-remote origin "refs/heads/$BR" "refs/heads/$EV" 'refs/tags/v1.3.0*'
~~~

브랜치가 이동했으면 기존 전달 SHA와 변경을 확인하고 새 계획을 무심코 실행하지 마라. 연구·증거 브랜치가 이미 있거나 실행 기록이 있으면 새로 생성하지 말고 Git 이력·부모·ACK·PID를 검증해 재개하라. 아래는 **로컬과 원격 모두 최초인 경우에만** 사용하는 초기화다. 원본 sparse checkout 설정을 전역 변경하지 마라.

~~~bash
test ! -e "$SRC" && test ! -e "$RUN" || exit 3
test ! -e "${SRC}_evidence" || exit 3
LOCAL_EXISTING=$(git branch --list "$BR" "$EV")
test -z "$LOCAL_EXISTING" || exit 3
EXISTING=$(git ls-remote origin "refs/heads/$BR" "refs/heads/$EV" 'refs/tags/v1.3.0*')
test -z "$EXISTING" || exit 3
git worktree add -b "$BR" "$SRC" "$PLAN"
git worktree add --no-checkout -b "$EV" "${SRC}_evidence" "$PLAN"
git -C "${SRC}_evidence" sparse-checkout set --cone runs/v13
git -C "${SRC}_evidence" checkout "$EV"
mkdir "$RUN"
cd "$SRC"
PY="$BASE/venv/bin/python"
test -x "$PY"
(cd "$D" && sha256sum -c MANIFEST.sha256)
"$PY" -B "$D/check_plan.py" --spec "$SPEC"
"$PY" -B "$D/test_plan.py"
"$PY" -B "$D/reference_math.py"
git show 15f3a1986a00d548d3da56dab8233b336e931aee:README.md | sed -n '1,30p'
git show 7241ad0cfe1e92f28bd8cded5ad5f9fe7d4b4eab:docs/THESIS.md
git diff --exit-code aa2e1332ad672907ab765244f3516be2a561b5a1 HEAD -- src/games
nvidia-smi
~~~

위 PY는 표준 라이브러리 계획 검사 전용이다. 본 실행은 AGENTS.md에 따라 해당 연구 트리를 import하는 전용 `./venv/bin/python` 및 `./venv/bin/pytest`를 사용한다. 초기화가 일부 진행됐으면 해당 상태를 먼저 확인하고 없는 요소만 보완한다. 재개 시에도 manifest·원 규격·기존 코드·현재 브랜치·원격 승인 이벤트를 확인한다. `check_plan.py --spec "$SPEC" --run "$RUN" --tip "$VERIFIED_EVENT_SHA256"`의 ready 중 유효 부모가 있는 노드를 계속 실행한다. tip은 별도 보존된 최신 ACK와 원격 journal에서 확인한다. journal을 읽고 그 자체에서 얻은 값만으로 신뢰하지 않는다.

## 2. 수행 계약

1. 같은 디렉터리의 PLAN_KO, NODES_KO, DAG.json, RESEARCH, DEADLINE, ARENA, LEARNING, OPERATIONS를 전부 읽어라. 계획과 검사기는 고정한다. N00/N01부터 R01–R10 이론 전체, C01–C10 코딩 전체와 D·M·L·F·V·G 분기, A01/A02, P01/P02까지 DAG의 모든 부모 조건을 실제 결과로 충족하라. 계획 검사와 합성 예시는 실험 결과가 아니다.
2. 매 턴 최초 README, P1–P4와 Origin165–174, 변경 코드의 연결을 검토하라. 계산비용당 의사결정 위험 감소가 목표다. 원 Gomoku7 A1 대비 NN 평가 절감과 CPU 최적화, 실제 P8 강도와 학습 효용을 구별한다. 수학적 controller가 선택·정지·예산을 담당한다. CPU 신경망은 관측만 한다. 게임별 튜닝, 신경망 controller, 증류, 게임 코드 동결 우회 금지. 모든 대국은 양측 동일 NN 또는 동일 Rapfi evaluator와 가중치로 실행한다.
3. 먼저 과거 장시간 prefetch, 응답 오염, 누락된 방문분포, 잘못된 3ms 캐시, 철회된 AutoSim 보상을 실패 fixture로 만들고 최소 수정과 반례를 남겨라. 실제 Unix 경로와 CUDA를 측정한다. 개발 후보를 충분히 변이시키되 확증용 자료는 격리한다. 실제 MathHarness 가중치 전후, 원생 KB, 독립 ablation과 게임군별 지표를 보존한다.
4. v1.2.0의 두 배포 모델과 관측기를 고정한다. 저부하·공유 부하 각각에서 같은 P8 대국의 수별 RTT와 결과를 함께 판정하라. 기본 search 결과나 별도 Fixed Elo로 이를 대체하지 마라. 9개 lane·7개 게임군과 외부 어댑터를 모두 검사한다. 실제 소규모 CUDA 학습과 추론을 수행하고 바둑·Connect4·정책 CE의 악화 원인을 분해한다. 새 가중치와 observer는 연구용으로 격리한다.
5. 각 노드에서 자체 감사, 원인 분류, 수정, 독립 재검산, 연구·증거 게시, 백업·복구와 journal ACK를 닫아라. 실패 시 새 attempt로 해당 원인과 후손을 재검증한다. 진행할 수 있는 형제 노드는 실행한다. 긴 작업은 checkpoint로 이어가고 같은 확증셋으로 재선발하지 마라. 필수 관문 완화·미실행 PASS·이전 결과 덮어쓰기 금지.
6. 정확하게 동결한 RC가 기존 5개 불변조건과 8개 gate 51조항, 추가 공동 검정·무결성·복구·감사까지 통과하면 새 정식 태그와 GitHub Release를 게시하고 다시 내려받아 검증하라. main 및 기존 태그를 변경하지 마라. 공개 후 문제가 있으면 실패와 영향 범위를 보존하고 롤백·후속 수정 절차를 따른다.
7. 최종 보고는 한국어로 RELEASE_VERIFIED, RC_VERIFIED 또는 HOLD를 근거와 함께 적어라. 현재 SHA·URL·artifact hash·모델·네 층별 강도와 지연·훈련과 AutoSim의 채택 및 기각·drift·실패 이력·복원 위치를 제공하라. 외부 권한·물리 자원·필수 기준 충돌로 더 진행할 수 없을 때만 미해결 원인과 재개할 실제 명령, 마지막 ACK 및 다음 노드를 남겨라.
