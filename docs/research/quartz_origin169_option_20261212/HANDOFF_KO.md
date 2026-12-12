# QUARTZ Origin169 이후 로컬 코딩 에이전트에게

아래 지시 전체를 하나의 작업 요청으로 사용한다.

## 임무

QUARTZ의 목적은 동일한 평가기와 실제 계산 예산에서 사람의 게임별 튜닝 없이 더 유용한 수를 선택하는 것이다. 검색이 생성하는 학습 자료의 효과를 독립적으로 검증한다. 기존 작업을 복원해 [DAG.md](DAG.md)에 따라 첫 미완료 선행 조건을 해결하고, 실제 알고리즘·실험 코드·측정 자료와 판단을 게시하라. 이번 후속 작업의 첫 결론은 큰 보드에서 지연을 줄이면서 합법수·가치·정책의 의미를 보존할 수 있는지다.

## 기준선과 증거

- 로컬 기준은 `/home/cosmosapjw/quantum/research/quartz_origin169_option_20261212`, 원격은 `cosmosapjw-quantum/quartz`, 브랜치는 `research/quartz-origin169-option-20261212`다. 원자료 디렉터리는 기준 경로 뒤에 `_run`을 붙인다. 백업은 `/mnt/extdrive/QuartzResearch/quartz_origin169_backups/`에 있다.
- 이전 HEAD는 `abdf8fa0e0d89fdb863a60477f92e8a709f7ebf3`이다. Origin169 기준은 이 문서를 포함한 C10의 Git 객체와 외장 디스크 `RESTORE169.json` 및 `receipts.jsonl`로 정한다. 현재 HEAD가 그 뒤로 진행되었다면 최신 보존된 후속 변경을 함께 확인한다. 작업 중인 다른 세션의 수정은 건드리지 않는다.
- 최초 `15f3a198` README, `af2f4c19`, `79ed984b`, `1a5b0e64`, Origin167 상태와 이번 `README.md`, `LAB.md`, `result.json`, `option.json`, `mutation.json`, `wire.json`을 먼저 대조한다. 각 회차에 연구의 동기와 실제 소비 경로가 유지되는지 기록한다. 실험적 성과의 범위를 원 P2나 G_PROD 판정에 전용하지 않는다.

```bash
set -euo pipefail
cd -P /home/cosmosapjw/quantum/research/quartz_origin169_option_20261212
z=docs/research/quartz_origin169_option_20261212
git status --short --branch
git rev-parse HEAD HEAD^{tree}
git ls-remote origin refs/heads/research/quartz-origin169-option-20261212
git log -1 --format='%H %s' --grep='^origin169 C10 '
git show 15f3a198:README.md | head -20
venv/bin/python -B "$z/verify169.py"
nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv
df -h . /mnt/extdrive
```

이 검증은 CUDA 재훈련을 수행하지 않는다. 자료 해시나 재생 결과가 다르면 해당 경로를 분리하고 원인을 찾는다. 출발점으로 사용할 검증된 커밋에서 별도 worktree와 후속 연구 브랜치를 만든다. 보존된 패널 및 이전 결과를 덮어쓰지 않는다.

## 가장 먼저 수행할 실제 실험

1. **N00·N01 및 N11 근거 확인.** Origin167의 `G_PROD_02/04/05/06` 원문, 적용 대상과 재실행 경로를 복원한다. 별도 연구 트랙에서 N03을 병행한다. 캐시 키의 full FP32, ply, legal order, rule/encoder revision, player, weights identity를 보존한다. 체스 특수행동, 바둑 패스, 오델로 강제 패스, 재방문·다른 수순의 같은 판을 포함한 반례를 만든다.
2. **N03 지연 분해.** 대상은 우선 Chess, Omok15, Go9이다. `src/mcts/coevol166.rs`의 `write_request169`, `key169`, `eval_state_batch`, `CacheBackedEval::evaluate`와 `infer169.py`의 `Worker.pack`, `Worker.run`, `arena`를 실제 호출 순서로 계측한다. 현재 단일 버퍼 JSON과 CUDA graph를 기준으로, 다음 독립 변형은 고정 헤더와 길이 검사를 갖춘 이진 입력, legal order 보존, packed 출력, 동시 루트 batching이다. 단계별 한 요소씩 추가한다. 원자료 직렬화 전, 송신 직후, 수신 직후, 파싱·GPU 복사·계산·결과 인코딩·루트 백업 종료를 각각 측정한다. 대조군과 같은 상태와 같은 체크포인트를 사용한다.
3. **시간 예산 교정.** 현재 signed는 동적 잔여 은행의 명목 배정에 9/5를 적용하고 fixed는 1을 적용한다. 이전 기록의 수당 8ms 초과와 동적 배정 초과를 분리한다. 새 실험에서는 공통 hard budget을 별도 모드로 구현한다. 종료 직전의 강제 첫 블록, worker warmup과 deadline miss를 숨기지 않는다. 정확한 출력, 합법수, 같은 모델 해시를 확인한 뒤에만 paired arena를 진행한다. 제안 확인 조건은 각 게임군의 p95 ≤8ms 및 정책·가치 최대 차이 ≤1e−4이다. 기존 승격 규정은 별도로 유지한다.
4. **N02와 N06.** `option169.py`는 순차 무작위 배정 로그에서 첫 두 블록을 평가한다. 첫 행동 비변경 이후의 후속 이득과 첫 계산의 순수 정보가치를 구별한다. 먼저 q0를 수행해야만 얻는 정보인지, 무조건 q2 또는 첫 q0 생략으로도 같은 개선이 나오는지 동일 루트에서 분기한다. 두 경로의 중간 효용에는 같은 후속 평가 규약을 적용한다. q2는 더 깊은 CPU 계산이다. 별도의 GPU 호출로 대체할 때 비용·결과 모델을 다시 학습한다. 검증되지 않은 후보는 shadow 상태로 유지한다.
5. **N04·N05·N07·N08.** 대국 생성 시드를 독립 단위로 삼고 충분히 종료된 새 자료에서 fixed와 signed, 평균·분산·동일 파라미터 평균 재투영을 비교한다. 하나의 게임군을 뺀 결과마다 부호를 기록한다. 학습 목표에 외부 엔진 출력을 쓰지 않는다. GPU는 실제 장치와 가용 VRAM을 확인해 사용한다. 기존 모델은 1,320,292개 파라미터, 192차원·16슬롯·2층이며 CPU PlasticCTM은 관측치만 공급한다. 수학적 의사결정 권한은 유지한다.
6. **N09–N12.** 수별 시간 조건을 충족한 범위에서만 강도 비교를 해석한다. 양쪽의 사전훈련 소형 신경망 또는 양쪽의 Rapfi 평가기 해시를 완전히 일치시킨다. 색·개시 국면 교환, 미종료 승점 경계, 표본 크기 근거와 독립 재검증을 남긴다. 승률, 학습 가치, 비용은 개별 판정한다.

## 운영과 반환 계약

- 이론 R01–R10을 실제로 끝낸 뒤 C01–C10을 실행한다. 단계마다 선행 가정, 새 명제 또는 구현, 검산 결과, 반례, 이전에 쓰지 않은 후보 변형과 계보를 남긴다. 누적 하네스는 다른 단위와 실험 조건을 분리한다. `descendants169.jsonl`의 동일 관측 행동 서명을 중복 증거로 집계하지 않는다. 과거 원 후보의 실패 표시는 개별 검증 전까지 유지한다.
- 단계별 커밋과 Git 게시를 병행한다. 외장 마운트 확인 후 새 bundle을 임시 이름으로 작성하고 검증, 이전 HEAD 포함 확인, 원자적 교체, 원격 SHA 대조 및 영수증 저장을 수행한다. 임시 복원 환경에서 fsck와 재생 검사를 한다. 기존 고유 자료, 미게시 작업과 보호된 원본 파일은 보존한다. 같은 내용으로 검증된 중복본만 정리한다.
- 로컬에서 CTXC를 사용하면 GPU 점유 전용 소유자 표식을 작업별로 설정하고 종료 때 본인의 표식만 해제한다. 다른 GPU 작업과 단독 지연 측정을 겹치지 않는다. 연구용 하네스와 시스템 전체의 정책 변경을 구별한다.
- 최종 응답은 한국어로 작성한다. 기준·최종 커밋, 트리, 원자료·모델 해시, 실행 명령, 관측값과 불확실성, 누락·실패·환경 오류, 승격 여부, DAG에서 다음 실행할 노드를 포함한다. 실험 결과와 코드가 추적되는 독립 작업 브랜치를 인계한다.
