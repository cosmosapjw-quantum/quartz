# QUARTZ GQ4 1.3.0-alpha.1 · 선택형 전술 증명 모듈

2027-01-01 KST. [Linux x86-64 ZIP](https://raw.githubusercontent.com/cosmosapjw-quantum/quartz/15c8bdf229b3471474460117326701ece54d17c7/prototype/releases/quartz-gq4-1.3.0-alpha.1-linux-x86_64.zip) · [외부 검사값](../../../prototype/releases/quartz-gq4-1.3.0-alpha.1-linux-x86_64.zip.sha256) · [설치·연결·복구](../../../prototype/gq4/README.md) · [전용 CI](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53116339612) · [후속 계획](../../superpowers/plans/quartz-v1.3-production-proto-20270101/PLAN_KO.md)

배포한 모듈은 외부 MCTS의 제안과 방문분포를 받는다. 상대가 강제 승리를 얻는 제안을 발견하면 방문순으로 대안을 확인한다. 모든 수가 반박되면 원안을 유지한다. 기존 엔진은 그대로 실행할 수 있다. 독립 데모와 Rust 소스가 들어 있으며, 사용 중인 모델과 MCTS는 호출자가 연결한다.

ZIP SHA-256은 `7e0e44d2ced975d05aa25164ccad19c52258b9e2bff7a8ae6aa53a2af291b4d0`이다. 원격 저장소에서 내려받아 배포 원본과 바이트 단위로 비교했다. 압축 해제한 디렉터리에서 아래 절차로 확인한다.

~~~bash
sha256sum -c SHA256SUMS
chmod +x bin/proto_gate
python3 -B demo.py
GQ4_BIN="$PWD/bin/proto_gate" python3 -B -m unittest discover -s tests
~~~

데모는 저장한 원안 39에서 처음 반박되지 않은 수 8까지의 검사 순서를 출력한다. 최선이라는 보장은 없다. 같은 호스트에서 도구 체인을 1.100.1로 고정한 독립 빌드가 실행 파일과 바이트까지 일치했다. CI의 stable 빌드는 동작 검증에 쓴다.

## 무엇을 개선했나

[유도와 구현 규약](CONTRACT.md)에서 단조 점유 조건 아래 반복해서 탐색하던 공통 위협을 집합으로 계산했다. 뒤집기·중력·종국에는 별도 규칙을 적용했다. [동일 요청 재생](REPLAY.md)에서 1,188개 선택과 175,467개 구간을 보존했다. 순서 반전까지 고려하면 추가 증명 3,160회의 자료군별 누적 처리 시간이 기존의 1/35.9∼1/44.7로 줄었다. 엔진 전체의 가속률은 별도로 측정한다.

[첫 대국](ARENA.md)과 [최종 연결 대국](INTEGRATION.md)은 같은 개발용 개시 48개를 쓴다. 각 실행은 두 후보를 각각 원래 A1@64와 양 좌석에서 겨룬 192판이다. 최종 승점률은 GQ4 68.75%, GQ 43.75%였다. 차이 +25.00%p의 개시 단위 양측 95% 복원 표집 구간은 +15.63∼+34.38%p다. 이 차이는 반박 기능의 효과를 조사한다. 동일한 선택을 보존하는 최적화 자체의 효과는 위의 재생으로 판단한다. 기존 개발 이력의 처음 두 수를 공유하며 EXIT1 훈련 자료와의 중복은 미확인이다.

[논리 비용](LEDGER.md)에서 트리 요청, 캐시, CPU 대체, 실제 전방 행을 분해했다. [첫 GPU 시험](LIVE.md) 후 오델로와 중력 사목을 개선했다. 중단한 두 계측 실행을 기록하고 정산 시점을 고쳤다. [반복](RETEST.md)에서 동일 4수 경로의 서비스 합이 8.41% 감소했다. 8 ms 이내 완료는 3,834건에서 3,827건으로 줄었다. 지연 보장이 필요한 경로는 기존 설정을 유지한다.

[CLIPR 9환경 216판](HEADS.md)에서 이전 결정론 재훈련 모델을 시험했다. 두 표적을 함께 교정한 CC가 계열 균등 기준 +6.55%p였고 Hex에서는 −16.67%p였다. [방어 감사](OVERRIDE.md)에서 방문분포 밖의 18건 모두 유일 방어였음을 확인했다. 이번에는 새로 학습하지 않았고, 관측기는 피드백만 제공했다. 게임별 매개변수 탐색은 수행하지 않았다.

## 검증 경계

[기준 이력](https://github.com/cosmosapjw-quantum/quartz/commit/108994f8cc93ea4a69ae0cffda2ed64c8ed63ab7)과 [목표](../../THESIS.md)를 보존했다. 전체 엔진 승인에는 별도의 독립 자료가 필요하다. 패키지 커밋 15c8bdf2의 분리된 로컬 전체 tests/ 실행은 1,711건 통과, 16건 생략, 하위 검사 3건 통과였다. 전역 Ruff에서 과거 audit139.py 147행 파싱 실패 및 서식 불일치가 남았다. 원자료와 모델은 워크스테이션의 단계별 백업에 있고 저장소에는 실행기와 집계 및 해시를 실었다.
