# 2026-12-29 KST 첫 복구 진단

판정 **HOLD**. 이 문서는 현재까지의 개발용 결과를 기록한다. 정식 완료 노드는 [증거 브랜치 원장](https://github.com/cosmosapjw-quantum/quartz/tree/evidence/quartz-v1.3-recovery-20261229/runs/v13/recovery-v2)에서 확인한다. [진단 결과](https://github.com/cosmosapjw-quantum/quartz/tree/evidence/quartz-v1.3-recovery-20261229/runs/v13/recovery-20261229)는 C08·G01 또는 학습 확증에 사용하지 않는다.

## 검산 결과

- 기존 연구와 증거의 독립 복원에서 정규 파일 2,046개, 원장 159행, raw 체크포인트 519개, 서비스 모델 2개와 관측기 7개를 확인했다. 70개 절대 경로 링크의 내용은 복원본에서 상대 경로 대상으로 대조했다. SQLite integrity_check, Git fsck와 원장 바이트 대조가 통과했다. 과거 환경의 GPU 귀속은 별도다.
- 기존 일정 파일 14개를 조사했다. k9 shared 중단 기록 3개의 첫 100행 해시는 같다. 별개 독립 표본으로 합산할 수 없다. B01에서 전체 시작과 재노출 계정을 복원하기 전에는 다음 k를 확정할 수 없다.
- k9 체스에 경험적 요청 수를 독립 복원추출하고 d|n을 Binomial(n,0.02)로 놓으면 B=1,800에서 로그 오목성의 필요조건은 합계 5376.41646 이상이다. 기대값은 4335.1875이고 지수 Markov 상계는 1.981×10⁻²⁷이다. 이 모형에서 과거 99.81%를 지지할 수 없다.
- k4 과거 4개 층을 3라운드 단위로 묶어 B=900, seed=20261229, 가정한 요청당 치명 사건률 10⁻⁷에서 10,000회 공동 모의했다. 경험적 초과 패턴은 8,246회, 2% 독립 및 0/4% 군집 대안은 각각 0회 통과했다. 점수를 0.5에 맞춘 조건부 민감도이며 저부하 위반은 그대로다. 0회 관찰은 확률 0의 증명이 아니다.
- 기존 학습 자료에 전체 대국 배제 규칙을 적용한 결과 L02 a4는 90개 중 35개, L03 a9는 72개 중 24개 셀이 고갈됐다. 두 Othello와 체스가 양쪽에서 고갈됐고 L02의 일부 TicTacToe도 고갈됐다. 원본 회귀 분기는 제거했다. 새 개시·상태 분리 설계를 실제로 재생성해야 한다.
- MathHarness 진단은 teacher 행 309개를 제외하고 물리 signature 479개 중 다중 연산자 116개에 credit을 나눴다. 32석은 현 가중치로 8개 연산자 각각 4석이다. 전체 철회 alias 대조가 남았다. AutoSim 0.1.2 원생 CLI에 고정 에이전트를 붙인 실행을 재현했다. 다음 변이를 적응적으로 선택하는 인과효과는 미확인이다.

## 런타임과 반증

- Linux AF_UNIX 비차단 연결, deadline에 종속된 mutex와 cache commit 직전 검사, 설정 응답 순서와 희소 메모리 잠금을 수정했다. 변경 전 첫 장애 진단에서는 부분 응답 거부까지 101.08ms가 걸렸다. 단순한 allocator 환경 변경도 16MiB 한도를 해결하지 못했다. 설정 응답 뒤 별도 동기화만 적용한 세 번의 80쌍 시험은 21.65, 21.12, 18.65MiB로 모두 실패했다.
- 최종 개발용 바이너리 SHA-256은 `5d6cb7ca782a3a4853673a508b5b0680581dd3e179a9f72c7e53c63bd321b3b5`이다. 같은 계측으로 단일 scripted worker 장애 21개씩 3회, 각 80개 오류·복구 쌍을 검사했다. RSS 증가는 6.824, 6.848, 6.852MiB였고 FD 증가는 0이었다. 부분 프레임 응답 거부는 85.30, 85.24, 85.20ms였다. 실제 다중 GPU peer의 자원 회수와 장시간 지연 보장은 남는다.
- Rust 기본 942 통과, idea-foundry 983 통과, 각 89 ignored다. 두 구성 모두 release·locked·offline의 mcts_demo와 테스트 스레드 4개를 사용했다. 초기 개발 빌드에서 기본 병렬도의 4개 실패도 별도 보존했다. Python 표적 검사 123개와 구 계획 검사 14개가 통과했다. 전체 C06은 별도다.
- 현재 RTX 3070 Ti 8192MiB, driver 620.73.04에서 독립 추출한 v1.2.0 및 개발용 v1.3.0의 실제 GPU smoke를 Combo171과 Gen2-174로 각각 수행했다. 첫 9-lane 시도는 복원된 168 데이터 경로 미지정으로 실패했고 경로를 지정한 후 두 모델 모두 tier 1·12·48 CUDA graph 대조가 완료됐다. 최대 절대 차이는 각각 1.0431×10⁻⁶, 9.8348×10⁻⁷이었다. GPU tier 비교는 기존 parity 도구를 사용했다. 단일 요청 및 그래프 일치는 전체 배포 스택의 동일성, 꼬리 지연과 대국 강도를 입증하지 않는다.

## 개발 전용 재현

```bash
# 인계 문서의 R, T, P를 사용한다.
RAW=/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw
BIN="$T/cargo/release/mcts_demo"
"$P" -B -m tools.v13.recovery_diagnostic "$RAW" "$R"
"$P" -B -m tools.v13.learning_guard "$RAW"
"$P" -B -m tools.v13.claims_diagnostic "$R/attempt-1/M02/raw/v13_gpu_cost.npz" --candidate "$BIN" --reference "$T/isolated/ref/rc-v12" --v12-failure
QUARTZ_PROBE="$BIN" QUARTZ_LEARNING_PROBE="$BIN" QUARTZ_V13_BIN="$BIN" QUARTZ_BIN="$BIN" CUDA_VISIBLE_DEVICES="" "$P" -B -m pytest -p no:cacheprovider -q tests/test_v110_contract.py tests/test_v12_evidence.py tests/test_v13_deadline.py tests/test_v13_harness.py tests/test_v13_repair*.py
```

실제 학습 진단은 GPU 사용권 아래 `python -B -m tools.v13.gpu_recovery RAW NEW_DIRECTORY`로 수행한다. 기존 L02 a4 패널 2개, 공통 seed 2개, 생성기 2개, SE 유무, 고정 covdir와 Transformer로 총 16개 학습을 설계했다. 평가 자료에 노출된 게임을 제외하고 lane별 상태 수를 맞춘다. 고갈되지 않은 다섯 lane은 네 게임군을 나타낸다. 기존 생성 자료를 사용하므로 새 Rust 실행 파일의 생성 효과는 미검증이다. 실제 완료 수와 평가 결과는 증거 브랜치의 원자료를 따른다.
