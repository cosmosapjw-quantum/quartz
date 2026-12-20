# QUARTZ v1.3.0 연구에서 정식 배포까지

2026-12-20 KST · 계획 1 · 모든 실험 노드는 미착수다. [로컬 실행 프롬프트](HANDOFF_KO.md)와 [42개 노드별 실행 계약](NODES_KO.md)을 함께 사용한다. [DAG.json](DAG.json)이 선행 관계의 원본이다. 실험 결과는 별도 evidence 브랜치에 남긴다.

**최우선 질문** 같은 계산 예산에서 불확실한 루트 결정을 더 잘 내리게 하는가. 실제 사용자의 요청 시간을 지키면서 이 효과를 유지하는가. 그 탐색으로 얻은 자가대국이 다음 학습 세대를 개선하는가. 이 세 질문을 각각 검정한다.

## 기준과 감사에서 넘어온 문제

| 기준 | 식별자 |
|---|---|
| [v1.2.0](https://github.com/cosmosapjw-quantum/quartz/releases/tag/v1.2.0) | tag object `7be84ae0c6ec5ab6115cafd215372ded71c420dc` → `2cf67f9b14be72e47a03e8064bb44ad38b49ecad` |
| source tree / src/games | `938c625eaa6760ceb02ae44baf5a45142925b7f5` / `36d090d84773438951f7cb7b832c2a0d17d426d8` |
| [원 규격](../../../production/PRODUCTION_GATES_SPEC.json) | SHA-256 `88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c` |
| [Evidence](https://github.com/cosmosapjw-quantum/quartz/tree/6b5e39c087e3ac155cb41a7057f0ebf5df9a7d7b/runs/v12conv/attempt-7) | `6b5e39c087e3ac155cb41a7057f0ebf5df9a7d7b`. R 단계와 N00은 attempt-1까지 추적한다. |
| 배포 tar.gz / mcts_demo | `c78d3bc97fa0d3d388f15c37014c62583925879aae5b139bfd542adc6f141e31` / `d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e` |
| Combo171 / Gen2-174 | `724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8` / `a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca`. LOFGO 관측기 일체는 C01/bindings.json으로 확인한다. |

기존 연구 루트는 `$HOME/quantum/research/quartz_v12_convergence_20261215_run`이다. 이 아래 `scripts/`의 절대 경로, 구버전 인수, 승격·정리 부작용을 검토한다. 그대로 실행하지 않는다. 새 도구는 `tools/v13/` 및 `tests/`에 작성해 정확한 버전을 남긴다. 이전 실험은 재집계와 실패 재현에 쓴다. 새 표본의 결과로 산입하지 않는다.

| 감사 기준값 | 읽을 원자료와 위험 | v1.3 판정 |
|---|---|---|
| CPU 기본 명령어 −10.37%, 432 CPU 및 3,422 GPU 쌍 불일치 0 | C07/raw/cost, gpu*/trial.*/pairs.jsonl.gz. 다른 F 경로의 약 53%와 분리 | C07·V01에서 양 모델·캐시·전체 방문확률을 검증 |
| search 대국 3,456판, 7군 50.36%, 하한 49.35%. 같은 대국의 RC 수 55.70%가 RTT 8ms 초과 | G01/raw/direct192와 direct14.json. v1.1 상대. 동일 opening 재시도 합산 금지 | V01에서 호환성, G01에서 P8 동시 검정 |
| P8 저부하 7.746/7.528ms, 공유 8.620/약 9.41ms. 최악 1.62초 | C08/confirm/raw, C08/raw/d174b, C08/gates/compat. P8의 reserve 비교 252판 하한 45.41% | D01–03의 원인 개입 후 네 층 공동 승인. 측정 정의는 [DEADLINE](DEADLINE.md) 및 [ARENA](ARENA.md) |
| 1,512판·83,039상태·81 fits. 모든 head에서 Go·Connect4 가치 오차 증가, Fixed 대비 정책 CE 악화 | G02/raw/multi, fits.jsonl. 생성기 비교와 Gen0→2 구분 | [LEARNING](LEARNING.md)의 개발 및 독립 GPU 훈련, 채택과 기각 분리 |
| 배율 보정 오차 84.36→105.03μs | attempt-1/M01/raw/native3/kb.sqlite, attempt-7/M01/autosim.jsonl 및 M03/ablation.json | [RESEARCH](RESEARCH.md)의 부모별 재조합, 원생 이력·제거 실험 |
| 복구 사슬 누락 위험 | research.bundle의 v1.1 부모와 evidence.bundle 이후 journal, 별도 arrays 및 models | N00·A02·P02의 독립 복원 및 최종 ACK |

## 실행 구조

~~~mermaid
flowchart TD
    N["N00–01 원본·복원"] --> R["R01–10 수학과 검정 설계"]
    R --> C["C01–04 검증기·추적"]
    C --> X["C05 실험 어댑터"]
    C --> D["D01 지연 분해"]
    X --> T["D02–03 격리·복구"]
    D --> T
    D --> H["M01–02 비용·후보 검증"]
    X --> H
    X --> B["L01 표본 감사"]
    T --> M["M03 제어식"]
    H --> M
    B --> L["L02 구조 실험"]
    M --> L
    L --> E["M04 및 C06–08 파일럿"]
    E --> F["F01 봉인 및 V01 재시험"]
    F --> G["G01 공동 대국"]
    F --> K["G02 기존 리그"]
    F --> Q["G03 원 명제"]
    F --> U["L03–04 독립 훈련"]
    G --> Y["C09–10 재분석·패키지"]
    K --> Y
    Q --> Y
    U --> Y
    Y --> A["A01–02 감사·복원"]
    A --> P["P01–02 게시·검증"]
~~~

그림은 단계 묶음이다. 병합 전에는 JSON의 모든 부모를 확인한다. D01은 C04 뒤, M01은 C05 뒤 독립 실행 가능하다. 실제 GPU와 지연 측정은 지정된 공유 부하 이외에는 한 작업만 쓴다. 같은 시도 안에 후진 간선을 만들지 않는다. 실패하면 [운영 계약](OPERATIONS.md)에 따라 새 시도에서 원인 노드와 그 후손만 다시 실행한다. 각 본격 연구 회차에는 R01–R10 이후 C01–C10 전체 및 관련 분기를 실행한다. 결함 수정은 동일 회차의 재시도다. 정리 작업이나 같은 실험 복제를 새 연구 회차로 세지 않는다.

## 유지할 경계

- 매 턴 원 README·동결 P1–P4·Origin165–174·직전 배포와 이번 코드 diff를 검토한다. `drift.md`에 목표, 연결된 함수, 변형, 반례, 실제 검사, 판정, 다음 조치를 쓴다. 복사한 이전 한 줄로 처리하지 않는다. 수학적 controller만 행동·예산·정지를 결정한다. CPU 신경망은 관측값만 제공한다. teacher-student 증류 금지. 게임별 탐색 상수·Optuna·규칙 우회 금지. 추가 계수는 단위·유도 또는 공통 사전등록 근거와 제거 실험이 필요하다.
- [API 1.1](../../../production/v1.1.0/API_CONTRACT.md)과 [v1.2 동작](../../../production/v1.2.0/README.md)을 유지한다. 기본 search 및 request 기본 reserve 600μs를 바꾸지 않는다. **P8은 선택 요청 프로필**이다. v1.3의 필수 추가 관문으로 두 배포 모델과 고정 관측기에서 P8을 검증한다. QCN·Transformer·SE, LSTM·plastic CTM·CMM 후보는 실제 연구를 거치되 v1.3 확증의 모델과 관측기는 동결한다. 새로운 CPU observer 및 GPU 가중치의 정식 승격은 별도의 전체 승인 대상이다.
- 전 대국은 같은 pretrained evaluator 파일 또는 같은 Rapfi 평가기·가중치 SHA를 양측에 적용한다. 실제 호출 경로와 전처리를 검증한다. 엔진끼리의 승패나 새로운 모델 대 기존 모델의 승패로 controller 효과를 주장하지 않는다. F01 이전의 개발 대국도 이 조건을 지킨다.
- `src/games`는 `aa2e1332ad672907ab765244f3516be2a561b5a1`과 동일해야 한다. git diff뿐 아니라 미추적·무시 파일과 빌드에 소비된 실제 소스도 확인한다. `quartz_idea_foundry_skeleton.zip`과 `quartz_idea_foundry_skeleton.patch` 보존. 기존 규격과 과거 원본·실패 기록은 수정하지 않는다.

## 릴리스와 연구 주장의 분리

| 판정 묶음 | 충족 조건 |
|---|---|
| 기존 규격 | G_PROD_01–08, 51개 조항의 원 연산자와 숫자·타입, 5개 불변조건을 RC에서 전부 재검증한다. 과거 표를 복사하지 않는다. |
| 필수 운영 | D03 장애 격리, 기준선 및 RC 복구, API·고정 모델 일치, P0/P1 0, 부정 시험 통과, 유효 증거와 독립 재계산. |
| 필수 신규 P8 | 동일 확증 RC 대 v1.2.0, 두 모델 × 두 부하. 각 층 7군 점수 하한 **>0.48**, 각 lane 관측 p95 **≤8ms**와 초과율 상한 **≤0.05**. 후보 100ms 초과 0건. 오류·미종결·무단 대체 0건. 네 층의 전체 교집합으로만 승인한다. 상세 조건은 ARENA가 지배한다. |
| 필수 연구 실행 | G03·M01–04·L01–04의 실제 비교와 공개 가능한 음성·양성 결과. 기존 G_PROD_06의 다세대 및 개입 조건은 필수다. 성능 미확립 후보는 제거한 경로를 F01에서 고정한다. |
| 별도 과학적 주장 | 승률 우월성, P2·P3, 학습 효용·새 모델, AutoSim 자율 개선은 각각 별도 입증한다. 기각·미결은 해당 채택·주장을 막는다. 필수 게이트 미달이나 연구 미실행을 이 범주로 옮기면 안 된다. |

위 추가 조건은 이 계획에서 선택한 보수적 기준이다. 기존 규격에 소급하지 않는다. P8의 2%p 허용 손실은 v1.2 직접 비교와 같은 규모로 유지하고 경계 동률은 승인하지 않는다. 100ms 기준은 정상 확증 표본에서 긴 정지를 허용하지 않기 위한 관찰 기준이다. 무한 기간 보증으로 해석하지 않는다. 하나라도 충족하지 못하면 원인을 수리하고 공정한 새 시도로 이어간다.

**분석 계약** R01과 R10에서 검정의 종류와 모집단을 잠그고 C08 파일럿으로 규모를 정한 뒤 F01에서 최종 봉인한다. 원 규격의 95% 수치와 별개로 P8 결합 결정의 가족 오류 예산은 총 0.05다. k번째 새 확증의 배정은 `0.05/[k(k+1)]`이다. 결과를 확인한 뒤 반복 선택해도 한도 내에 있도록 실패·중단 시 번호를 되돌리지 않는다. 학습의 두 가지 연구 주장에는 별개의 가족 0.05를 같은 방식으로 회차에 배정하고 다시 절반씩 나눈다. 첫 회차의 주장별 0.0125에서 독립 49패널 중 33양성은 부호 검정 예시다. 산술평균 조건이나 전체 지표가 자동 충족되지는 않는다. 두 가족과 기존 규격을 통합한 95% 신뢰 수준을 주장하지 않는다. 표본 부족·시간 추세·모호한 종국은 불확실성으로 남긴다. 점수·지연 기준을 통과하더라도 우월성·학습 개선을 대신하지 않는다.

## 출하 전 확인할 세부사항

1. G_PROD_01–03에서 Joseph-RLS PSD, PlasticCTM, 관측기 격리, 정확 regret, AVX2/FMA, 두 clean archive의 bit identity를 검사한다. G_PROD_04의 기본 search p95 8ms, 12ms 초과 0, block0 초과 0, VRAM ≤4096 MiB와 P8 RTT는 별개로 계산한다. VRAM은 원 규격의 측정 범위를 유지하고 실제 8 GiB 장비 전체 사용량도 남긴다. G_PROD_05의 1,200 요청·TT pool·RSS·legacy·rollback 및 malformed 입력을 포함한다.
2. v1.2 고정 144 요청 × 기본/warm/cold, 36×8, 이전 parity 은행, 두 checkpoint의 GPU virtual clock을 다시 실행한다. `tools/release/{gpu_ab_v12,replay_v12,v12_evidence}.py`와 `tools/quartz174/`를 출발점으로 사용한다. 예상 행 수를 종국과 연결하고 실제 evaluator digest, 양측 방문확률·행동 mask·관점·TT hit·시뮬레이션·종국·실수 오차를 검증한다. 8/16/32/64 방문 구간과 실제 호출수·batch 수·동일 시간 비교를 분리한다. A/B-off CPU 명령어와 task-clock의 v1.2 대비 paired 비율, 개별 lane의 startup 제외 성능과 cold 결과를 따로 제공한다. TicTacToe와 Hex5 회귀를 재확인한다.
3. G_PROD_06의 직접 대국 외 별도 리그와 다세대를 유지한다. 기본 search 비교는 최소 기존 192색상쌍/lane, Gen2 및 독립 opening으로 v1.2와 재점검한다. 결과를 P8로 전용하지 않는다. G_PROD_07은 Origin168 `external168.py`의 open_spiel, pons, stockfish, gnugo, mohex, rapfi_search, rapfi_nnue, nn7을 각각 실제 호출한다. Othello6/8 각 500판, chess codec 500판과 Renju 305판을 원 규격대로 수행한다. 추가 설치 엔진도 탐지해 가능한 각 규칙·합법수·독립 진단에 사용한다. 버전·입출력과 지원하지 않는 규칙을 남긴다. 외부 출력을 훈련 타깃으로 쓰지 않는다.
4. G_PROD_08 전체 테스트·Foundry·historical replay 및 구 규격 공격 시험 14개를 그대로 검증한다. 새 음성 시험은 독립 suite로 시행한다. G_PROD_01–08의 조항별 증거에 source commit, binary, model, 조건, 측정 단위, N, raw 경로와 SHA, 산출 명령, 검산자와 독립 재계산을 결합한다. bool과 int 혼동, NaN, 누락, 빈 집합의 명목 통과, 부등호 바꾸기와 과거 SHA 대체를 반드시 거부한다.

**종료 규칙** A02까지는 RC_VERIFIED가 최대다. P01의 실제 공개와 P02 재다운로드·설치·복구·최종 이력 확인을 모두 마쳐야 RELEASE_VERIFIED다. 한 노드 종료, 계획 검사기 성공, 임시 배포 링크, 단순 build 성공은 종료 조건이 아니다.
