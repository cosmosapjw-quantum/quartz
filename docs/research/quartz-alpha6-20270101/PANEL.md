# 동결 상대 세 팀을 기준으로 한 QUARTZ 내부 Elo

[평가기](../../../quartz/panel_elo.py) · [재현 시험](../../../tests/test_v13_a6_panel.py) · [이전 직접 비교](../quartz-alpha5-20270101/ELO.md) · [실험 등록](PROTOCOL.md)

## GitHub 원전과 동작 복원

GitHub에서 각 커밋의 파일을 읽고 사용자 장비의 Git 객체 지문과 대조했다.

|시점|원전과 확인 내용|
|---|---|
|최초 커밋 [15f3a198의 3인 대국](https://github.com/cosmosapjw-quantum/quartz/blob/15f3a1986a00d548d3da56dab8233b336e931aee/quartz/alphazero_train.py#L4674-L4701)|current, best, random_rollout 사이의 세 쌍으로 Glicko-2를 갱신했다. [재중심화](https://github.com/cosmosapjw-quantum/quartz/blob/15f3a1986a00d548d3da56dab8233b336e931aee/quartz/alphazero_train.py#L4559-L4566)는 무작위 상대의 점수에서 1000을 뺀 값의 절댓값이 1보다 크면 전원에게서 그 차를 뺐다.|
|같은 시점의 [ChampionTracker](https://github.com/cosmosapjw-quantum/quartz/blob/15f3a1986a00d548d3da56dab8233b336e931aee/quartz/evaluation.py#L767-L785)|초기 gen_0부터 승격 때마다 직전 모델 ID를 bridge에 보관했다. 이 기록만으로 매회 gen_0와 직접 대국했다고 결론내릴 수 없다.|
|[05f5fffc의 평가기](https://github.com/cosmosapjw-quantum/quartz/blob/05f5fffcf4c6a8561a97d678e48f710d72deb089/quartz/evaluation.py#L207-L226)|오목용 기본표는 random=0, UCT=200을 썼다. 같은 커밋의 [3인 대국](https://github.com/cosmosapjw-quantum/quartz/blob/05f5fffcf4c6a8561a97d678e48f710d72deb089/quartz/arena_runtime.py#L720-L749)은 여전히 random=1000을 썼다.|
|[aa2e1332의 3인 대국](https://github.com/cosmosapjw-quantum/quartz/blob/aa2e1332ad672907ab765244f3516be2a561b5a1/quartz/arena_runtime.py#L733-L765)|3인 BT 적합은 평균 0이다. [학습 평가기](https://github.com/cosmosapjw-quantum/quartz/blob/aa2e1332ad672907ab765244f3516be2a561b5a1/quartz/evaluation.py#L1334-L1339)는 gen_0을 기준으로 하고 [후보와 챔피언 결과](https://github.com/cosmosapjw-quantum/quartz/blob/aa2e1332ad672907ab765244f3516be2a561b5a1/quartz/evaluation.py#L1551-L1563)를 누적했다.|
|[7c837eac의 A5](https://github.com/cosmosapjw-quantum/quartz/blob/7c837eace047ced71037519086efba07cbbf21d8/tools/v13/a5_elo.py#L106-L135)|좌석을 바꾼 한 쌍을 표본 단위로 삼고 순차 하한과 상한을 붙였다. 전승 시 유한한 점추정치를 만들어내지 않았다.|

최초 커밋의 Glicko2System.deflation_adjust 함수만 추출해 실행했다. (무작위, 최강, 후보) 입력 (1200,1300,1270)과 (740,840,810)의 결과가 모두 (1000,1100,1070)이었다. (999.5,1099.5,1069.5)는 그대로였다. 이 이동은 상대 간 격차를 보존하므로 상대의 실력 변화나 표본 선택 편향을 교정하지 않는다. 최초 구현의 빈 칸 무작위 배치와 일렬 승리 종료 검사는 체스 합법수 생성기로 쓰지 않는다.

## 추정량과 불변량

게임, 규칙, 정보 공개, 시간 또는 계산량, 개시 분포와 각 에이전트의 실행 정체성을 동결한다. 세 역할은 균등 합법수 무작위 정책, 초기 모델, 이번 캠페인 시작 시 고정한 과거 대표 모델이다. 대표 모델 선정 과정과 검증된 챔피언 여부를 명시한다. 이번 G1은 동결 비교군이다. 이후의 현 챔피언이나 대조군은 rolling으로 별도 보고한다. rolling이 동결 상대 중 하나와 같으면 그 결과를 참조하고 같은 대국을 두 번 세지 않는다.

후보 관점으로 환산한 한 판의 승점을 \(s_{ias}\in\{0,1/2,1\}\)라 하자. \(i\)는 개시 묶음, \(a\)는 세 동결 상대, \(s\)는 후보 좌석이다. 정의한 상대 혼합에서의 기대 승점과 내부 Elo 차는 다음과 같다.

~~~math
X_i=\frac{1}{6}\sum_{a=1}^3\sum_{s=1}^2 s_{ias},
\quad p=E[X_i],
\quad D(p)=400\log_{10}\frac{p}{1-p}.
~~~

표본평균에 D를 적용한다. 세 개별 Elo의 산술평균은 쓰지 않는다. 균등 좌석과 균등 상대가 평가 대상이므로 상대별 대국 빈도를 사후 조절할 수 없다. 한정된 2인 상보적 승점 게임에 적용하며, 게임 간 등급을 더하지 않는다. D는 이 고정 혼합에 대한 상대 성능 지수다. 전이성이 성립하지 않는 대국에서도 정의된다. D 자체의 유한 표본 불편성은 주장하지 않는다.

* 실력이 그대로면 동일한 추출 규약에서 \(E[\bar X]\)가 유지된다. 누적 세대 수, 순서, 가상 승패, 이동 챔피언 교체로 발생하는 원점 이동이 없다. 엔진이나 개시 분포가 바뀌면 별도 panel_id를 사용한다. 선언한 지문에 실제 가중치·엔진·예산 변경을 반영할 책임은 실행기에 있다.
* 승점 (1, 0.5, 0.5)와 (1, 1, 0)은 모두 +120.412점이다. 후자는 특정 상대에게 전패한다. by_anchor의 세 전적과 구간을 반드시 함께 본다. 전승·전패이면 saturated로 표시하고 유한 점수 대신 null과 방향을 기록한다. 이는 실력 수렴의 증거가 될 수 없다.
* 동일 개시에서 후보 L과 R을 비교할 때 \(Y_i=(1+X_{Li}-X_{Ri})/2\)를 쓰면 \(0\le Y_i\le1\)이고 \(2E[Y_i]-1=p_L-p_R\)이다. compare_panels는 이 승점 차와 구간을 반환한다. 개시를 공유한 두 후보 사이의 의존성을 보존한다. 후보끼리 직접 둔 대국과 각 후보가 세 참조 상대에게 둔 대국은 서로 다른 비교다.

## 순차 구간과 노출 통제

A5의 \(M_n(q)\)를 \(X_i\)와 \(1-X_i\)에 각각 적용한다. 분모는 직접 대국에서 4, 혼합에서 12, 두 후보 비교에서 24다. 각 완성 묶음 안에서 대국들의 독립성을 가정하지 않는다. \(E[X_i\mid\mathcal F_{i-1}]\le q\)라면 \(1+2^{-j}(X_i/q-1)\)의 조건부 평균이 1 이하다. 이 인수의 곱을 \(j=0,\ldots,52\)에 대해 \(2^{-j-1}\) 비중으로 더하면 초기값이 1 이하인 음이 아닌 초마팅게일을 얻는다. 53항은 이진64 유효 정밀도에 맞췄다. 로그 합과 이분법을 사용한다.

한 시도에서 후보 두 개 각각의 패널, 세 직접 비교, rolling과 두 후보의 대응 차까지 총 11개를 미리 배정한다. 한 게임·프로토콜·캠페인에서 시도 \(k\ge1\)의 한 방향 한 통계량에 할당하는 위험은 \(0.05/[2\cdot11k(k+1)]\)이다. 초마팅게일 최대 부등식과 합집합 부등식으로 반복 관측 전체의 오류확률 상한이 0.05가 된다. 이는 보고 규약이다. K, 정규화 강도, 가상 승수나 게임별 피팅은 없다. 여러 독립 연구에서 가장 좋은 결과만 채택하는 경우까지 보장하지 않는다.

동결 후보별 조건부 평균이 고정이라는 추출 조건을 충족해야 공통 평균 구간으로 읽을 수 있다. 불리한 미완료 대국 제거, 임의 개시 재선택, 유한 모집단의 비복원 추출, 모델 선택에 사용한 개시 재활용은 별도 정당화가 필요하다. 여섯 판 중 한 판만 없어도 해당 개시를 몰래 제거할 수 없다. 등록한 평가가 무효라면 해당 순번에 rows=null을 남긴다. 등록 전에 생성한 개시 해시와 registration 지문을 독립 보존하고 캠페인 재생 결과와 교차 확인한다. 재생 함수는 순번, 중복, 완전한 앞부분과 해시 연결을 검사한다. 자체 해시만으로 사전등록 시점이나 자료 분리 여부를 입증할 수 없다.

## 1000의 의미

내부 대국의 차이 모형은 \(R_i\mapsto R_i+c\)에 불변이다. 내부 관측을 그대로 두고도 사람 1000에 대한 위치를 바꿀 수 있다. 동결 대국 자료는 사람 집단과 연결되지 않으므로 그 위치를 식별하지 못한다. 최초 무작위 상대의 1000, G0 대비 +1000, 고정 혼합 대비 +1000, 사람 1000은 서로 다른 수치다. 이번 지수에서 +1000은 평균 승점 0.9968476908을 뜻한다. 첫 시도에서 완전 전승만으로 이 하한을 넘기는 수치 예제는 2,362개 개시에서 +999.944, 2,363개에서 +1000.018이다. 후자는 14,178판이며 사람 1000 인증에 필요한 판수로 해석할 근거가 없다.

사람 1000의 의미를 쓰려면 대상 모집단·시점·시간 규약에서 그 등급의 실제 사람 상대와 균형 대국으로 승점을 검증해야 한다. 패널 출력의 human_elo는 null이고 human_1000과 crossed는 항상 false다. 내부 포화나 전력 향상을 근거로 인간 등급 전환을 승인하지 않는다.

## 실행과 검증

~~~bash
venv/bin/python -B -m quartz.panel_elo diagnostic.json
venv/bin/python -B -m quartz.panel_elo --campaign ledger.json
venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_a6_panel.py
~~~

진단은 game, protocol, candidate, anchors, rows를 받고 checkpoint와 rolling은 선택이다. anchors 키는 random, initial, incumbent다. 개별 행은 game, protocol, opening, first, second, score_first로 고정한다. 캠페인의 최상위 입력은 game, protocol, anchors, attempts다. 각 attempt는 checkpoint, candidate, openings, rows와 선택 항목 rolling을 갖는다. 게임 이름을 제외하고 캠페인의 프로토콜·모델·개시는 소문자 SHA-256이다. 개시마다 모든 고정 상대와 두 좌석을 완성한다. 별개 rolling이 있다면 그 상대와도 양 좌석을 완성한다.

원격 Linux CPython 3.12에서 테스트 40개 통과. 가능한 729개 여섯 판 승무패 조합이 13개 격자점을 모두 생성했다. Decimal 70자리로 세 격자의 각 단일 값과 추가 전승 관측에 대해 세 귀무확률에서 혼합값을 교차 검산했다. 개시 안에서 완전히 종속되는 공정 이진 결과의 최초 경계 통과를 30개 개시까지 경로 수로 정확히 집계해 한 방향 위험 한계 안임을 확인했다. 이 유한 검산은 위의 조건부 평균 증명과 실제 실행기 자료 감사의 범위를 대체하지 않는다.
