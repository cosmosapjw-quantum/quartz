# P1 · 계산량을 맞춘 CPU 연장의 순차 배정

2027-01-01 KST · [재생 코드](../../../tools/v13/paid_cpu.py) · [판정과 마스크](CPU.json) · [부정 검사](../../../tests/test_v13_paid_cpu.py) · [48회](BURST.json) · [160회](MATCHED.json)

**사후 연구다.** 두 평가기에서 순서 민감도가 작은 대조는 $1-Q^2$였다. 이 점수는 루트 가치의 절대값만 쓴다. CLIPR 재진입의 우위와 게임 계열 간 전이는 미확정이다. 확인 표본을 새로 만들거나 GPU를 추가 호출하지 않고 이미 기록한 두 CPU 분기를 재생했다.

## 자료와 판정

각 환경의 새 8칸 개발 패널에서 순번 192∼255를 사용했다. 오델로 6, 오델로 8, 중력 사목, Hex 5, 오목 7 순으로 한 국면씩 교대로 제시하고 역순에서도 같은 절차를 처음부터 실시했다. 두 평가기는 같은 320개 국면을 공유한다. 48회에 도달한 기록만으로 266건을 선정했다. 나머지 54건은 양 실행에서 16회 자동 종료, 동일 응답, 총후회 0이었다. 적격 건수는 사전 집계했다.

48회와 160회 실행의 소스 변형과 바이너리는 다르다. 두 장부의 CPU 조건에서 평가기·관측기·국면 순번, 최초 평가 키와 비용이 일치함을 확인했다. 동일한 중간 트리의 48회 시점 상태를 160회 실행 중 별도로 캡처하지 않았다. 따라서 다음 계산량은 트리 보존 연장의 예상 장부다. 각각 독립 실행한 단기와 장기의 실측 시간을 더하지 않았다.

- 연장 133건에 건당 112회를 추가한다. 정책당 $54\times16+266\times48+133\times112=28528$회이며 320호출, 실제 2,204행, 3,840슬롯이다. 같은 연장 수에서 운영 시간과 정책 판단 비용은 달라질 수 있다.
- [기존 삼목 84건](../../../tools/v13/jan_ttt.json)의 보정표를 그대로 썼다. 48회 결과와 현재 착수열·합법 수만 노출하고 연장한 국면의 행동 변화 여부를 두 쌍 뒤부터 반영했다. 이득과 미선택 정답은 배정기에 전달하지 않았다. 명시적인 게임 식별자는 없다. 합법 수 개수와 수순 길이만으로도 게임 간 차이를 포착할 수 있다.
- $-1\le Y\le1$이고 $Q=E[Y\mid X]$라면 $\mathrm{Var}(Y\mid X)=E[Y^2\mid X]-Q^2\le1-Q^2$다. 무승부가 가능한 게임에서 등호는 보장되지 않는다. 실제 $Q$는 단기 검색의 루트 추정값이며 보정된 조건부 기댓값이라는 가정도 검증되지 않았다. 이 대조의 점수는 이득 예측의 대리량이다.
- 같은 [기회비용 계산](../quartz-20270101/MATH.md)에서 점수만 바꾸고 스캔이나 결과에 대한 재보정을 하지 않았다. 균등 비복원 배정은 266건 중 133건을 구매한다. [부분집합 계수](../quartz-20270101/CONDITIONAL.md)로 총후회의 정확한 분포를 계산했다. 48자리 십진 계산으로 정렬한 보정 표본의 부분합과 Bellman 차이를 계산하여 두 순서와 두 평가기의 $1-Q^2$ 결정 1,064건 전부 및 독립 조합 계산의 기준 분포를 재현했다.

## 결과

총후회가 낮을수록 좋다. 원순서와 역순은 같은 결과 행을 재사용한다.

| 방식 | Gen2 원순서 | Gen2 역순 | Combo 원순서 | Combo 역순 |
|---|---:|---:|---:|---:|
| 균등 배정 기댓값 | 18 | 18 | 21.5 | 21.5 |
| 교대 | 16 | 20 | 21 | 22 |
| 방문 격차 | 20 | 18 | 24 | 25 |
| 무피드백 | 14 | 17 | 15 | 25 |
| 우도만 | 16 | 19 | 17 | 25 |
| 재진입 | 12 | 17 | 13 | 24 |
| 상대순위 | 11 | 12 | 22 | 18 |
| $1-Q^2$ | 12 | 12 | 14 | 12 |

모두 단기면 Gen2 26, Combo 32다. 모두 장기면 10, 11이다. 연장으로 엄밀히 개선된 국면은 각각 9개와 12개였고 악화된 국면은 관측되지 않았다. 따라서 이 표본에서 사후 최저는 모두 장기인 경우와 같다. 두 평가기 모두 개선이 오델로와 Hex에 한정됐다. 다른 두 계열에서 국면을 정밀하게 골랐다는 증거가 없다.

$1-Q^2$의 환경별 실제 구매 수를 맞춘 뒤 그 환경 안에서만 균등 무작위 추출하는 대조와 비교하면 Gen2의 원순서·역순에서 각각 5.323, 5.398, Combo에서 6.585, 8.700만큼 기대 총후회가 줄었다. 이 비교는 관측된 구매 수를 이미 알고 한다. 고정된 게임별 구매 규칙으로 해석할 수 없다. 원순서 Combo에서 재진입 총후회 13은 $1-Q^2$의 14보다 좋았지만 계열 균등 후회는 0.03125 대 0.02930으로 역전했다. 다음 반증은 사전에 고정한 새 국면의 동일 트리 48→160 연장이고, 가격이 드는 GPU 평가도 별도로 비교해야 한다.

## 재현

사용자 장비의 paid01 아래 panel, burst, matched 장부와 아래 protocol.txt를 넣은 새 출력 디렉터리가 필요하다. 결과 파일의 tail은 고정된 균등 추출 시 해당 총후회 이하인 부분집합 비중이다. 여러 대조의 사후 선택과 표본 공유를 반영한 유의확률은 아니다.

~~~bash
./venv/bin/python -B -m tools.v13.paid_cpu "$DEST" > "$DEST/CPU.json"
./venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_paid_cpu.py
~~~

~~~text
Post-hoc, before observing individual score performance. Frozen 84 TicTacToe calibration, no scan. Compare alternate, gap, static, likelihood, reopen, rank and 1-root_value^2 via the same opportunity price rule on the 48 vs 160 CPU branches. Pooled 133 purchases from 266 eligible, same five environments interleaved at increasing native panel index (192..255), reverse the full order as sensitivity. Include all 54 automatic exits in work and loss. Assess exact uniform total-quota subset expectation and exact tails, family and lane comparisons, equal per-environment counts in expectation at each policy's realized allocation (not a new live policy), and retained-CPU benefit vs whole-game effects. Do not change feature or policy design based on outputs.
~~~
