# A7 · 1000점 상대와의 오프라인 시험

실제 인간 대국은 0건이다. 아래는 수집기와 합성 자료 검증 결과다. 사용자가 풀을 지정하지 않아 A6의 직접 대국 목표를 **등록 시 Lichess Rapid 비잠정 1000점인 참가자, 10분 무증분, 오프라인 표준 체스**로 구체화했다. 8 ply 지정 개시 뒤 양색을 한 번씩 대국한다. 이 개시 분포와 참가자 모집 방법까지 포함한 조건부 목표다. 사이트 전체의 정규 래피드 판정이나 FIDE 환산에는 별도 자료가 필요하다.

[Lichess의 등급 설명](https://lichess.org/page/rating-systems)은 서로 다른 모집단 간 숫자 비교의 한계를 설명한다. [FAQ](https://lichess.org/faq)는 예상 시간 600초를 Rapid로 분류하고 잠정 등급을 물음표로 표시한다. [Maia 연구](https://arxiv.org/abs/2006.01855)의 사람 착수 예측과 [제작진의 실행 지침](https://github.com/CSSLab/maia-chess#how-to-run-maia)을 검토했다. 특정 점수대에서 가장 흔한 수를 고르는 모델이 그 점수대 사람보다 강할 수 있으므로 상대 모델의 파일명과 훈련 등급을 사람 승점 데이터로 사용하지 않는다. 사람끼리 둔 공개 PGN에는 이 후보와의 직접 대국이 없다.

## 해석과 표본 수

각 사람의 두 대국 평균 승점 X를 한 단위로 삼는다. A6의 [직접 시험](../quartz-alpha6-20270101/TARGET.md)과 [혼합식](../quartz-alpha6-20270101/PANEL.md)을 그대로 사용한다. 기회 k에서 양쪽 꼬리 각각의 위험은 0.05/[2k(k+1)]이다. 표본마다 이전 결과를 조건으로 한 기대값에 대한 가정이 필요하다. 부적절한 모집, 개시 사후 선택, 훈련 자료 노출, 실패한 시도 삭제에 대한 통계적 보장은 없다.

최신 시도의 하한이 0.5보다 클 때 human_1000이 참이다. 이는 지정 집단보다 우세하다는 조건부 근거다. 구간이 0.5를 포함하면 동등성도 우세도 확정할 수 없다. performance_index는 승점 p의 단조 좌표 1000 + 400 log10(p/(1−p))다. 0.5에서만 정확히 1000이고, 부근의 기울기를 실제 Glicko-2로 보정하지 않았다. 영점 또는 전승에서 무한인 끝점은 null로 쓴다. human_elo는 항상 null이다.

첫 시도에서 X가 0 또는 1뿐이고 평균을 표와 정확히 맞추는 경우, 경계 80을 처음 넘는 온전한 비율 묶음을 직접 계산했다. 각 혼합 인자의 로그가 X에 대해 오목하므로 같은 평균과 표본 수에서 0과 1만 쓰는 배열은 중간 승점이 섞인 배열의 보수적 하한을 준다. 이 표는 검정력 계산이나 모집 인원 보장이 아니다.

|실현 승점|사람 수|대국 수|
|---|---:|---:|
|1.00|8|16|
|0.75|44|88|
|0.65|160|320|
|0.60|330|660|
|0.55|1480|2960|

## 입력과 보관

독립 관리자가 참가자 동의, 실제 인간 여부, 비잠정 등급, 모집 순서, 개시 노출, 후보 체크포인트와 실행 환경, 대국 시계와 판정을 원자료로 확인한다. 신원과 원본 증빙은 별도 비공개로 보관한다. 지문만으로는 관리자의 신원, 실제 대국, 등록 시점을 확인할 수 없다. 대국 수집은 외부 계정이나 사이트에 접속하지 않는다.

캠페인 JSON의 spec은 game=chess, pool=lichess/rapid, target=1000, rules=offline-standard-8ply-v1, clock=600+0, period=YYYY-MM-DD/YYYY-MM-DD(양끝 포함), sampling=모집 및 개시 추출 규약이다. exclusions는 사전 고정한 전체 훈련·평가 개시 지문 목록이다. A6 훈련기의 dev_replay.fingerprint와 같은 UCI 수열 지문으로 검사한다. 같은 국면으로 전치되는 다른 수열은 추가로 사람이 대조해야 한다. 이력 중 노출 목록을 바꾸면 기존 지문이 깨지므로 처음부터 캠페인 전체의 후보와 개시를 동결한다.

attempts는 시간순 배열이다. 각 항목은 candidate(가중치 SHA-256), roster, results로 이뤄진다. roster의 항목은 opponent(비식별 지문), moves(8개 UCI 문자열), rating(정수 1000), human·established·consent(각각 true), attestation(해당 검증 자료의 SHA-256)이다. 등록 때와 무효 시도는 results=null을 쓴다. 완주한 시도는 명단 순서로 [후보 백 PGN 문자열, 후보 흑 PGN 문자열]의 배열을 넣는다. 편의상 정해진 배열 순서가 실제 대국 순서를 정하지는 않는다. 선후 순서는 등록 전에 무작위 배정한다.

지원하는 PGN은 LF 줄바꿈과 정확한 SAN을 쓴다. Event는 Quartz rapid, Site는 Offline, Date는 YYYY.MM.DD, Round는 1부터 센 시도 번호, White와 Black은 양쪽 지문, TimeControl은 600+0, Result는 승무패, Termination은 normal 또는 time forfeit다. 8 ply 후부터 매 착수 직후 {[%clk 0:09:59.123]}처럼 남은 시간을 기록한다. 수순과 필수 태그, 양색, 좌석별 시계 단조성, 자동 종국과 시간패 방향을 검사한다. 중도 기권·합의 무승부·시간 초과의 실재 여부와 특수한 데드 포지션 판정에는 독립 심판이 필요하다. 예제 생성은 [합성 시험](../../../tests/test_v13_a7_rapid.py)의 campaign과 game을 참조한다.

```bash
# 대상 venv와 chess 1.11.2에서, 관리자가 등록 전과 결과 확정 뒤 각각 실행한다.
python -m quartz.chess_rapid campaign.json
# witness 배열만 별도 파일에 보관한다. 이전 봉인과 등록 지문이 일치하는지 독립 확인한다.
# 외부 보관자가 확정한 모델, 명세와 최종 영수증을 사용한다.
quartz-eval --human campaign.json witness.json --candidate "$MODEL" --spec "$SPEC" --receipt "$RECEIPT" --excluded exposed.json
```

사전 등록의 마지막 receipt는 results=null을 둔 임시 계산이다. 등록 시 registration을 고정하고 완료 또는 무효 처리 후에만 receipt를 확정한다. 외부 검증자는 독립 보관된 최신 지문으로 재생한다. Python API는 quartz.evaluation.evaluate_human이며 마지막 시도가 무효이면 판정을 거부한다. 기존 A6 평가기는 그대로 재생 가능하다. 이 검증기는 외부 상대 전환이나 챔피언 승격을 스스로 실행하지 않는다.
