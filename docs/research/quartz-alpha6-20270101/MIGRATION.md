# 과거 소스와 수정된 체스 엔진의 지문 분리

[원본 및 현행 SHA-256 표](migration/manifest.json) · [구현](../../../tools/v13/a6_migration.py) · [회귀 시험](../../../tests/test_v13_a6_migration.py)

## 원인과 재현

07b28f51ad83d2cddcbd05e878081afaa2d90854의 발표 자료는 그 시점의 체스·MCTS 소스와 함께 고정되었다. eac879c1과 a71fa3c4에서 수정한 현행 구현은 판정·전송 의미가 다르다. 기존 평가기의 기본값을 바꾼 세 파일은 과거 엔진 번들의 소스 목록에 없었다.

체스 수정 뒤 DAG 검증은 이전 alpha.4 ZIP의 source drift 예외에서 멈췄다. 집중 시험 여섯 개 중 다섯 개가 실패했다. alpha.2·3·4의 각 배포본이 현행 Rust와 일치할 것을 요구한 세 건과, 과거 p0fix의 서버 지문이 현행 서버 파일과 일치할 것을 요구한 두 건이다. 과거 실행 기록에는 변경을 가하지 않았다.

## 읽기 계약

원본 커밋에서 Rust 네 파일과 검증 어댑터 다섯 개, 기존 시험 한 개의 실제 바이트를 보존했다. 이전의 모든 지문과 수정 소스의 지문을 쌍으로 고정한다. 저장한 열 개의 원본을 git show로 다시 대조했다. 자료 디렉터리의 .before 파일은 실행 경로에 넣지 않는다.

* 과거 증거를 읽는 곳만 historical_path를 명시적으로 사용한다. 대상 목록에 있는 파일은 원본, 현행, 목록 자체의 세 SHA-256 검사를 모두 통과해야 한다. 누락과 심볼릭 링크를 거부한다. 공용 digest는 바꾸지 않았다.
* 과거 DAG의 경로 이름과 원본 지문을 그대로 유지한다. deep_defense 시험은 양쪽 지문을 검증한 뒤 원래의 p0fix 비교를 실행한다. 해당 시험의 원문도 보존했다.
* 이전 배포본을 재구성할 때 공통 소스는 원래 148개 항목의 경로와 바이트를 모두 확인한다. 체스 변경 네 파일은 검증된 원본을 사용한다. 세 배포본 각각의 전체 소스를 실제 ZIP 항목과 대조했다.
* 현행 Rust를 실행하는 alpha.6은 현재 소스와 실험 증거를 별도 고정한다. 과거 기력·비용 판정을 새 엔진에 전이하지 않는다. 이후 소스 변경은 기존 증거와 구분해 다시 등록한다.

|배포본|소스 항목 일치|ZIP SHA-256|
|---|---:|---|
|1.3.0-alpha.2|148/148|96ce82a26406b72e1eae30f026ec0dd0b4c7549757a3c0c319e131ded2ead540|
|1.3.0-alpha.3|151/151|3499f84fe6074302956b128baaad69800a8f5e9616b09434f984b89d7663c841|
|1.3.0-alpha.4|154/154|a33e1bb32f65046ade1b2586c47f64c2bcb8675b741951dd21136d6c5231dbc5|

## 검산

수정 후 집중 시험 6개가 모두 통과했다. 이를 포함한 과거 방어·배포·DAG 회귀 시험 80개와 새 시험 13개가 통과했다. 별도 임시 사본에서 원본·현행·목록 파일을 각각 바꾸거나 제거하거나 같은 바이트의 심볼릭 링크로 바꾼 아홉 가지 경우를 모두 거부했다. alpha.5 DAG 153개 노드를 재검증했다. 이 검사는 새 엔진의 배포 승인을 뜻하지 않는다.

~~~bash
venv/bin/python -B -m tools.v13.a6_migration
venv/bin/python -B -m tools.v13.a5_plan --require integrated
venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_v13_{deep_defense,deep_plan,alpha_package,a3_package,a4_package,alpha_plan,a3_plan,a4_plan,a5_plan,a6_migration}.py
~~~
