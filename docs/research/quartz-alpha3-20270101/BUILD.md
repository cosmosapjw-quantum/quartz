# A3BUILD · 보관 소스와 실행 사본의 분리

[검사기](../../../tools/v13/a3_build.py) · [회귀 검사](../../../tests/test_v13_a3_build.py) · [공개 워크플로](../../../.github/workflows/quartz-alpha3-global.yml) · [이전 재현 조건](../quartz-joint-20270101/CI.md)

[alpha.2 기준 실행](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53120347156)의 Rust 테스트와 real-loop는 성공했고 Python 작업은 Ruff에서 실패했다. 원래 tests-gate.yml은 이전 세 계획의 해시 검사 대상이다. 원본과 검증기를 보존하고 독립 워크플로를 추가했다. 이전 전역 검사는 기존 서식 오류로 실패한다. 아래 검사는 그 실패를 성공으로 처리하지 않는다.

## 어떤 사본을 확인했는가

기준 커밋은 2f56a18e9c3d23584c458ba7703f1c51f4944c38이다. 기존 Ruff 범위에서 Git이 추적하는 Python 파일 1,980개를 임시 트리로 복사했다. CPython 3.12에서 유효한 audit139.py의 147행은 Ruff 0.15.22가 세미콜론 다음의 match 대입을 복합문으로 읽었다. 정확한 원본 해시가 일치할 때만 사본에서 줄을 나눈다.

첫 AST 대조에서는 Ruff가 보관 파일 네 개의 문서 문자열 내부 공백을 바꿨다. 해당 사본에서 멀티라인 문자열을 동일한 값을 가진 이스케이프 표기로 변환했다. 1,487개 사본의 서식이 바뀌었다. 1,980개 모두 재검사와 컴파일을 통과했고 위치 정보를 뺀 Python AST는 원본과 일치했다. 이 비교는 행 번호, traceback, inspect.getsource 또는 자체 파일을 읽는 코드의 동치까지 보장하지 않는다. 원본 소스에서 실제 테스트를 실행한다. 기준 이후 새로 추가되거나 변경된 Python 파일은 사본에 서식 변경이 하나라도 필요하면 실패한다.

## 시험 환경과 범위

전체 Git 이력을 확보한다. 공개 작업은 Cargo로 release 엔진을 빌드하고 alpha.2 ZIP에서 체스·틱택토·오목 Plastic CTM을 읽는다. 세 모델의 SHA-256은 개발 호스트 원본과 대조했다. pytest 수집 시 기기 경로만 이 사본으로 연결한다. 최초 독립 실행에서 틱택토와 오목을 함께 참조하는 deadline 모듈의 경로 연결이 누락되어 7개 테스트가 실패했다. 해당 모듈과 인접 오목 파일명을 복구했다.

AutoSim 원자료 cost.npz는 로컬 전용이다. 공개 작업에서 분리한 항목은 tests/test_v13_red_repro.py의 test_c01_autosim_08508_failure_detected 한 건이다. 분리 목록이 달라지면 공개 작업이 실패한다. 로컬 full은 원본 자료 SHA-256 확인 후 이 항목까지 포함한다. 원본 워크플로, 테스트 소스, 과거 모델 및 비공개 원자료는 변경하지 않는다.

검사기 자체의 정상·음성 대조 9건이 통과했다. 경로를 복구한 뒤 공개 측 세 테스트 모듈 15건이 통과했고, 호스트의 원래 AutoSim 자료를 사용한 분리 항목도 통과했다. alpha.2 전체 이력 복제에 새 검사기와 그 테스트만 더하고 임시 홈을 사용한 공개 작업 모의 실행에서 1,829건 통과, 10건 건너뜀, 지정한 한 건 분리, 하위 검사 3건 통과를 확인했다. 이때 사용한 로컬 CPU 엔진의 SHA-256은 d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1이다. 이 수치는 검사기 개발 시점의 결과다. alpha.3 최종 트리의 원격·로컬 판정은 각각 별도로 확인한다.

## 재현

전체 이력을 가진 Linux 체크아웃에서 Python 3.12와 프로젝트 개발 의존성, Ruff 0.15.22를 사용한다. 공개용과 로컬 전체 시험을 별도로 실행한다.

~~~bash
cargo build --release --locked
venv/bin/python -B -m tools.v13.a3_build format
venv/bin/python -B -m tools.v13.a3_build public
venv/bin/python -B -m tools.v13.a3_build full
git diff --exit-code
~~~
