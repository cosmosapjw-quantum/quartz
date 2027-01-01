# 전역 CI 실패의 분리

[이전 개발 HEAD](https://github.com/cosmosapjw-quantum/quartz/commit/9881c8b9b38cb7fcd07eac37b0120106131e0f26)에서 [서식 실험](https://github.com/cosmosapjw-quantum/quartz/commit/da2c5216e8851b978be465f23ce7a6a402ecea50)을 분기했다. 기존 audit139.py의 match 구문을 분리한 뒤 Ruff 0.15.22로 1,858개를 점검했다. 변경된 1,487개 중 1,315개가 docs 아래에 있다. 원본과 변경본의 바이트 및 AST 해시를 보존했다. AST가 달라진 네 파일은 docstring 값을 비우면 일치했다. docstring까지 참조하는 프로그램과 파일 해시의 동일성은 보장하지 않는다. 원본 증거 자료를 보존하기 위해 합치지 않았다.

워크스테이션의 전체 Git 복제본에 개발 바이너리와 가상환경을 연결했다. GUI 제외 1,547개 통과, 16개 건너뜀이다. [GitHub Actions](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53097439501)에서는 Rust 및 실루프 검사가 성공했다. Python은 서식 검사를 통과한 뒤 1,498개 성공, 53개 건너뜀, 12개 실패였다. 다음 원인별로 전역 검사를 복구해야 한다.

| 실패군 | 건수 | 다음 검증 |
|---|---:|---|
| 과거 커밋 조회 | 1 | 전체 이력 checkout에서 원본 영수증 확인 |
| 고정 venv 경로 | 1 | 호출 인터프리터 및 설치 환경 명시 |
| ZIP의 적용 파일과 불일치 | 1 | 지정한 역사적 tree와 원 압축 파일을 대조하고 현행 증거와 분리 |
| origin174 | 8 | 고정 바이너리, observer 또는 Rapfi 모델과 digest 제공 |
| v1.2 AutoSim | 1 | 실패 재현 원장의 이식 가능한 검증 입력 제공 |

[중반 전용 검사](../../../.github/workflows/quartz-mid.yml)는 이번 개발 코드 검사다. 전체 tests-gate의 조건·경로·테스트를 변경하지 않았다. 전역 CI와 릴리스는 보류한다. [식별자](CI.json)에 연결한 서식 대조 원장 및 원격 로그는 외장 백업의 ci 단계에 보관했다.
