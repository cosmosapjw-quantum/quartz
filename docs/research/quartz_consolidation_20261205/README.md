# Quartz Origin156 공개 운영·통합 도구 묶음

이 디렉터리는 Origin156의 보존 데이터 구성, 복원 검증, 명시적 정리 계획, SSD 단계 게시에 사용한 **원본 소스와 독립 실행 가능한 로컬 시험 묶음**이다. 원본 운영 코드 8개와 실제 과학·운영 fixture 소스 13개는 바이트를 바꾸지 않았다. 공개용 시험 사본 6개에서는 core import와 fixture 파일 경로만 조정했다.

## 이 패키지에서 실제 확인한 범위

CPython 3.12.16 환경에서 아래 6개 시험 묶음을 각각 한 번 실행했고 **70개 시험이 모두 통과했다**. 명령별 반환값은 모두 0이다. 실행 뒤 원본 8개, fixture 13개 및 복사 파일의 SHA를 다시 확인했다. 시험은 임시 파일·로컬 Git 저장소·합성 메타데이터·프로토콜 spy를 사용한다. 실제 native 과학 검색, 학습, 대국, 원격 게시, 운영 백업이나 실제 프로젝트 삭제는 이 패키지 검증에서 수행하지 않았다.

| 시험 | 실제 개수 | unittest 보고 시간 |
|---|---:|---:|
| `test_consolidation_runtime156.py` | 14 | 1.242 s |
| `test_materialize_retention156.py` | 13 | 0.067 s |
| `test_assemble_consolidation156.py` | 15 | 0.501 s |
| `test_consolidate156.py` | 15 | 1.883 s |
| `test_close_ssd_operations156.py` | 6 | 0.019 s |
| `test_ssd_checkpoint156.py` | 7 | 0.011 s |

실제 명령, Python 버전, 반환값, 로그 SHA는 [패키지 시험 영수증](evidence/PACKAGE_TEST_RUN156.json)에 있다. [로그 인덱스](evidence/TEST_LOG_INDEX156.json)는 [압축 원문 로그](evidence/TEST_LOGS156.tar.gz)의 각 멤버 SHA를 기록한다. 압축 후 모든 로그 멤버를 다시 읽어 원문과 대조했다.

## 로컬 시험 재현

Python 3와 Git이 설치된 POSIX 파일시스템에서, 이 디렉터리를 현재 작업 디렉터리로 두고 실행한다. Linux에서 실행한 결과를 위에 기록했다. 로컬 Git, hardlink, symlink, 디렉터리 fsync와 임시 파일을 사용하는 시험이 있으므로 다른 운영체제의 지원 여부까지 보장하지 않는다. Torch 학습이나 게임 엔진 실행은 필요하지 않다.

```sh
python3 -B -m unittest discover -s tests -p 'test_*156.py' -v
```

기록된 검증은 위와 동일한 여섯 파일을 각각 선택해 실행했다. 예를 들어 한 묶음은 다음처럼 실행할 수 있다.

```sh
python3 -B -m unittest discover -s tests -p 'test_consolidate156.py' -v
```

시험에 필요한 13개 원본 fixture는 모두 `tests/fixtures/`에 있다. 이전 scratch 디렉터리, 원래 worktree, RUN, HOT 또는 USB 경로의 실제 자료를 읽어 시험을 통과시키지 않는다. fixture 안의 동결된 코드가 보유한 운영 경로는 바꾸지 않았으며, 시험이 명시적으로 임시 경로와 합성 입력에 결합한다.

## 운영 소스

| 파일 | 역할 | 원본 SHA256 앞 12자리 |
|---|---|---|
| [consolidation_runtime156.py](consolidation_runtime156.py) | 보존 manifest와 원본 guard를 결합한 M46 가중치의 F-arm 운용 probe | `665ee0b8510e` |
| [materialize_retention156.py](materialize_retention156.py) | active 데이터, archive-only 자료, 후속 연구 의존성의 명시적 투영 | `4e2f7c7339a7` |
| [assemble_consolidation156.py](assemble_consolidation156.py) | archive 파일 목록과 허용된 삭제 root 요청 구성 | `8db5dbd0a456` |
| [consolidate156.py](consolidate156.py) | Git bundle, archive 전 멤버 검증, 복원, 명시적 삭제 gate | `8a58be5d6505` |
| [close_ssd_operations156.py](close_ssd_operations156.py) | 실제 20단계 게시 및 전체 SSD 복원 영수증의 정직한 closure | `57bf4e3c07f5` |
| [ssd_checkpoint156.py](ssd_checkpoint156.py) | 원본 단계 로직을 유지하는 명시적 SSD checkpoint backend | `a7c7181a8ec7` |
| [select_history156.py](select_history156.py) | 보존할 역사적 소스·요약과 의도적으로 퇴역시킬 자료의 구분 | `bd4929969d17` |
| [compact_legacy156.py](compact_legacy156.py) | 기존 묶음의 payload 검증과 필요한 영수증의 작은 보존 집합 | `21aefca9469c` |

이 패키지의 자급성은 **소스 배포와 위 로컬 시험**에 관한 것이다. 운영 명령에는 정확한 실제 저장소, 활성 데이터, source pin, 기존 C10/SSD 상태, 보존 정책과 검증된 영수증이 필요하다. 원래 운영 경로와 입력 계약은 core에서 그대로 유지한다. 이 디렉터리만으로 실제 연구 데이터나 Python 실행 환경까지 복원했다고 판단하면 안 된다. 운영 명령을 시험 명령처럼 무조건 실행하지 않는다.

## 검증 기록의 시간·소스 구분

- `evidence/ORIGINAL_E9_CONSOLIDATION_CHECKS156.json`과 로그의 `historical_e9_baseline/`은 이전 **e9d715d45e66…** generic source에 대한 15개 시험이다. SSD gate와 추가 literal 경로를 포함한 현재 소스의 검증으로 계산하지 않는다.
- `evidence/FINAL_SSD_GENERIC15_CHECKS156.json`과 로그의 `original_8a58_after_ssd/`는 root가 실제 **8a58be5d6505…** source와 기존 시험 파일로 실행한 15개 재검증이다. 원문 로그는 1.880 s를 보고하며 반환값은 0이다.
- `evidence/PACKAGE_TEST_RUN156.json`과 `packaged_six_suites/`는 이번 공개 패키지의 70개 검증이다. 운영 source는 동일하며 시험의 파일 조회 경로만 바뀌었다.

원문 author 문서·영수증은 작성 시점의 상태를 보존한다. 그 안의 `pending`, `previous_full_suite_rerun=false`, 기존 scratch 경로, 이전 로그나 문서 SHA는 역사적 provenance다. 이후 실행 상태를 반영하도록 그 원문을 덮어쓰지 않았다. 각 원문이 참조하는 과거 모든 파일을 이 작은 공개 패키지에 포함한 것은 아니다. 현재 패키지 내용의 기준은 [PACKAGE_MANIFEST156.json](PACKAGE_MANIFEST156.json)이다.

## 공개 범위와 파일 identity

manifest는 모든 포함 파일을 열거하고 원본 경로, SHA256, 바이트 수와 모드를 기록한다. 여섯 시험에는 정확한 문자열 경로 치환과 횟수를 넣었다. 치환을 역순으로 되돌린 결과가 원본 시험의 바이트 및 SHA와 같음을 확인했다. 시험 이름·개수·assertion·합성 입력·검증 로직은 변경하지 않았다. manifest 자체의 SHA는 배포 handoff에서 별도로 기록하며, manifest 내부 파일 목록은 자기 자신을 제외한다.

공개 파일은 다음과 같이 명시적으로 선택했다.

- 최상위 core 소스 8개와 이 README.
- `tests/`의 시험 6개와 `tests/fixtures/`의 실제 원본 소스 13개.
- `docs/`의 author 설명 6개와 `reviews/`의 범위가 명시된 source 검토 5개.
- `evidence/`의 선택된 로컬 검증 JSON, 현재 패키지 영수증, 원문 시험 로그 압축 묶음과 멤버 인덱스.
- 위 파일들의 identity와 test-path 치환을 기록한 manifest.

원문 커널·장치 오류 로그, IO_HEALTH payload, QMC 제어·프로세스 영수증, 비공개 source overlay, 원격 환경 inventory, 실제 연구 raw data/model payload, 자격증명은 포함하지 않았다. 일부 원본 코드·문서가 private 운영 영수증의 경로나 SHA를 계약으로 언급하는 것은 해당 영수증 원문을 공개한 것과 구분한다.

## 운영 설명과 source 검토

- [경량 runtime](docs/CONSOLIDATION_RUNTIME_README156.md), [보존 materializer](docs/RETENTION_MATERIALIZER_README156.md), [계획 assembler](docs/ASSEMBLER_README156.md)
- [단일 archive·정리 gate](docs/README_CONSOLIDATE156.md), [SSD 단계 게시](docs/README_SSD_CHECKPOINT156.md), [SSD closure](docs/SSD_CLOSURE_README156.md)
- [runtime 검토](reviews/RUNTIME_REVIEW156.md), [generic gate 검토](reviews/CONSOLIDATE_GATE_REVIEW156.md), [SSD closure 검토](reviews/SSD_CLOSURE_REVIEW156.md), [SSD driver 검토](reviews/SSD_DRIVER_REVIEW156.md), [assembler 검토](reviews/ASSEMBLER_REVIEW156.md)

SSD checkpoint와 SSD 통합 archive가 같은 물리 장치에 있을 수 있다는 제한을 유지한다. USB 사본의 불완전 상태를 외장 백업 성공으로 바꾸지 않는다. 이 패키지의 시험 통과만으로 실제 C10 게시, 전체 복원, 새 archive 검증, 새 runtime probe 또는 삭제 gate가 충족되었다고 간주하지 않는다.
