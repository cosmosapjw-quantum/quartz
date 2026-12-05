# Origin156 Git 모드 gate 보정 v2

`consolidate156_v2.py`는 실제 원격 파일 권한이 `0664`이고 Git blob 모드가 `100644`인 경우에 기존 cleanup gate가 정상 파일을 거부하는 문제를 고친 별도 소스다. 원본 `consolidate156.py` SHA `8a58be5d65054fe13908faf6c7d834c5a898f7cdab0628aeb61209f992404185`와 기존 51개 공개 패키지는 수정하지 않았다.

## 정확한 변경

변경은 `validate_gates` 함수 안의 Git bundle fallback과 그 coverage 영수증뿐이다. Git regular file은 `100644` 또는 `100755`여야 한다. filesystem permission mode는 bool이 아닌 정수이며 `0..0777` 범위여야 한다. Git의 executable 분류와 filesystem의 owner-execute 비트 `S_IXUSR`를 비교한다. 따라서 `0664 ↔ 100644`, `0775 ↔ 100755`가 허용되며, 실행 가능 여부가 달라지면 거부한다. Git symlink/submodule 모드를 regular file 보존 근거로 사용하지 않는다.

이 비교 전에 현재 파일의 SHA256·크기·**전체 filesystem mode**가 runtime retention과 정확히 같아야 한다. Git blob SHA256·크기는 그대로 정확히 확인한다. archive 멤버의 mode 일치는 기존 exact key 그대로다. Git이 저장하지 않는 group-write 등 전체 POSIX 권한이 bundle blob과 같다고 주장하지 않는다. 새 coverage 영수증은 Git의 owner-execute 의미와 별도 full-mode 검증을 명시한다.

## 실제 집중 검증

원본 8a58 소스에 허용 fixture 하나를 실행하여 `bundled runtime path/mode mismatch` 실패를 재현했다. 이어 새 v2에 아래 네 메서드를 한 번씩 실행했고 **4/4 통과**, 반환값 0, unittest 보고 시간 0.138 s였다.

1. 실제 임시 Git bundle을 생성·bare clone한 뒤 `0664/100644`와 `0775/100755`의 fallback을 허용하고 coverage 영수증을 확인.
2. non-executable → executable과 그 반대의 불일치를 각각 거부.
3. current full mode 변경, Git blob bytes 변경, archive full mode 불일치를 각각 계속 거부.
4. Git `120000` symlink blob 및 setgid가 포함된 filesystem permission mode를 거부.

시험의 Git 객체·bundle·bare clone·파일은 실제 임시 객체다. runtime46/native 성공과 closure/archive metadata는 이 gate 분기를 검증하기 위한 합성 fixture이며 실제 과학·복원 성공의 증거가 아니다. 실제 native query, fit, game, remote operation 또는 프로젝트 삭제는 수행하지 않았다. 기존 전체 suite를 반복하지 않았다.

두 파일을 같은 디렉터리에 두고 Python 3와 Git이 있는 POSIX 환경에서 실행할 수 있다.

```sh
python3 -B test_consolidate156_v2.py
```

`GIT_MODE_V2_CORRECTION156.json`은 exact source/test/diff/log identity를 기록한다. `GIT_MODE_V2_TEST_LOGS156.tar.gz`에는 실제 red와 green 원문 로그만 있다. AST 비교뿐 아니라 변경 함수 바깥 prefix/suffix의 바이트가 동일함을 확인했다. 다른 archive·restore·closure·runtime·deletion guard는 변경하지 않았다.
