# QUARTZ alpha.3 배포 검증 · 2027-01-01 KST

검증한 코드와 생산 DAG의 커밋은 6c96e9062619598a35ce3c0c17d43a38eea620bf, 트리는 ea8faf9cb693c6dd1d89a7e7e0a76a43ff180bff다. [연구 및 설치](quartz-alpha3-20270101/README.md) · [판정](quartz-alpha3-20270101/REVIEW.md) · [생산 DAG](../superpowers/plans/quartz-v1.3-production-alpha3-20270101/PLAN_KO.md). 이 문서는 판정 뒤의 추가 재생을 보존한다. 고정된 후보와 판정은 바꾸지 않았다.

## 교정된 수와 최적 수

[공개 209수](quartz-alpha3-20270101/rows.json) 중 유일한 최빈 행동이 바뀌는 31수를 설치된 ZIP의 표준입력으로 다시 보내 분리 실행했다. 아래에서 교정 수는 TR 훈련 표적의 최빈 행동이고 최적 수는 완전 풀이의 최적 행동 집합에 속한 수다. 훈련과 평가를 합산하지 않는다.

|경로|표본|교정 수 적중|최적 수 적중|
|---|---|---:|---:|
|배포 TR의 직접 예측, 시드 4109201|평가|0/9|1/9|
|TR 직접 예측, 4109202|같은 평가|5/9|6/9|
|TR 직접 예측, 4109203|같은 평가|1/9|2/9|
|배포본 --exact-first|평가|9/9|9/9|
|배포본 --exact-first|훈련 재생|18/22|22/22|

직접 예측은 [학습 당시에 기록한 점수](quartz-alpha3-20270101/MODEL.json)와 국면별 최댓값을 대조했다. 선처리는 매 요청에서 신경망과 MCTS를 모두 생략했으며 PyTorch 없이 실행했다. 네 훈련 국면에서 최적 수 동률을 다른 순서로 풀었다. 평가 9건은 오델로 5판에서 나온 증명 가능 국면으로 사전 선별한 특수 표본이다. 배포 TR의 학습만으로 이 효과가 이식됐다고 볼 수 없다.

원격 다운로드 설치본으로 본 대국의 적용 가능 634수도 스트리밍했다. 1,874개 합법 행동의 값이 독립 평면 격자 구현과 모두 일치했다. 이미 기존 탐색도 이 634수에서 최적 행동을 골랐다. 따라서 선처리의 가장 직접적인 실익은 이 구간의 작업 생략이다. [추가 60판](quartz-alpha3-20270101/LIVE.md)에서 후보 총시간은 5.36% 줄고 승수는 17에서 16으로 줄었다.

## 원래 비용 지표와의 거리

[동일 시간 기록](quartz-alpha3-20270101/CLOCK.json)에서 TR 후보와 같은 판의 OO 상대를 비교했다. 각 계열 안에서 행 또는 블록 합계를 수로 나눈 뒤 일곱 계열을 동일 가중했다. 후보와 상대의 실제 평가 행은 수당 2.74752와 2.49530, 비는 1.10108이다. 논리 블록 비는 1.02939다. 별도 OO 후보 반복과 TR 후보를 비교하면 각각 0.79856, 0.92158로 바뀐다. 두 비교는 분모와 대국 경로가 다르다.

오목 7만 떼면 후보가 46수에 19행, 상대가 45수에 26행이다. 수당 28.51% 절감이다. 개시 세 개의 양 좌석뿐이고 상대도 [원 명제](../THESIS.md)의 legacy_quartz와 다르다. 원 목표인 비열등 기력에서 30% 절감을 입증하지 못했다. 독립 확인과 정식 승격은 별도의 결정으로 남겨 둔다.

## 검증 범위

전용 테스트 100개 통과. 전체 이력의 분리된 로컬 복제에서 비공개 AutoSim 자료까지 사용한 Python 시험은 1,921개 통과, 10개 건너뜀, 하위 시험 3개 통과다. 네이티브 Rust 시험은 952개 통과, 89개 무시다. 하위 범위 GQ4 7건을 전체에 더하지 않는다. 새 Python 파일 30개를 엄격 검사했다. 기존 파일은 [검사 범위](quartz-alpha3-20270101/BUILD.md)를 참조한다.

[독립 실행](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53133090904) 통과. [기존 tests-gate](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53133090936)에서 Rust와 real-loop는 통과했지만 Python 단계가 보관 audit139.py 147행의 Ruff 구문 분석에서 실패했다. 원본을 변경하지 않았다. [별도 전체 검사](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53133090944)는 공개 테스트에서 로컬 전용 항목 하나를 명시적으로 분리한다.

개발 브랜치의 누적 백업 171개를 빈 저장소에 복원하고 위 커밋과 트리, git fsck를 확인했다. 이번 18개 증분의 원자료 파일 187개가 원본과 동일했다. 본 검증 문서 추가 직전의 집계다.

## Linux x86-64 독립 재생

저장소 루트에서 Python 3.12 표준 라이브러리로 아래를 실행한다. 이 절차는 공개된 값과 ZIP을 대조한다. 별도 알고리즘으로 행동 가치를 검증하는 절차는 [독립 검산](quartz-alpha3-20270101/CONFIRM.md)에 있다.

~~~python
# Run from the root of the checked-out repository, with Python 3.12
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

base = Path("docs/research/quartz-alpha3-20270101")
data = (base / "rows.json").read_bytes()
model = json.loads((base / "MODEL.json").read_text())
assert sha256(data).hexdigest() == model["panel"]
rows = defaultdict(list)
for row in json.loads(data):
    if row["strict"]:
        rows[row["lane"], row["role"]].append(row)
name = "quartz-engine-1.3.0-alpha.3-linux-x86_64"
path = Path("prototype/releases") / (name + ".zip")
assert sha256(path.read_bytes()).hexdigest() == "3499f84fe6074302956b128baaad69800a8f5e9616b09434f984b89d7663c841"
counts = defaultdict(Counter)
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp)
    root = Path(tmp) / name
    (root / "bin/endings").chmod(0o700)
    for (lane, role), group in rows.items():
        args = [sys.executable, "-B", "-S", "-m", "tools.v13.a3_runtime",
                "--model", "TR", "--game", lane, "--exact-first", "--stream"]
        histories = "".join(json.dumps(r["moves"]) + "\n" for r in group)
        out = subprocess.run(args, input=histories, text=True, capture_output=True,
                             check=True, cwd=root, timeout=45)
        for r, line in zip(group, out.stdout.splitlines(), strict=True):
            x = json.loads(line)
            assert x["response"] is None and x["model"] is None
            assert sorted(x["exact"]["values"]) == sorted(r["bounds"])
            q = {a: lo for a, lo, hi in r["bounds"] if lo == hi}
            assert len(q) == len(r["bounds"])
            assert q[x["action"]] == max(q.values()) > q[r["original"]]
            counts[role].update(optimal=1, hit=int(x["action"] == r["corrected"]))
print(dict(counts))
assert counts == {"train": {"optimal": 22, "hit": 18}, "eval": {"optimal": 9, "hit": 9}}
for fit in model["fits"]:
    if fit["treatment"] == "TR":
        print(fit["seed"], fit["challenge"]["hits"], fit["challenge"]["best"])
~~~
