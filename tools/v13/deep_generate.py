"""Generate a separate revision; it grants no new launch rights or prior receipts."""

import json
from copy import deepcopy
from pathlib import Path
from . import deep_plan as h

ROWS = [
    (
        "원전과 두 기준선",
        "QUARTZ의 기대 후회 감소와 CLIPR의 철회·재진입을 분리하고 이전 두 문서 해시를 검증한다.",
        "게임별 재조정 또는 제어기 대체를 시도하면 중단한다.",
        "B09",
        "DESIGN.md",
        "개발 범위 고정",
    ),
    (
        "P0-A 시간 경계",
        "217수 문제에서 CPU 실제·가상 시계와 빌드별 마지막 블록 및 전술 종료 원인을 대조한다.",
        "가상 시계에 실제 시각 의존성을 주입하거나 5/50 실패를 삭제하면 실패한다.",
        "X03",
        "P0A.md",
        "시간 수정만으로 방어 실패가 남았다.",
    ),
    (
        "P0-B 규칙별 위협",
        "Freestyle·Omok에서 유일 방어를 독립 전수 검사와 대조한다. 검증한 집합만 채택한다.",
        "금수 방어, 자기 즉시 승리, 이중 위협 및 미지원 변형을 검사한다.",
        "Y02",
        "P0B.md",
        "152상태에서 4170696개 응수 확인",
    ),
    (
        "응답과 기한 재감사",
        "명시적 move와 필수 평가를 분리하고 절대 기한이 지난 증명이 거부되는지 확인한다.",
        "CLI, search, 자기대국에 증명 전용 응답이 새거나 가짜 가치가 기록되면 중단한다.",
        "Y03",
        "P0FIX.md",
        "기존 옵션 누출 수정. debug 왕복 초과 2건",
    ),
    (
        "P0 최종 실시간 대조",
        "9환경 두 GPU 평가기에서 2304건씩 세 회차를 구분하고 초과의 검색·서버·수신 경계를 찾는다.",
        "응답 누락, 재시도 성공으로 최초 실패 덮기, 미계측 호출을 성공으로 처리하면 실패한다.",
        "Y04",
        "GUARD.md",
        "최종 QUARTZ 4/576 초과. X10 미결",
    ),
    (
        "P1-A 게임 간 정확해",
        "독립 규칙으로 후반 전체를 재계산하고 삼목 고정표로 동일 시뮬레이션 예산을 배정한다.",
        "긴 검색으로 평가 표본을 선택하거나 형제 환경을 훈련에 섞으면 실패한다.",
        "Y01",
        "P1A.md",
        "88에서 74. Hex에 개선 집중",
    ),
    (
        "P1-B 재진입",
        "고정·교체·짧은 관측 고정 대조에서 지연 두 쌍, 미선택 결과 검열과 전환 경로 질량을 검증한다.",
        "전환의 결합 질량 손실이나 미래 관측 교란의 전파를 거부한다.",
        "Y06",
        "P1B.md",
        "재진입의 독립 우위 미확인",
    ),
    (
        "P1-C 두 추정 항의 교차",
        "동일 훈련 관측에서 계열을 통째로 제외하고 변화와 이득 각 항을 신경망 또는 직접법으로 비교한다.",
        "게임 ID 및 형제 크기 유입과 가중치 불일치를 거부한다.",
        "Y06",
        "P1C.md",
        "네 CPU 모델. 이득만 신경망인 경우 총후회 75",
    ),
    (
        "평가기 외삽",
        "동일 가중치의 256개 입력과 기존 기록을 재현한 후 다른 평가기에 전이한다. 계열 가중 평균을 같이 제시한다.",
        "합산 개선만 보존하고 Hex 손실을 삭제하면 실패한다.",
        "Y08",
        "TRANSFER2.md",
        "Combo171 총합 80→73. 계열 평균 25% 악화",
    ),
    (
        "P1-D 실대국",
        "같은 3025행과 255회 갱신으로 9회 학습하고 27개 새 개시에서 108판과 방어 사례를 재검증한다.",
        "동일 시드 중복, 중단 대국 은폐, 행동과 방문 표적 혼동을 거부한다.",
        "X06",
        "P1D.md",
        "마스크와 교정의 강도 우위 보류",
    ),
    (
        "P1-E 트리 보존",
        "두 루트의 32회 시점에서 중단하고 하나만 128회를 더 검색한다. 4032개 접두 및 종료점을 동결 실행과 대조한다.",
        "재시작, 합성행, 만료 응답, 불일치 루트 또는 정책별 실측 작업량 차이를 거부한다.",
        "Y01",
        "P1E.md",
        "동일 계산량에서 변화 75, 가치 60",
    ),
    (
        "P1-E2 순차 중단",
        "한 루트만 열고 보정 자료의 기회비용으로 연장을 결정한다. 48회 모두 84개 중 42회 예산 소진을 검사한다.",
        "다음 국면의 정보 유입, 미선택 학습, 의무 연장 누락을 거부한다.",
        "Y11",
        "P1E_ONLINE.md",
        "관계 빈도 53, 신경망 가치 56, 신경망 변화 76",
    ),
    (
        "재통합과 복구",
        "새 규칙 트리와 프로브, 동결 RC의 출처를 분리한다. 재진입·이득의 채택은 별도 새 국면과 비용이 일치한 게임 간 검증을 요구한다.",
        "구 원장 승인 상속, 다른 후보의 측정 재사용 또는 CI 실패 누락을 거부한다.",
        "B09",
        "README.md",
        "승격 보류. X10·X11부터 재검증",
    ),
]


def build():
    g = deepcopy(json.loads((h.prior.PLAN / "DAG.json").read_text()))
    extras = []
    for (code, parents), (title, experiment, negative, retry, ev, result) in zip(
        h.DEPS.items(), ROWS, strict=True
    ):
        extras.append(
            dict(
                id=code,
                title=title,
                work=experiment,
                experiment=experiment,
                negative_test=negative,
                check="근거 파일과 원자료를 대조한 뒤 다음 반증을 적용한다. "
                + negative,
                output=code + "-review.json",
                parents=parents,
                repair=retry,
                evidence=ev,
                decision=result,
            )
        )
    for item in g["nodes"]:
        item["parents"] += h.J.get(item["id"], [])
    nodes = []
    for item in g["nodes"]:
        if item["id"] == "X10":
            nodes += extras[:-1]
        if item["id"] == "X12":
            nodes += extras[-1:]
        nodes.append(item)
    root = h.OUT.parents[2]
    paths = [
        *h.OUT.glob("*.*"),
        *Path(__file__).parent.glob("deep_*.*"),
        *(root / "tests").glob("test_v13_deep_*.py"),
        h.PLAN / "PLAN_KO.md",
    ]
    bindings = {
        str(p.relative_to(root)): h.digest(p)
        for p in sorted(paths)
        if p.name != "deep_plan.py"
        and p.is_file()
        and p.suffix in {".md", ".json", ".py", ".patch", ".rs"}
    }
    g.update(
        kind="PRODUCTION_SUCCESSOR",
        schema="quartz.v13.production-plan.4",
        nodes=nodes,
        parent_dag=h.prior.PIN,
        fusion=h.legacy.PIN,
        can_launch=False,
        release="HOLD",
        bindings=bindings,
        development_base="39f764c8750e17d6efb8877f4c5215b21950d4b6",
        candidate_anchor="4d7b1ad230aaf66bfc744b29341142a27ed5144f",
    )
    h.validate(g)
    return g


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False))
