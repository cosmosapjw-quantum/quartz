"""Read-only frontier for midgame QUARTZ, with no production permissions."""

from .future_score import sensitivity
import argparse
import json
from pathlib import Path
from . import online_plan as h, recovery
from .dev_replay import DEV, require, digest

ROOT = h.ROOT
DATA = ROOT / "docs/research/quartz-mid-20270101"
PLAN = h.PLAN.with_name("quartz-v1.3-production-mid-20270101")
PIN = "88d34c64e1b3fc8f048401cfbd4ae40d2dd9b95acaf0d4f61822c7526470409e"
BASE = "9881c8b9b38cb7fcd07eac37b0120106131e0f26"

DEPS = {
    "J01": ["Q01"],
    "J02": ["Q02", "J01"],
    "J03": ["Q03", "J02"],
    "J04": ["Q04", "J02"],
    "J05": ["Q05", "J01"],
    "J06": ["Q06", "J01"],
    "J07": ["Q07", "J03", "J06"],
    "J08": ["Q08"],
    "J09": ["Q09"],
    "J10": ["Q10", "J04", "J05", "J07", "J08", "J09", "X10", "X11"],
}
JOINS = {"X10": ["J04", "J09"], "X11": ["J03", "J05", "J07", "J08"], "X12": ["J10"]}
SPEC = {
    "J01": (
        "중반 분리",
        "기존 궤도와 겹치지 않는 개시를 생성하고 선수와 규칙을 기록한다.",
        "환경별 96개와 필터 탈락을 대조한다.",
        "중복과 조기 종결을 주입한다.",
        "Q01",
        "PANEL.json",
        "480개 조건부 표본",
    ),
    "J02": (
        "동일 트리",
        "실제 방문수 48일 때만 연장권을 발행한다.",
        "첫 구간 및 최종 행동과 비용을 독립 종료점에 대조한다.",
        "16회 및 48회 미만과 홀수 요청을 남긴다.",
        "J01",
        "CPU_ROOTS.json",
        "Gen2 278건, Combo 262건 적격",
    ),
    "J03": (
        "배정 효과",
        "같은 후속 정책과 수별 시드로 중반 대조를 재생한다.",
        "208회와 행·호출·슬롯 일치 및 오델로 제외 방향을 비교한다.",
        "단일 쌍의 행 수도 바꿔 본다.",
        "J02",
        "CPU_SCORE.json",
        "동전 대비 U 이득 재현 실패",
    ),
    "J04": (
        "도착 기한",
        "4 ms 간격 8 ms 한도의 대기열에서 증명과 균일 경로를 교차한다.",
        "반환 기한과 같은 시간의 완료 수와 정시 승점을 검증한다.",
        "서비스 시작 기준으로 바꿔 대기 누락을 탐지한다.",
        "J02",
        "CPU_WALL.json",
        "CPU 단독 측정, GPU 결합 미결",
    ),
    "J05": (
        "추론 전 증명",
        "세 수 구간으로 생략하고 모든 수 패배일 때 원 경로도 비교한다.",
        "실제 호출·행·슬롯과 수당 비용 및 양 좌석을 원래 A1과 대조한다.",
        "패배 국면 삭제와 유지의 분모 혼동을 차단한다.",
        "J01",
        "COST.json",
        "개발 후속 후보, 현행 P2 미결",
    ),
    "J06": (
        "배정 표적",
        "무작위로 선택한 쪽의 이득을 관측해 지연 입력과 함께 학습한다.",
        "양쪽 관측과 비교하고 훈련의 영점 분포를 검산한다.",
        "전부 0인 계열에서 부호를 학습했다고 판단하지 않는다.",
        "J01",
        "SIGN_AUDIT.json",
        "오델로 제외 표적 희소",
    ),
    "J07": (
        "CLIPR 추가 효과",
        "U·고정·우도·재진입을 같은 비용에서 비교한다.",
        "두 Reader와 순서 및 계열 제외에서 추가 이득을 요구한다.",
        "미래 관측과 0점 변화를 구별한다.",
        "J06",
        "SIGN.json",
        "신경망은 관측 전용",
    ),
    "J08": (
        "출력 교차",
        "같은 시드와 개시 및 좌석에서 정책과 가치 출처를 교차한다.",
        "미완주 양 극단과 계열·초기화별 대조를 유지한다.",
        "동일 행동의 작업량 불일치도 실패로 남긴다.",
        "Q08",
        "HEAD.json",
        "기본 OO 유지, 손실별 재훈련 미결",
    ),
    "J09": (
        "과거 CI",
        "서식 변경을 격리하고 원본과 바이트 및 AST를 대조한다.",
        "전체 이력과 고정 자산을 연결해 원격 전체 검사를 실행한다.",
        "자료가 없는 독립 복제본에서도 실패를 보존한다.",
        "Q09",
        "CI.json",
        "독립 검사와 전체 실패 분리",
    ),
    "J10": (
        "합류 판정",
        "세 수 증명 후보를 새 개시와 실시간 A1 대조에서 평가한다.",
        "원래 P2 비열등성과 30% 절감 및 이전 승인 절차를 지킨다.",
        "개발 자료의 승인 전용 및 오염된 표본을 거부한다.",
        "J05",
        "README.md",
        "HOLD",
    ),
}


def node(k):
    title, work, check, neg, repair, path, decision = SPEC[k]
    return dict(
        id=k,
        parents=DEPS[k],
        title=title,
        work=work,
        experiment=work + " " + check,
        check=check,
        negative_test=neg,
        repair=repair,
        evidence=str((DATA / path).relative_to(ROOT)),
        output=k + "-review.json",
        decision=decision,
    )


def bindings():
    paths = [
        PLAN / "PLAN_KO.md",
        *DATA.iterdir(),
        *(ROOT / "tools/v13").glob("future_*"),
        *(ROOT / "tests").glob("test_v13_future*.py"),
        ROOT / ".github/workflows/quartz-mid.yml",
    ]
    result = {}
    for path in sorted(paths):
        if path == Path(__file__).resolve():
            continue
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(ROOT),
            str(path),
        )
        result[str(path.relative_to(ROOT))] = digest(path)
    return result


def build():
    a = json.loads((h.PLAN / "DAG.json").read_text())
    nodes = []
    for n in a["nodes"]:
        k = n["id"]
        if k == "X10":
            nodes.extend(node(z) for z in list(DEPS)[:-1])
        if k == "X12":
            nodes.append(node("J10"))
        nodes.append(dict(n, parents=n["parents"] + JOINS.get(k, [])))
    a.update(
        nodes=nodes,
        schema="quartz.v13.production-plan.8",
        kind="development-only QUARTZ CLIPR midgame",
        date_kst="2027-01-01",
        parent_dag=h.PIN,
        mid_base=BASE,
        mid_bindings=bindings(),
    )
    return a


def validate(a):
    require(
        a == build()
        and a["can_publish"] is False
        and a["can_launch"] is False
        and a["receipts_inherited"] is False
        and a["release"] == "HOLD",
        "contract",
    )
    g = {}
    for n in a["nodes"]:
        k = n["id"]
        require(
            k not in g
            and set(n["parents"]) <= g.keys()
            and len(n["parents"]) == len(set(n["parents"])),
            "order",
        )
        if k in DEPS:
            require(n["evidence"] in a["mid_bindings"], "link")
        g[k] = n
    require(len(g) == 120 and all(n["repair"] in g for n in g.values()), "coverage")
    for k in DEPS:
        require(
            {"C08", "F01", "P01", "P02"} <= recovery.affected(g, [k]), "release graph"
        )
    return g


def check(r):
    require(
        len(r) == 14
        and all(
            all(z[k] == v and type(z[k]) is type(v) for k, v in DEV.items())
            for z in r.values()
        ),
        "scope",
    )
    ci = r["CI"]
    require(
        ci["anchor"] == BASE
        and ci["global_release"] is False
        and ci["remote_failures"] == 12
        and ci["workflow"] == digest(ROOT / ".github/workflows/tests-gate.yml"),
        "CI",
    )
    panel = r["PANEL"]
    lanes = panel["lanes"]
    require(
        len(lanes) == 5
        and all(v["n"] == 96 for v in lanes.values())
        and sum(v["actions"] for v in lanes.values()) == 6027,
        "positions",
    )
    cost = r["COST_MID"]
    entries = [e for k in lanes for e in cost["lanes"][k]]
    require(
        cost["panel"] == panel["panel"]
        and len(entries) == 480
        and sum(e["nodes"] for e in entries) == 1684047
        and sum(e["chosen_idx"] is not None for e in entries) == 203
        and sum(max(x[2] for x in e["bounds"]) == -1 for e in entries) == 83,
        "proof",
    )
    score = r["CPU_SCORE"]
    for k, module in [
        ("ROOTS", "search"),
        ("WALL", "search"),
        ("FOLLOW", "follow"),
        ("ROUTED", "route"),
        ("SCORE", "score"),
        ("HOST", "host"),
    ]:
        key = "CPU_" + k if k != "HOST" else k
        rec = r[key]
        require(
            rec["device"] == "cpu-fp32"
            and rec["source"] == digest(ROOT / f"tools/v13/future_{module}.py"),
            "cpu worker",
        )
        if k not in ("SCORE", "HOST"):
            require(
                score["inputs"][k.lower()] == digest(DATA / f"{key}.json"),
                "score input",
            )
    logs = r["CPU_FOLLOW"]["logs"]
    require(
        len(logs) == 10
        and [sum(v[k] for v in logs.values()) for k in ("games", "turns")]
        == [2124, 21666],
        "play",
    )
    sign = r["SIGN_AUDIT"]
    require(
        sign["report"] == digest(DATA / "SIGN.json")
        and sign["decisions"] == 26880
        and sign["support"]["othello"]["zero_probability"] == "1/16",
        "support",
    )
    head = r["HEAD"]
    require(
        head["games"] == 432
        and head["turns"] == 22102
        and len(head["null_cost_mismatches"]) == 3
        and head["effects"]["all"]["policy"][1] < 0,
        "heads",
    )
    for i, m in enumerate(("Gen2-174", "Combo171")):
        gpu = r["COST"]["gpu"]["results"][m]["total"]
        require(
            (
                gpu["base_rows"],
                gpu["gate_rows"],
                gpu["skip"],
                gpu["forced_loss_skips"],
                gpu["gate_loss"],
            )
            == (8833, 3466, 721, 552, (32, 36)[i]),
            "gpu cost",
        )
        t = score["results"][m]["total"]
        c = t["coverage"]
        require(
            c["pairs"] == (139, 130)[i]
            and c["active"] == 2 * c["pairs"] + c["odd"]
            and c["active"] + c["non48"] == 480,
            "active",
        )
        fixed = t["fixed"]
        require(
            t["all"] == fixed
            and len(fixed) == 6
            and all(
                (z["sims"], z["rows"], z["calls"], z["slots"])
                == (208 * c["pairs"], (2628, 2398)[i], (357, 322)[i], (3415, 3182)[i])
                for z in fixed.values()
            ),
            "budget",
        )
        require(
            fixed["u"]["score"] == fixed["reentry"]["score"]
            and t["contrasts"]["u_fair"]["score_gain"] == (-1.75, 0)[i],
            "pair",
        )
        route = t["route"]
        require(
            t["subset"] == sensitivity(route)
            and t["subset"]["n"] == 397
            and [route[k]["rows"] for k in ("native", "all", "preserve")]
            == ([6555, 3388, 5033], [6780, 3496, 5150])[i]
            and route["all"]["score"] - route["native"]["score"] == (2, 7)[i],
            "subset",
        )
        for phase in (0, 1):
            w = t[f"phase{phase}"]
            require(
                len(w) == 5
                and all(z["n"] == 480 for z in w.values())
                and w["U"]["on_time"] == w["pace"]["on_time"] == 192 + phase,
                "clock",
            )


def load():
    h.load()
    path = PLAN / "DAG.json"
    require(digest(path) == PIN, "plan pin")
    g = validate(json.loads(path.read_text()))
    records = {p.stem: json.loads(p.read_text()) for p in DATA.glob("*.json")}
    check(records)
    return g, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--changed", nargs="+")
    parser.add_argument("--require", choices=["C08", "F01", "P01"])
    args = parser.parse_args()
    g, r = load()
    out = dict(
        nodes=len(g),
        reports=len(r),
        open=list(JOINS),
        release="HOLD",
        can_launch=False,
        can_publish=False,
    )
    if args.changed:
        require(set(args.changed) <= g.keys(), "unknown node")
        out["affected"] = sorted(recovery.affected(g, args.changed))
    print(json.dumps(out))
    if args.require:
        raise SystemExit("HOLD — development evidence only")


if __name__ == "__main__":
    main()
