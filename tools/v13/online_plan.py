"""Read-only frontier for unknown-horizon QUARTZ, with no production permissions."""

from collections import Counter
import argparse
import json
from pathlib import Path
from . import paid_plan as h, recovery
from .dev_replay import DEV, require, digest

ROOT = h.ROOT
DATA = ROOT / "docs/research/quartz-online-20270101"
PLAN = h.PLAN.with_name("quartz-v1.3-production-online-20270101")
PIN = "c759dff26d2a07fec2376b26e8351dfdaf74de7ca4a283e30e111dcbacc4f1ed"
BASE = "1491dfb60cd4d8b152d543e4cfff255566da3cc7"
DEPS = {
    "Q01": ["W05", "W06"],
    "Q02": ["Q01"],
    "Q03": ["Q02"],
    "Q04": ["W01", "W02", "Q02"],
    "Q05": ["W03", "W04"],
    "Q06": ["Q01", "W04"],
    "Q07": ["Q02", "Q06"],
    "Q08": ["W07"],
    "Q09": ["Z01"],
    "Q10": ["W08", "Y13", "Q03", "Q04", "Q05", "Q07", "Q08", "Q09"],
}
JOINS = {"X10": ["Q04", "Q09"], "X11": ["Q03", "Q05", "Q07", "Q08"], "X12": ["Q10"]}
SPEC = {
    "Q01": (
        "입력 분리",
        "기존 세 패널과 신규 패널의 대칭을 확인한다.",
        "규칙과 합법 행동 가치를 모두 다시 계산한다.",
        "중복을 독립 표본으로 세면 실패한다.",
        "W05",
        "PANEL.json",
        "7553개 행동 확인",
    ),
    "Q02": (
        "P0-A 미지의 지평",
        "48회에서 첫 판단과 보완 배정을 집행한다.",
        "선택한 미래 신호만 두 쌍 뒤 공개한다.",
        "후속 국면·남은 개수·미구매 결과 누설을 거부한다.",
        "Q01",
        "AUDIT.json",
        "고정 계산량에서 방향 재현",
    ),
    "Q03": (
        "P0-A 중간 예산",
        "쌍당 208회로 집중과 분산을 대조한다.",
        "96과 112의 국면별 최저 손실을 합산한다.",
        "홀수 비용을 숨기면 실패한다.",
        "Q02",
        "MIDDLE.md",
        "유한 패널에 한정",
    ),
    "Q04": (
        "P0-B 8 ms",
        "시간 제한에서 연장·동전·기존 엔진을 함께 측정한다.",
        "결정 이전 동일성과 세 종류의 기한을 분리한다.",
        "강제 종료를 배정 성공으로 세지 않는다.",
        "W01",
        "WALL.md",
        "원래 엔진 유지",
    ),
    "Q05": (
        "P1-B 슬롯",
        "남는 슬롯의 손자 선점을 무작위와 대조한다.",
        "캐시 적중과 원게임 손익을 별도 검산한다.",
        "실평가 행 비용 누락을 거부한다.",
        "W03",
        "SLOT.md",
        "빈 슬롯 유지",
    ),
    "Q06": (
        "P1-C 부호",
        "Gen2에서 계열을 제외하고 8개 관측기를 학습한다.",
        "KT와 두 예측기의 오차 항등식을 계산한다.",
        "미지 계열의 표적이나 평가기 재보정을 금한다.",
        "W04",
        "SIGN.md",
        "정책 손익을 별도 평가",
    ),
    "Q07": (
        "P1-A·E 제어 결합",
        "U와 고정·우도·재진입·부호 모형을 비교한다.",
        "입력 순서와 오델로 제외 효과를 분해한다.",
        "표본 MSE 감소만으로 승격하지 않는다.",
        "Q06",
        "SCORE.json",
        "U를 저예산 대조로 유지",
    ),
    "Q08": (
        "P1-D 대국",
        "3개 훈련 표적을 9환경에서 교차한다.",
        "정확해 판독과 양쪽 좌석 대국을 구분한다.",
        "선호하는 초기화만 고르거나 미완주를 배제하지 않는다.",
        "W07",
        "ARENA.md",
        "방문분포 유지",
    ),
    "Q09": (
        "P0-C 자동 검사",
        "전체 이력과 외부 실행 자산이 필요한 검사를 복구한다.",
        "기존 서식 게이트와 독립 연구 검사를 모두 읽는다.",
        "기존 실패를 성공으로 재분류하지 않는다.",
        "Z01",
        "CI.md",
        "저장소 전체 미해결",
    ),
    "Q10": (
        "통합",
        "원 연구 목표와 개발 기능의 차이를 명시한다.",
        "상위 DAG와 원자료를 복구한다.",
        "기존 영수증 상속을 거부한다.",
        "W08",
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
        *(ROOT / "tools/v13").glob("online_*"),
        *(ROOT / "tests").glob("test_v13_online*.py"),
        ROOT / ".github/workflows/tests-gate.yml",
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
            nodes.append(node("Q10"))
        nodes.append(dict(n, parents=n["parents"] + JOINS.get(k, [])))
    a.update(
        nodes=nodes,
        schema="quartz.v13.production-plan.7",
        kind="development-only QUARTZ CLIPR unknown horizon",
        date_kst="2027-01-01",
        parent_dag=h.PIN,
        online_base=BASE,
        online_bindings=bindings(),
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
            require(n["evidence"] in a["online_bindings"], "link")
        g[k] = n
    require(len(g) == 110 and all(n["repair"] in g for n in g.values()), "coverage")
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
        and ci["same_ast"] is True
        and ci["original_format_gate"] == "FAIL"
        and ci["global_release"] is False,
        "CI",
    )
    lanes = r["PANEL"]["lanes"]
    require(
        len(lanes) == 5
        and sum(v["actions"] for v in lanes.values()) == 7553
        and all(v["n"] == 256 and v["shared"] == [0, 0, 0] for v in lanes.values()),
        "panel",
    )
    pins = r["AUDIT"]["pins"]
    require(
        pins["stream"] == digest(DATA / "STREAM.json") == r["ENDPOINTS"]["live"]
        and pins["endpoints"] == digest(DATA / "ENDPOINTS.json")
        and pins["panel"]
        == r["PANEL"]["origin"]["panel"]
        == r["STREAM"]["panel"]
        == r["ENDPOINTS"]["panel"],
        "provenance",
    )
    fits = r["MODEL"]["folds"]
    require(
        len(fits) == 4
        and set(fits["othello"]["test"]) == {"othello6", "othello8"}
        and all(
            not set(f["train"]).intersection(f["test"])
            and set(f["train"] + f["test"]) == lanes.keys()
            and f["error"] < 1e-10
            and f["steps"] == 28
            for f in fits.values()
        ),
        "fold",
    )
    a = r["ARENA"]
    games = a["games"]
    require(
        a["prior"] == digest(h.DATA / "TRAIN.json")
        and len(games) == 324
        and len(
            {
                (x["training_seed"], x["lane"], x["rank"], x["treatment"], x["q_seat"])
                for x in games
            }
        )
        == 324
        and sum(x["turns"] for x in games) == 15574,
        "games",
    )
    for policy in ("mask", "proof"):
        x = Counter(g["result"] for g in games if g["treatment"] == policy)
        t = a["summary"][policy]["all"]["total"]
        require(
            sum(x.values()) == t["n"] == 162 and all(x[k] == t[k] for k in "WDLC"),
            "results",
        )
    for ix, m in enumerate(("Gen2-174", "Combo171")):
        check_run(r, m, ix)


def check_run(r, m, ix):
    x, y, w = [r[k]["results"][m] for k in ("SCORE", "AUDIT", "MIDDLE")]
    feedback = r["FEEDBACK"]
    rec = feedback["results"][m]
    delta = r["DELTA"]
    d = delta["results"][m]
    require(
        delta["source"] == digest(ROOT / "tools/v13/online_delta.py")
        and delta["stream"] == digest(DATA / "STREAM.json")
        and delta["post_hoc"] is True
        and d["n"] == rec["n"]
        and d["estimate"] == rec["controlled"]
        and d["queries"] == 2 * d["changed"]
        and (d["changed"], d["nonzero"]) == [(122, 14), (154, 15)][ix],
        "selected feedback",
    )
    require(
        feedback["score"] == digest(DATA / "SCORE.json")
        and feedback["source"] == digest(ROOT / "tools/v13/online_feedback.py")
        and feedback["post_hoc"] is True
        and rec["n"] == x["n"] // 2
        and rec["target"] == x["orders"]["forward"]["u"]["margin"]
        and rec["variance_raw"] >= rec["variance_controlled"] >= 0
        and [
            rec[q]
            for q in (
                "raw",
                "controlled",
                "target",
                "variance_raw",
                "variance_controlled",
            )
        ]
        == [[28, 18, 23, 80.5, 33.5], [44, 22, 29, 100.5, 41.5]][ix],
        "feedback",
    )
    require(
        x["support"] == y["support"] == w["support"]
        and x["n"] == 1121
        and y["max_error"] < 1e-12
        and r["STREAM"]["models"][m]["checkpoint"]
        == r["ENDPOINTS"]["models"][m]["checkpoint"],
        "support",
    )
    for arm in ("first", "coin", "u", "reentry"):
        paid = x["orders"]["forward"][arm]
        ref = y["work"][arm]
        require(
            all(ref[k] == v for k, v in paid["work"].items())
            and ref["buy"] == paid["paid"]
            and ref["regret"] == paid["loss"],
            "actual",
        )
    for method in r["NUMERIC"]["results"][m].values():
        require(
            method["size"] == 1121
            and abs(
                method["candidate_mse"]
                - method["baseline_mse"]
                - method["cross_term"]
                - method["update_energy"]
            )
            < 1e-14,
            "MSE",
        )
    for order in ("forward", "reverse"):
        a = x["orders"][order]
        branch = w["orders"][order]
        for mode, z in a.items():
            mask = z["mask"]
            require(
                len(mask) == 1121
                and mask[-1] in "01"
                and all(mask[i : i + 2] in ("01", "10") for i in range(0, 1120, 2))
                and z["paid"] == mask.count("1")
                and z["work"]["sims"] == 119072 + 112 * int(mask[-1])
                and z["uniform"] == y[order]["fair"] == z["completed"] + z["margin"]
                and sum(z["lane"].values()) == z["loss"],
                "pair",
            )
            if mode in y[order]["methods"]:
                require(z["completed"] == y[order]["methods"][mode]["regret"], "regret")
        require(
            branch["pairs"] == 560
            and branch["complete_sims"] == 116480
            and branch["odd_forced_short"]["sims"] == 119072
            and branch["u_original"]["extra_visits"] == 112 * a["u"]["odd"]
            and a["u"]["completed"]
            == branch["totals"]["u"]
            < branch["relaxed"]["unconstrained"]
            <= branch["totals"]["oracle"],
            "comparison",
        )
        wall = r["WALL"]["results"][m][order]["totals"]
        require(
            len(wall) == 6
            and wall["native"]["regret"] == 1
            and all(
                v["n"] == v["calls"] == 1280
                and v["slots"] == 15360
                and v["rows"] == 8874
                and v["rtt_miss"] == v["server_miss"] == 0
                for v in wall.values()
            ),
            "wall",
        )
    for tag, arms in r["SLOT"]["results"][m]["total"].items():
        require(
            all(
                s["calls"] == 1280
                and s["slots"] == 15360
                and s["sims"] == arms["none"]["sims"]
                for s in arms.values()
            )
            and arms["random"]["rows"] == arms["coverage"]["rows"] == 14750
            and arms["none"]["rows"] == 8874
            and arms["coverage"]["loss"]
            == {"short": (94, 77), "long": (43, 32)}[tag][ix],
            "slot",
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
