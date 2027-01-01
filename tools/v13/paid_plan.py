"""Extend the January graph while keeping original evidence and release gates sealed."""

import argparse
import json
from pathlib import Path
from . import jan_plan as h, recovery
from .dev_replay import DEV, require, digest

ROOT = h.ROOT
DATA = ROOT / "docs/research/quartz-paid-20270101"
PLAN = h.PLAN.with_name("quartz-v1.3-production-paid-20270101")
PIN = "2bdc68de75dff115ae41f1151f3b4b01257c320703645b8723f3244e4369d9e8"
BASE = "fc8d5f14ba433e3338bdf1ffcaefcdf148c1c6e4"
DEPS = {
    "W01": ["Z02", "Z05"],
    "W02": ["Z03", "Z04", "Z05"],
    "W03": ["Z06", "Z07"],
    "W04": ["W03", "Z08"],
    "W05": ["W04"],
    "W06": ["W05", "W01"],
    "W07": ["Z09"],
    "W08": ["Z10", "Y13", "W01", "W02", "W04", "W06", "W07"],
}
JOINS = {"X10": ["W01", "W02"], "X11": ["W04", "W06", "W07"], "X12": ["W08"]}
SPEC = {
    "W01": (
        "P0-1 기한",
        "필수 및 선택 검사 시점을 분리한다.",
        "경계 양쪽과 실제 프레임을 검산한다.",
        "생략 근거 누락과 이중 차감을 거부한다.",
        "Z02",
        "DEADLINE.md",
        "과거 실패의 원인 미확정",
    ),
    "W02": (
        "P0-2 전이표",
        "동기 반환을 유지하며 버킷 초기 예약을 지연한다.",
        "CPU 순서와 9환경 GPU 작업량을 대조한다.",
        "혼합 순서에서만 빨라지는 후보를 보류한다.",
        "Z03",
        "MEMGPU.md",
        "기준 유지",
    ),
    "W03": (
        "P1-1 한 잎",
        "실제 미스에 추가 평가를 삽입한다.",
        "단기 접두와 160회 대조, 행과 키를 확인한다.",
        "동가치 행동 변경을 이득으로 세면 실패한다.",
        "Z06",
        "EIGHT.json",
        "현 표본에서 승격 제외",
    ),
    "W04": (
        "P1-2·3 변화와 가치",
        "계열 제외 모형, 지연 피드백과 거절 집합의 추가 구매를 검사한다.",
        "실제 7개 정책 및 무작위 보충을 재계산한다.",
        "미선택 정보 사용과 비용 누락을 거부한다.",
        "W03",
        "MATH.md",
        "증분 가치 미확인",
    ),
    "W05": (
        "P1-3 지평 및 배정",
        "새 국면에서 불확실성과 세 결합 규칙을 양방향 검증한다.",
        "환경 내 배정 및 오델로 제외 효과를 분리한다.",
        "특정 순서의 승리를 재진입의 우위로 인정하지 않는다.",
        "W04",
        "PRODUCT.md",
        "U는 후속 기준",
    ),
    "W06": (
        "P1-3 단일 트리",
        "48회에서 현재 트리의 연장 비트를 송신한다.",
        "동일 국면별 최종 응답과 계산량을 검사한다.",
        "미리 센 기회 수를 일반 온라인 중단으로 취급하지 않는다.",
        "W05",
        "CONTINUE.md",
        "실시간 검증 필요",
    ),
    "W07": (
        "P1-4 훈련",
        "세 표적과 세 초기화를 교차한다.",
        "가치 오차, 방어 및 계열 기여를 검사한다.",
        "특정 계열의 기여로 운영 표적을 변경하지 않는다.",
        "Z09",
        "TRAIN.md",
        "방문 유지",
    ),
    "W08": (
        "통합 판정",
        "개발 근거를 고정하고 되돌림 경로를 확인한다.",
        "모든 신규 노드의 출하 하위 경로를 계산한다.",
        "개발 증거에서 출하 권한을 생성하면 실패한다.",
        "Y13",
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
        *(ROOT / "tools/v13").glob("paid_*"),
        *(ROOT / "tests").glob("test_v13_paid*.py"),
        ROOT / "tests/test_v13_deadline.py",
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
            nodes.append(node("W08"))
        nodes.append(dict(n, parents=n["parents"] + JOINS.get(k, [])))
    a.update(
        nodes=nodes,
        schema="quartz.v13.production-plan.6",
        kind="development-only QUARTZ CLIPR paid evaluation and renewal",
        date_kst="2027-01-01",
        parent_dag=h.PIN,
        paid_base=BASE,
        paid_bindings=bindings(),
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
            require(n["evidence"] in a["paid_bindings"], "link")
        g[k] = n
    require(len(g) == 100 and all(n["repair"] in g for n in g.values()), "coverage")
    for k in DEPS:
        require(
            {"C08", "F01", "P01", "P02"} <= recovery.affected(g, [k]), "release graph"
        )
    return g


def check(r):
    require(
        len(r) == 20
        and all(
            all(z[k] == v and type(z[k]) is type(v) for k, v in DEV.items())
            for z in r.values()
        ),
        "scope",
    )
    for label, n, roots, stages in [
        ("eight", 12, 0, 12),
        ("delayed", 2, 2, 0),
        ("ample", 2, 0, 2),
    ]:
        for build in ("base", "tree", "charge"):
            x = r["DEADLINE"]["groups"][label][build]
            require(
                (x["n"], x["root_only"], x["stage_deadline"]) == (n, roots, stages),
                "deadline",
            )
    require(
        r["MEMORY"]["binaries"] == r["MEMGPU"]["binaries"]
        and r["MEMGPU"]["requests"] == 2304,
        "TT",
    )
    for label, total in (("PANEL", 7571), ("FRESH", 7594)):
        lanes = list(r[label]["lanes"].values())
        require(
            len(lanes) == 5
            and sum(x["actions"] for x in lanes) == total
            and all(x["n"] == 256 for x in lanes),
            "panel",
        )
        if label == "FRESH":
            require(
                all(
                    x["orbits"] == 256
                    and x["shared_orbits_paid"] == x["shared_orbits_jan"] == 0
                    for x in lanes
                ),
                "overlap",
            )
    fit = r["TRAIN"]
    require(
        len(fit["fits"]) == 9 and fit["rows"] == 3025 and len(set(fit["seeds"])) == 3,
        "fits",
    )
    for seed in fit["seeds"]:
        group = [x for x in fit["fits"] if x["seed"] == seed]
        require(
            {x["treatment"] for x in group} == {"visit", "mask", "proof"}
            and len({(x["initial"], x["order"]) for x in group}) == 1
            and all(x["steps"] == 255 and x["verified_reload"] is True for x in group),
            "training",
        )
    require(
        len(r["MODEL"]["folds"]) == 4
        and all(
            x["steps"] == 28
            and x["params"] == 3193
            and not set(x["train"]).intersection(x["test"])
            for x in r["MODEL"]["folds"].values()
        ),
        "folds",
    )
    require(
        r["SIX"]["results"]["Gen2-174"]["total"]["opportunities"] == 765, "calibration"
    )
    require(
        r["EXTRA"]["live"] == digest(DATA / "LIVE.json")
        and r["CONTINUE"]["product"]
        == r["PRODUCT_AUDIT"]["product"]
        == digest(DATA / "PRODUCT.json"),
        "binding",
    )
    for m in ("Gen2-174", "Combo171"):
        check_leaf(r, m)
        check_cpu(r, m)


def check_leaf(r, m):
    ref = r["EIGHT"]["results"][m]["total"]
    s = r["LIVE"]["results"][m]
    x = s["totals"]
    lanes = list(s["lanes"].values())
    require(
        len(lanes) == 5
        and ref["opportunities"] == 480
        and ref["loss_cpu"] == x["cpu"] == sum(z["cpu"] for z in lanes)
        and ref["loss_gpu"] == x["gpu"] == sum(z["gpu"] for z in lanes),
        "endpoints",
    )
    require(
        set(x["loss"])
        == {"alternate", "legacy", "kt", "absolute", "rank", "likelihood", "reopen"},
        "arms",
    )
    for mode, loss in x["loss"].items():
        y = r["INDEPENDENT"]["results"][m]["totals"][mode]
        w = s["work"][mode]
        require(
            w == s["work"]["alternate"]
            and w["buys"] == y["buy"] == 240
            and y["tickets"] == 480
            and all(w[k] == y[k] for k in ("calls", "slots", "rows", "sims")),
            "equal work",
        )
        for z in lanes:
            mask = z["masks"][mode]
            require(
                len(mask) == 96
                and sum(mask) == 48
                and set(mask) == {0, 1}
                and max(z["gains"]) == 0
                and z["cpu"] - sum(u * g for u, g in zip(mask, z["gains"], strict=True))
                == z["loss"][mode],
                "mask",
            )
        require(
            loss == sum(z["loss"][mode] for z in lanes) == y["regret"]
            and x["at72"][mode] == y["regret_72_mean"] == (loss + x["gpu"]) / 2,
            "regret",
        )
    extra = r["EXTRA"]["results"][m]
    e = extra["totals"]
    require(
        e["buy"] == 360
        and e["shadow"] == 240
        and e["extra"] == 120
        and e["shadow_regret"] == x["loss"]["reopen"]
        and extra["expected_regret"] == x["at72"]["reopen"]
        and e["sims"] == w["sims"]
        and all(e[k] == w[k] + 120 for k in ("calls", "slots", "rows")),
        "supplement",
    )
    for u in r["NUMERIC"]["scores"][m].values():
        require(
            u["size"] == 480
            and abs(
                u["candidate_mse"]
                - u["baseline_mse"]
                - u["update_energy"]
                - u["cross_term"]
            )
            < 1e-15,
            "identity",
        )


def check_cpu(r, m):
    prior = r["CPU"]["results"][m]
    end = r["MATCHED"]["results"][m]["total"]
    require(
        prior["short"] == end["cpu48"] == r["BURST"]["results"][m]["total"][0]["loss"]
        and prior["long"] == end["cpu160"],
        "horizon",
    )
    for policies in prior["orders"].values():
        require(
            all(
                z["work"]["sims"] == 28528 and z["mask"].count("1") == 133
                for z in policies.values()
            ),
            "CPU",
        )
    live = r["CONTINUE"]["results"][m]
    x = r["PRODUCT"]["results"][m]
    audit = r["PRODUCT_AUDIT"]["results"][m]
    require(
        r["FRESH"]["origin"]["panel"]
        == r["PRODUCT"]["meta"]["panel"]
        == r["CONTINUE"]["meta"]["panel"]
        and x["support"] == audit["support"]
        and x["work"] == audit["work"]
        and x["n"] == 1102,
        "support",
    )
    for order in ("forward", "reverse"):
        for mode, z in x["orders"][order].items():
            mask = z["mask"]
            require(
                len(mask) == 1102
                and set(mask) == {"0", "1"}
                and mask.count("1") == 551
                and z["loss"]
                == audit["orders"][order][mode]["total"]["loss"]
                == x["short"] - sum(w["gain"] for w in z["lanes"].values()),
                "decision",
            )
    for mode in ("uncertainty", "reentry_product"):
        z = live[mode]
        require(
            z["tickets"] == 1103
            and z["buys"] == 551
            and z["regret"] == x["orders"]["forward"][mode]["loss"]
            and all(z[k] == t for k, t in x["work"].items()),
            "retained root",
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
