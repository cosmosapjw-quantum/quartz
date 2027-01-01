"""Read-only QUARTZ January research plan. No production receipt or launcher."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import deep_plan as h, recovery
from .dev_replay import DEV, require, digest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/research/quartz-20270101"
PLAN = h.PLAN.with_name("quartz-v1.3-production-20270101")
PIN = "a643ed57c56534fc311d0d1d501cb2459415f693b69b3b266b48a72a667d467d"
BASE = "00237de0c3e155c554a5d9cdf7e913f4d1563ae3"
DEPS = {
    "Z01": ["Y01", "Y04", "Y11"],
    "Z02": ["Z01", "Y05"],
    "Z03": ["Z02"],
    "Z04": ["Z03"],
    "Z05": ["Z04", "Y03"],
    "Z06": ["Z01", "Y06", "Y12"],
    "Z07": ["Z06", "Y07", "Y09"],
    "Z08": ["Z07", "Y08"],
    "Z09": ["Z01", "Y10"],
    "Z10": ["Y13", "Z05", "Z07", "Z08", "Z09"],
}
JOINS = {"X10": ["Z05"], "X11": ["Z07", "Z08", "Z09"], "X12": ["Z10"]}
# Title, intervention, check, negative control, repair, evidence, decision.
SPEC = {
    "Z01": (
        "출처와 비용",
        "동결 RC와 개발 트리 및 CLIPR 재진입 원전을 대조한다.",
        "옛 제어 계약과 관측기 경계를 유지한다.",
        "게임별 튜닝이나 가중치의 제어권 인수를 거부한다.",
        "Y01",
        "DESIGN.md",
        "동결 유지",
    ),
    "Z02": (
        "P0-A 기한과 루트 보존",
        "요청 기한을 내부 검사에 반영하고 중복 통계를 제거한다.",
        "가상 시계의 동일 응답과 실제 시계의 왕복을 각각 확인한다.",
        "검색 초과가 없어도 서버와 전송 초과를 누락하면 실패한다.",
        "Z01",
        "WALL.json",
        "기존 키에서 초과 잔존",
    ),
    "Z03": (
        "반환 경로 분해",
        "표 재사용과 엔진 해제의 경과 시간을 분리 계측한다.",
        "CPU 네 조건과 GPU 교차에서 계측 부작용을 보존한다.",
        "CPU 잔여 비율을 GPU 전체 시간에 적용하지 않는다.",
        "Z02",
        "DROP.json",
        "엔진 해제 비용 확인",
    ),
    "Z04": (
        "회수 비용 추정",
        "계측 표본을 합쳐 비음수 최소제곱을 한 번 적용한다.",
        "표본수와 단위 및 예측 부족분을 공개한다.",
        "새 시드에 재적합하거나 추정치를 상한으로 쓰면 기각한다.",
        "Z03",
        "PROFILE.json",
        "국소 추정만 허용",
    ),
    "Z05": (
        "P0-B 행동과 비용 대조",
        "가상 행동을 대조하고 새 시드에서 옵션 블록 허용식의 값을 검사한다.",
        "두 대조군의 초과와 실제 작업량 및 선택 변화를 모두 보존하고 217수 전술 회귀를 재검한다.",
        "계측 없는 하위군 누락과 실시간 행동 변화를 무비용으로 보는 해석을 거부한다.",
        "Z02",
        "FRESH.json",
        "실시간 우위 미확정, release 전술 회귀 확인, debug 재검 필요",
    ),
    "Z06": (
        "P1-A와 E 정확해와 순위",
        "다섯 환경의 모든 행동 가치를 별도 구현으로 확인하고 6칸 연장을 검산한다.",
        "실행 중 이력만 이용하고 구매 수와 GPU 행 수를 대조한다.",
        "사후 정답이 제어기로 들어가면 중단한다.",
        "Y06",
        "INDEPENDENT.json",
        "6칸 결정 재현",
    ),
    "Z07": (
        "P1-B와 E2 재진입과 순차 배정",
        "8칸에서 적격성 사전 조사 없이 6개 정책을 실행한다.",
        "자동 종료 비용과 구매, 지연 공개, 정책별 후회 및 계열 평균을 확인한다.",
        "우도 대조를 빼거나 CPU 연장을 GPU 재평가로 세면 기각한다.",
        "Z06",
        "STREAM.json",
        "평가기 의존성 잔존",
    ),
    "Z08": (
        "P1-C 절대 이득과 자유 정지",
        "계열을 뺀 6칸 훈련에서 8칸의 연장 여부를 예측한다.",
        "영 비용, 강제 쿼터, 단기 및 장기 대조를 구분하고 관측기의 부호와 오차를 검사한다.",
        "평가 계열 유입과 가변 비용을 동일 예산으로 취급하는 해석을 거부한다.",
        "Z06",
        "GAIN.json",
        "실비 하 자유 정지 미확정",
    ),
    "Z09": (
        "P1-D 훈련 표적",
        "세 초기화와 세 개시의 두 좌석을 교차한다.",
        "아홉 환경에서 미완주 범위와 계열 균등 점수를 복원한다.",
        "누락 조합, 미완주 무승부 대체, 재사용 대국 중복 합산을 거부한다.",
        "Y10",
        "ARENA.json",
        "새로운 훈련 우위 주장 보류",
    ),
    "Z10": (
        "복구와 발행 검증",
        "독립 경로에서 Git 번들과 원자료를 확인하고 선행 판정을 보존한다.",
        "기존 계약과 새 증거를 모두 고정하고 실시간, 학습, 탐색의 미결 사항을 분리한다.",
        "구 영수증 승계와 검증 실패를 무시한 승격을 거부한다.",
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
        *(ROOT / "tools/v13").glob("jan_*"),
        *(ROOT / "tests").glob("test_v13_jan*.py"),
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
            nodes.append(node("Z10"))
        nodes.append(dict(n, parents=n["parents"] + JOINS.get(k, [])))
    a.update(
        nodes=nodes,
        schema="quartz.v13.production-plan.5",
        kind="development-only QUARTZ CLIPR follow-up",
        date_kst="2027-01-01",
        parent_dag=h.PIN,
        jan_base=BASE,
        jan_bindings=bindings(),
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
            require(n["evidence"] in a["jan_bindings"], "link")
        g[k] = n
    require(len(g) == 92 and all(n["repair"] in g for n in g.values()), "coverage")
    for k in DEPS:
        require(
            {"C08", "F01", "P01", "P02"} <= recovery.affected(g, [k]), "release graph"
        )
    return g


def check(r):
    from .jan_conditional import compute

    require(
        len(r) == 20
        and all(
            all(
                z.get(k) is v if isinstance(v, bool) else z.get(k) == v
                for k, v in DEV.items()
            )
            for z in r.values()
        ),
        "scope",
    )
    for k, n, m in [("panel", 1909, 8776), ("EIGHT", 1280, 7563)]:
        a = r[k]
        require(
            a["origin"]["base"] == BASE
            and sum(x[1] for x in a["independent"]) == n
            and sum(x[2] for x in a["independent"]) == m,
            "exact states",
        )
    tree = r["TREE"]
    defense = r["DEFENSE"]
    require(
        defense["binary"] == r["FRESH"]["binaries"][1]
        and defense["oracle"] == dict(legal=217, reply_pairs=46872, safe=[114])
        and set(defense["gpu"]) == {"Gen2-174", "Combo171"},
        "defense identity",
    )
    for flag in ("0", "1"):
        for clock in ("virtual", "wall"):
            z = defense["clock"][flag]["by_clock"][clock]
            require(z["n"] == 50 and z["wrong"] == 0, "wrong defense")
            for v in defense["gpu"].values():
                rows = v["rows"][clock + flag]
                require(
                    v["binary"] == defense["binary"]
                    and [w["i"] for w in rows] == list(range(45))
                    and all(w["sims"] > 0 and w["mode"] == "retained" for w in rows),
                    "missing evaluation",
                )
    profile = r["PROFILE"]
    fresh = r["FRESH"]
    parity = r["PARITY"]
    require(
        tree["binary"]
        == r["WALL"]["binaries"][1]
        == profile["profile"]["binaries"][0]
        == fresh["binaries"][0]
        and r["WALL"]["binaries"][0] == h.PROOF
        and r["DROP"]["groups"]["arena"]["binaries"] == profile["profile"]["binaries"]
        and fresh["binaries"] == parity["binaries"],
        "builds",
    )
    require(
        profile["n"] == 1152
        and profile["coefficient_ns"] == [290222, 0, 5]
        and fresh["patch"] == digest(ROOT / "tools/v13/jan_charge.patch")
        and parity["virtual"]["different_action"] == 0,
        "cost",
    )
    require(
        fresh["overlap"] + fresh["new_histories"] == fresh["distinct"] == 68,
        "histories",
    )
    for rec in (r["WALL"], profile["profile"], fresh):
        counts = Counter(e["version"] + "_" + e["arm"] for e in rec["events"])
        require(
            rec["requests"] == 2304
            and sum(v["rtt"]["n"] for v in rec["breakdown"].values()) == 2304
            and all(
                z["rtt"]["n"] == 576 and counts[k] == z["over"]
                for k, z in rec["breakdown"].items()
            )
            and set(counts) <= rec["breakdown"].keys(),
            "tail events",
        )
    arena = r["ARENA"]
    games = arena["games"]
    counts = Counter(g["result"] for g in games)
    require(
        counts == dict(W=70, D=22, L=68, C=2)
        and all(arena["summary"]["all"]["total"][k] == v for k, v in counts.items())
        and len({(g["lane"], g["seed"], g["rank"], g["q_seat"]) for g in games}) == 162
        and sum(g["turns"] for g in games) == 8846,
        "arena",
    )
    require(r["TRANSFER_LEVEL"]["primary"] == digest(DATA / "TRANSFER.json"), "primary")
    a = r["INDEPENDENT"]
    gain = r["GAIN"]
    require(
        a["zero_extra_suffix_gpu_work"] is True
        and a["equal_evaluator_support"] is True,
        "marginal GPU",
    )
    keys = {"othello6", "othello8", "hex5", "gomoku7", "gravity_connect4"}
    require(
        set(gain["folds"]) == {"othello", "hex5", "gomoku7", "gravity_connect4"},
        "fold count",
    )
    for f, d in gain["folds"].items():
        held = {"othello6", "othello8"} if f == "othello" else {f}
        require(
            set(d["test"]) == held
            and set(d["train"]) == keys - held
            and d["params"] == 3193,
            "family leak",
        )
    weights = {x["model"]: x["checkpoint"] for x in r["REPLICA"]["runs"]}
    for m in ("Gen2-174", "Combo171"):
        x = a["results"][m]
        y = r["STREAM"]["runs"][m]
        z = y["manifest"]
        require(
            z["checkpoint"] == weights[m]
            and z["binary"] == tree["binary"]
            and z["panel"] == r["EIGHT"]["origin"]["panel"]
            and z["policy"] == tree["policy"]
            and z["eligible_for_confirmation"] is False
            and z["eligible_for_release"] is False
            and z["scope"] == "development_only",
            "manifest",
        )
        for s in (x, y):
            lanes = s["lanes"]
            require(
                set(lanes) == keys
                and sum(v["oracle"] for v in lanes.values()) == s["oracle"],
                "oracle",
            )
            if s is x:
                require(
                    sum(v["n"] for v in lanes.values()) == 1632
                    and all(v["bought"] * 2 == v["n"] for v in lanes.values()),
                    "first budget",
                )
            else:
                require(
                    sum(v["arrivals"] for v in lanes.values()) == 744
                    and all(
                        v["arrivals"] - v["automatic"] == 128 for v in lanes.values()
                    ),
                    "stream budget",
                )
            require(
                set(s["totals"])
                == {"alternate", "gap", "static", "likelihood", "reopen", "rank"},
                "baselines",
            )
            for k, v in s["totals"].items():
                require(
                    v["regret" if s is x else "total"]
                    == sum(row["regret"][k] for row in lanes.values()),
                    "loss",
                )
                cost = s["work"][k]
                target = (
                    (1632, 9241, 19584, 156672) if s is x else (744, 5145, 8928, 63104)
                )
                require(
                    tuple(cost[t] for t in ("calls", "real", "slots", "sims"))
                    == target,
                    "compute",
                )
                if s is y:
                    require(
                        set(s["masks"][k]) == keys
                        and all(
                            len(a1) == 128 and set(a1) == {0, 1} and sum(a1) == 64
                            for a1 in s["masks"][k].values()
                        ),
                        "mask",
                    )
        net = gain["runs"][m]
        for k, v in net["lanes"].items():
            require(
                v["arrivals"] == y["lanes"][k]["arrivals"]
                and v["max_abs"] < 1e-12
                and all(
                    v["results"][b]["regret"] == y["lanes"][k][b]
                    for b in ("short", "long")
                ),
                "replay",
            )
        for k, v in net["totals"].items():
            for metric in ("sims", "bought", "regret"):
                require(
                    sum(w["results"][k][metric] for w in net["lanes"].values())
                    == v[metric],
                    "observer budget",
                )
        num = r["NUMERIC"]["results"][m]
        require(
            num["size"] == 640
            and abs(
                num["candidate_mse"]
                - num["baseline_mse"]
                - num["cross_term"]
                - num["update_energy"]
            )
            < 1e-14,
            "error identity",
        )
    require(r["CONDITIONAL"] == compute(), "matched reference")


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
