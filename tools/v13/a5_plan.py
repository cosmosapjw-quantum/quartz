"""Validate the frozen alpha.5 experiments and the bounded chess handoff."""

import argparse
import json
from . import a4_plan as p, a5_review as review, a5_elo as e
from .dev_replay import require, digest, DEV

ROOT = p.ROOT
DOC = p.DOC.with_name("quartz-alpha5-20270101")
PLAN = p.PLAN.with_name("quartz-v1.3-production-alpha5-20270101")
PIN = "7d6d0e7c7415f5463e8a092e3a405210fa45120f8a0ee42555a0b157108a483d"
BASE = "c0f97101ba5ba53abfcd3e9347c79cd6c0bb4293"
MAIN = {
    "A5VALUE": (
        "VALUE.md VALUE.json OPEN.json PROTOCOL.md",
        "Recheck flat roots, orbits, WDL signs and held-out counts",
        "A4VARIETY",
    ),
    "A5DEADLINE": (
        "DEADLINE.md DEADLINE.json",
        "Reconcile all restarts and abandon stale sessions",
        "A4FAULT",
    ),
    "A5LEGACY": (
        "LEGACY.md LEGACY.json",
        "No P2 inference from mismatched work and model pairs",
        "A4COST",
    ),
    "A5TRAIN": (
        "TRAIN.md MODEL.json CHECK.json EFFECT.json",
        "Require paired initial states, orders, loss masks and CPU replay",
        "A5VALUE",
    ),
    "A5REVIEW": (
        "REVIEW.md REVIEW.json",
        "Check paired quality and work simultaneously",
        "A5TRAIN",
    ),
}
EXTRA = [
    (
        "A5ELO",
        ["A4REVIEW"],
        "ELO.md",
        "Reject disconnected ratings, fabricated pairs and repeated looks without risk accounting",
    ),
    (
        "A5CHESS",
        ["A5TRAIN", "A5REVIEW", "A5ELO"],
        "CHESS.md PILOT.json",
        "Enforce disjoint direct evaluation, legal moves and no Stockfish labels",
    ),
    (
        "A5FIXED",
        ["A5CHESS"],
        "FIXED.json REPLAY.json",
        "Separate fixed work from clock games and preserve incomplete pairs",
    ),
    (
        "A5RESUME",
        ["A5FIXED"],
        "RESUME.json",
        "Restart each capped history, keep the primary analysis intact",
    ),
    (
        "A5SWITCH",
        ["A5ELO", "A5RESUME"],
        "TRANSITION.md",
        "Bind the immutable anchor and seal the entire attempt before switching",
    ),
    (
        "A5RESTART",
        ["A5CHESS"],
        "RESTART.md RESTART.json",
        "Require equal tensors and losses on cold restart",
    ),
]
NEXT = [
    (
        "A6RULES",
        ["A5RESUME", "A5DEADLINE"],
        "Run uncapped fixed work with explicit adjudication and wall clock accounting, confirm independent chess rules",
    ),
    (
        "A6STATE",
        ["A5RESTART", "A6RULES"],
        "Recover the whole data queue, game and RNG state from process termination without duplicate optimizer steps",
    ),
    (
        "A6MIX",
        ["A5TRAIN", "A6STATE"],
        "Freeze a new disjoint protocol and compare external-opponent contribution against Quartz-only replay with matched work",
    ),
    (
        "A6RATING",
        ["A5SWITCH", "A6MIX"],
        "Record frozen-anchor and adjacent trajectories separately, verify receipts, test score saturation and seat imbalance",
    ),
    (
        "A6REVIEW",
        ["A5LEGACY", "A6RATING"],
        "Determine unattended training readiness and assess equal-cost strength independently of full release",
    ),
]


def read(name):
    return json.loads((DOC / (name + ".json")).read_text())


def check():
    data, model, check, reviewed, pilot, fix, rep, resume, restart = map(
        read, "VALUE MODEL CHECK REVIEW PILOT FIXED REPLAY RESUME RESTART".split()
    )
    for record in [
        data,
        model,
        check,
        reviewed,
        pilot,
        fix,
        rep,
        resume,
        restart,
        read("EFFECT"),
    ]:
        require(
            all(type(record[k]) is type(x) and record[k] == x for k, x in DEV.items()),
            "development only",
        )
    require(
        data["n"] == 2962
        and data["actions"] == 16490
        and data["summary"]["train/flat"] == 1108
        and data["openings"] == digest(DOC / "OPEN.json"),
        "data",
    )
    require(
        model["source"] == digest(ROOT / "tools/v13/a5_train.py")
        and model["protocol"] == digest(DOC / "PROTOCOL.md")
        and check["model"] == read("EFFECT")["model"] == digest(DOC / "MODEL.json"),
        "binding",
    )
    require(
        len(model["fits"]) == len(check["fits"]) == 18
        and len({f["checkpoint"] for f in model["fits"]}) == 18,
        "models",
    )
    for seed in (4109201, 4109202, 4109203):
        rows = [f for f in model["fits"] if f["seed"] == seed]
        require(
            {r["arm"] for r in rows} == set(review.tr.ARMS)
            and len({(r["initial"], r["order"]) for r in rows}) == 1
            and all(r["steps"] == 385 and r["verified_reload"] for r in rows),
            "paired updates",
        )
    require(
        all(
            x["old_argmax_mismatch"] == x["eval_regret_mismatch"] == 0
            for x in check["fits"]
        ),
        "CPU replay",
    )
    chosen = next(
        f["checkpoint"]
        for f in model["fits"]
        if f["seed"] == 4109201 and f["arm"] == "TR-V1"
    )
    require(
        chosen
        == reviewed["weights"]["TR"]
        == pilot["reference"]
        == pilot["fit"]["parent"]
        == fix["model"]["base"],
        "frozen initial",
    )
    require(
        reviewed["turns"] == reviewed["replay"]["turns"] == 2498
        and reviewed["replay"]["training_orbit"] == 0
        and reviewed["replay"]["games"] == 54,
        "review",
    )
    ci = review.intervals(reviewed["rows"])
    require(
        all(abs(ci[k] - val) < 1e-10 for k, val in reviewed["screen"].items())
        and not reviewed["passed"]
        and ci["ratio_p95"] > 0.70
        and read("LEGACY")["formal_P2"] is False,
        "no promotion",
    )
    require(
        pilot["source"] == digest(ROOT / "tools/v13/a5_chess.py")
        and rep["pilot"] == digest(DOC / "PILOT.json")
        and rep["fixed"] == digest(DOC / "FIXED.json"),
        "pilot binding",
    )
    require(
        pilot["fit"]["child"] == restart["original_checkpoint"] == fix["model"]["new"]
        and restart["target_hash"] == restart["resumed_hash"]
        and restart["losses"] == pilot["fit"]["losses"]
        and restart["equal_tensors"] == 67
        and restart["restored_state_matches"],
        "recovery",
    )
    require(
        rep["counts"]["eval"]["training_overlap"]
        == rep["counts"]["fixed"]["training_overlap"]
        == pilot["overlap"]
        == 0
        and pilot["fit"]["rows"] == 1093,
        "training exposure",
    )
    require(
        pilot["rating"]["diagnostic"]
        and not pilot["rating"]["crossed"]
        and fix["void"]
        and not resume["crossed"]
        and resume["primary"] == fix["protocol"]
        and len(resume["extension"]) == fix["wdlc"][3] == 4,
        "capped",
    )
    for x in [pilot["rating"], fix["complete_only"], resume["complete_only"]]:
        require(
            x["target"] == e.TARGET
            and x["threshold_score"] == e.TARGET_SCORE
            and x["lower_elo"] < 0 < x["upper_elo"],
            "uncertainty",
        )


def build():
    require(digest(p.PLAN / "DAG.json") == PIN, "alpha4")
    plan = p.load()

    def add(k, parents, work, files, condition, recover):
        evidence = [str((DOC / x).relative_to(ROOT)) for x in files.split()]
        require(all((ROOT / q).is_file() for q in evidence), "evidence")
        plan["nodes"].append(
            dict(
                id=k,
                parents=parents,
                title=k,
                work=work,
                experiment=work,
                output=evidence[0],
                evidence=evidence,
                check=condition,
                negative_test="Reject missing evidence, drift or claim beyond observed scope",
                repair=recover,
                status="executed",
            )
        )

    for item in plan["followup"]:
        key = item["id"]
        files, condition, recover = MAIN[key]
        add(key, item["parents"], item["task"], files, condition, recover)
    for key, parents, files, work in EXTRA:
        add(key, parents, work, files, work, parents[0])
    paths = [
        PLAN / "PLAN_KO.md",
        ROOT / "quartz/elo.py",
        ROOT / ".github/workflows/quartz-alpha5.yml",
        *DOC.glob("*.md"),
        *DOC.glob("*.json"),
        *(ROOT / "tools/v13").glob("a5_*.py"),
        *(ROOT / "tests").glob("test_v13_a5_*.py"),
    ]
    bound = {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths)}
    plan.update(
        schema="quartz.v13.production-plan.14",
        parent_dag=PIN,
        alpha5_base=BASE,
        alpha5_bindings=bound,
        chess=dict(
            mode="bounded_development",
            unattended=False,
            threshold_crossed=False,
            external_calibration=False,
        ),
        followup=[
            dict(id=k, parents=deps, task=work, status="planned")
            for k, deps, work in NEXT
        ],
    )
    return plan


def validate(x):
    check()
    require(x == build(), "binding or DAG drift")
    seen = set()
    for node in x["nodes"] + x["followup"]:
        require(node["id"] not in seen and set(node["parents"]) <= seen, "edge")
        seen.add(node["id"])
    require(
        len(x["nodes"]) == 153
        and len(seen) == 158
        and not x["can_launch"]
        and not x["can_publish"]
        and x["release"] == "HOLD"
        and x["prototype"]["version"] == "1.3.0-alpha.4",
        "authority",
    )
    return x


def load():
    return validate(json.loads((PLAN / "DAG.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--changed", nargs="+")
    parser.add_argument(
        "--require", choices=["integrated", "C08", "F01", "P01", "unattended"]
    )
    args = parser.parse_args()
    if args.write:
        plan = validate(build())
        (PLAN / "DAG.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    x = load()
    print(
        json.dumps(
            dict(
                nodes=len(x["nodes"]),
                followup=len(x["followup"]),
                chess=x["chess"],
                affected=p.parent.prior.impact(x, args.changed or []),
                full=x["release"],
            )
        )
    )
    if args.require not in (None, "integrated"):
        raise SystemExit("No such authorization in the development results")
