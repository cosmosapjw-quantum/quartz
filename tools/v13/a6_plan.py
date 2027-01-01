"""Hash-bound production graph. Distinguish executed studies and readiness."""

import argparse
import json
from quartz import evaluate_panel
from . import a5_plan as last, a6_migration as migration
from .dev_replay import digest, require

ROOT = last.ROOT
DOC = last.DOC.with_name("quartz-alpha6-20270101")
PLAN = last.PLAN.with_name("quartz-v1.3-production-alpha6-20270101")
PIN = "9ba45c73d5e5924994ccb1fdd82ba5b802aca57e9508a935cd2c2f1cbf84b27a"
BASE = "07b28f51ad83d2cddcbd05e878081afaa2d90854"
STEPS = [
    (
        "A6RULES",
        [],
        "RULES.md RULES.json",
        "Reconstruct legal sets, outcome, mover-relative planes, repetition and action identity",
    ),
    (
        "A6WIRE",
        ["A6RULES"],
        "WIRE.md WIRE.json MIGRATION.md",
        "Reject invalid FEN, post-terminal actions and live versus historical source substitution",
    ),
    (
        "A6STATE",
        ["A6WIRE"],
        "STATE.md STATE.json",
        "Read two stores after process death and reject divergent cutoffs",
    ),
    (
        "A6PROOF",
        ["A6RULES"],
        "PROOF.json witness.json.gz PROTOCOL.md",
        "Enumerate root legal moves and require independent mate agreement",
    ),
    (
        "A6MIX",
        ["A6PROOF"],
        "FIT.json MIX-PLAN.json mix.pgn",
        "Compare matched natural rows plus proof and masked controls",
    ),
    (
        "A6PANEL",
        ["A5ELO", "A6MIX"],
        "PANEL.md LEDGER.json",
        "Keep a constant reference population and report direct components",
    ),
    (
        "A6RATING",
        ["A6PANEL"],
        "ARENA.json arena.pgn TARGET.md",
        "Replay all paired games, reject human interpretation without cohort evidence",
    ),
    (
        "A6DUAL",
        ["A6MIX"],
        "DUAL.json pairs.json",
        "Check every defense on signed positions and remove policy loss on flat losses",
    ),
    (
        "A6CYCLE",
        ["A6RATING", "A6DUAL", "A6STATE"],
        "CYCLE.json RUN.md",
        "Reload two generations, compare optimizer counter and all independent receipt chains",
    ),
    (
        "A6UCI",
        ["A6WIRE", "A6CYCLE"],
        "UCI.json UCI.md engine.log",
        "Enumerate supported modes and exercise the newest engine using UCI",
    ),
    (
        "A6FIELD",
        ["A6UCI"],
        "FIELD.json field.pgn",
        "Use fresh openings and distinguish matched work and clock outcomes",
    ),
    (
        "A6REVIEW",
        ["A6FIELD"],
        "README.md",
        "Decide autonomy, human target, costs and scoped prototype use separately",
    ),
]
FUTURE = [
    (
        "A7VALUE",
        ["A6DUAL", "A6CYCLE"],
        "Test exact ordering and calibration against a constant predictor on new proof families",
    ),
    (
        "A7MIX",
        ["A7VALUE"],
        "Replicate entire mixed and self-only generation trajectories on equal fresh panels and seeds",
    ),
    (
        "A7TIME",
        ["A6FIELD"],
        "Check GUI end-to-end flagging, cancellation, adjudication and longer games with measured overhead",
    ),
    (
        "A7OPS",
        ["A6CYCLE"],
        "Exercise unclean CUDA job restart before and after evaluation registration, rotation and disk pressure",
    ),
    (
        "A7HUMAN",
        ["A7TIME", "A6RATING"],
        "Register one consented target pool and clocks, independently attest humans or keep target unknown",
    ),
    (
        "A7REVIEW",
        ["A7MIX", "A7TIME", "A7OPS", "A7HUMAN"],
        "Decide long training, opponent withdrawal, stagnation and full release independently",
    ),
]


def data(key):
    return json.loads((DOC / (key + ".json")).read_text())


def check():
    migration.verify()
    proof = data("PROOF")
    require(
        sum(q["actions"] for q in proof["parts"].values()) == 12463
        and proof["binary"] == data("RULES")["binary"] == data("WIRE")["before"],
        "proof",
    )
    require(all(data("WIRE")["patched"].values()), "legacy protocol")
    require(
        evaluate_panel(**data("LEDGER")) == data("ARENA")["panel"]
        and data("ARENA")["overlap"] == 0,
        "pilot panel",
    )
    arms = data("FIT")["arms"]
    require(
        len({r["order"] for r in arms.values()}) == 1
        and arms["M"]["rows"] == arms["M0"]["rows"]
        and arms["M"]["sha"] == data("ARENA")["weights"]["M"],
        "controls",
    )
    cycle = data("CYCLE")
    ledger = evaluate_panel(campaign=True, **cycle["ledger"])
    require(
        len(ledger["attempts"]) == 2
        and cycle["opponent_allowed"]
        and not ledger["crossed"],
        "cycle",
    )
    parent = data("FIT")["base"]
    count = 0
    for attempt, item in zip(ledger["attempts"], cycle["results"], strict=True):
        s = item["summary"]
        count += len(s["fit"]["losses"])
        require(
            s["panel"] == attempt
            and s["fit"]["parent"] == parent
            and s["engine"] == data("WIRE")["after"]
            and s["training"] == 32
            and s["fit"]["proof"] == 120
            and not s["automatic_promotion"]
            and item["optimizer_steps"] == count,
            "restart",
        )
        parent = attempt["candidate"]
    field = data("FIELD")
    require(
        count == 70
        and parent == field["weights"]["child"]
        and parent in (DOC / "engine.log").read_text(),
        "live model",
    )
    for clock in ("virtual", "wall"):
        r = field[clock]
        require(
            r["games"] == 32
            and not r["overlap"]
            and r["rating"]["lower_score"] < 0.5 < r["rating"]["upper_score"],
            "unresolved direct comparison",
        )


def build():
    require(digest(last.PLAN / "DAG.json") == PIN, "alpha5 changed")
    graph = last.load()
    pending = {x["id"]: x for x in graph["followup"]}
    for key, parents, files, checklist in STEPS:
        old = pending.pop(key, dict(parents=[], task=checklist))
        parents = list(dict.fromkeys(old["parents"] + parents))
        evidence = [str((DOC / n).relative_to(ROOT)) for n in files.split()]
        require(all((ROOT / name).is_file() for name in evidence), "missing evidence")
        graph["nodes"].append(
            dict(
                id=key,
                parents=parents,
                title=key,
                work=old["task"],
                experiment=checklist,
                check=checklist,
                output=evidence[0],
                evidence=evidence,
                negative_test="Reject unbound source, incomplete exposure or mixed clock",
                repair=parents[-1],
                status="executed",
            )
        )
    require(not pending, "missing node")
    paths = [
        PLAN / "PLAN_KO.md",
        ROOT / ".github/workflows/quartz-alpha6.yml",
        ROOT / "pyproject.toml",
        *[
            ROOT / "quartz" / name
            for name in [
                "panel_elo.py",
                "evaluation.py",
                "__init__.py",
                "target_pool.py",
            ]
        ],
        *[ROOT / key for key in migration.verify()],
        *(ROOT / "tools/v13").glob("a6_*.py"),
        *(ROOT / "tools/v13").glob("a6_*.sh"),
        *(ROOT / "tests").glob("test_v13_a6_*.py"),
        *[x for x in DOC.rglob("*") if x.is_file()],
    ]
    from .a7_sources import historical

    files = {str(path.relative_to(ROOT)): historical(path) for path in sorted(paths)}
    graph.update(
        schema="quartz.v13.production-plan.15",
        parent_dag=PIN,
        alpha6_base=BASE,
        alpha6_bindings=files,
        chess=dict(
            mode="supervised_generations",
            unattended=False,
            cohort_verified=False,
            human_rating=None,
            threshold_crossed=False,
            external_calibration=False,
            default_rating="quartz-panel-v1",
            stockfish="opponent_only",
            candidate=data("FIELD")["weights"]["child"],
        ),
        followup=[
            dict(id=k, parents=v, task=t, status="planned") for k, v, t in FUTURE
        ],
    )
    return graph


def validate(graph):
    check()
    require(graph == build(), "source or DAG mismatch")
    seen = set()
    for node in graph["nodes"] + graph["followup"]:
        require(node["id"] not in seen and set(node["parents"]) <= seen, "edge")
        seen.add(node["id"])
    require(
        len(graph["nodes"]) == 165
        and len(seen) == 171
        and not graph["can_launch"]
        and not graph["can_publish"]
        and graph["release"] == "HOLD"
        and not graph["chess"]["unattended"],
        "authority",
    )
    return graph


def load():
    return validate(json.loads((PLAN / "DAG.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--changed", nargs="+")
    parser.add_argument(
        "--require",
        choices=["integrated", "C08", "F01", "P01", "unattended", "human1000"],
    )
    args = parser.parse_args()
    if args.write:
        (PLAN / "DAG.json").write_text(
            json.dumps(validate(build()), indent=2, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
    graph = load()
    print(
        json.dumps(
            dict(
                nodes=len(graph["nodes"]),
                followup=len(graph["followup"]),
                chess=graph["chess"],
                affected=last.p.parent.prior.impact(graph, args.changed or []),
                release=graph["release"],
            )
        )
    )
    if args.require not in (None, "integrated"):
        raise SystemExit(2)
