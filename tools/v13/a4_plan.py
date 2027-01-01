"""Validate the alpha.4 development release and inherit the protected production DAG."""

import argparse
import json
from pathlib import Path
from . import a3_plan as parent, a4_package as pkg
from .dev_replay import digest, require, DEV

ROOT = pkg.BASE
DOC = pkg.REPORT
PLAN = parent.PLAN.with_name("quartz-v1.3-production-alpha4-20270101")
BASE = "cf3e5b28b4b01ed33cb64356d1a7527b5a2db432"
SHIP = "a46c295269616612bb084dcf2823245a8b930de6"
SHA = "a33e1bb32f65046ade1b2586c47f64c2bcb8675b741951dd21136d6c5231dbc5"
PIN = "ffbf96f3d6c87e85572ee01808746d71e9fabce6c546024da7352c3d4a777712"
STAGES = {
    "A4FAULT": (
        "FAULT.md FAULT.json",
        "12 faults isolated, deadline remains open",
        "Reject failed credits or reused sessions",
        "A3LEDGER",
    ),
    "A4VARIETY": (
        "DATA.md DATA.json CONFIRM.md CONFIRM.json rows.json opens.json",
        "79 train and 37 eval reversals, one non-Othello eval",
        "Reject orbit overlap, invalid action sets or unverified intervals",
        "A3DATA",
    ),
    "A4SIGNAL": (
        "SIGNAL.md MODEL.json SIGNAL.json",
        "9 paired fits, value bias exposed and observer contrast measured",
        "Rebuild the matched set if any seed, ply or order diverges",
        "A4VARIETY",
    ),
    "A4COST": (
        "COST.md COST.json ROOT.md ROOT.json",
        "Accelerated solver I/O, zero in-game cache hits",
        "Reject collisions and do not credit pooled reuse in games",
        "A4FAULT",
    ),
    "A4REVIEW": (
        "REVIEW.md REVIEW.json REPLAY.md REPLAY.json DELIVERY.md DELIVERY.json README.md",
        "324 games, prototype delivered, promotion declined",
        "No selection on held-out results, no implicit stable release",
        "A4COST",
    ),
}
NEXT = [
    (
        "A5VALUE",
        ["A4VARIETY", "A4SIGNAL"],
        "Separate action dispersion, winner, side and ply before training; validate value sign",
    ),
    (
        "A5DEADLINE",
        ["A4FAULT", "A4COST"],
        "Price restarts, compare a prepared fallback and reconcile every submitted frame",
    ),
    (
        "A5LEGACY",
        ["A4VARIETY", "A4COST"],
        "Measure paired legacy anchor and actionable roots with a nonzero denominator",
    ),
    (
        "A5TRAIN",
        ["A5VALUE", "A5LEGACY"],
        "Control exact value supervision, gradient and policy transport separately",
    ),
    (
        "A5REVIEW",
        ["A4REVIEW", "A5DEADLINE", "A5TRAIN"],
        "Freeze one candidate on new roots, report both work and quality intervals",
    ),
]


def read(p):
    return json.loads(p.read_text())


def bindings():
    from .a6_migration import binding

    paths = [
        PLAN / "PLAN_KO.md",
        *DOC.iterdir(),
        *(ROOT / "tools/v13").glob("a4_*.py"),
        *(ROOT / "tests").glob("test_v13_a4_*.py"),
        *(ROOT / ".github/workflows").glob("quartz-alpha4*.yml"),
        *pkg.code().values(),
        pkg.ZIP,
        Path(str(pkg.ZIP) + ".sha256"),
    ]
    out = {}
    for path in sorted(set(paths)):
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(ROOT),
            "binding",
        )
        name, pin = binding(path)
        out[name] = pin
    return out


def build():
    require(digest(parent.PLAN / "DAG.json") == PIN, "parent")
    plan = parent.load()
    for item in plan["followup"]:
        k = item["id"]
        fs, check, negative, repair = STAGES[k]
        evidence = [str((DOC / f).relative_to(ROOT)) for f in fs.split()]
        require(all((ROOT / p).is_file() for p in evidence), "missing evidence")
        plan["nodes"].append(
            dict(
                id=k,
                parents=item["parents"],
                title=k,
                work=item["task"],
                experiment=item["task"],
                output=evidence[0],
                evidence=evidence,
                check=check,
                negative_test=negative,
                repair=repair,
                status="executed",
            )
        )
    plan["previous_prototypes"].append(plan["prototype"])
    plan.update(
        schema="quartz.v13.production-plan.13",
        parent_dag=PIN,
        alpha4_base=BASE,
        alpha4_bindings=bindings(),
        prototype=dict(
            version=pkg.VERSION,
            state="DELIVERED",
            scope="Opt-in Linux x86-64, optional proof reuse and fault guard",
            commit=SHIP,
            default=False,
            path=str(pkg.ZIP.relative_to(ROOT)),
            sha256=SHA,
        ),
        followup=[
            dict(id=k, parents=deps, task=task, status="planned")
            for k, deps, task in NEXT
        ],
    )
    return plan


def validate(plan):
    require(
        json.dumps(plan, sort_keys=True) == json.dumps(build(), sort_keys=True),
        "graph drift",
    )
    known = set()
    for n in plan["nodes"] + plan["followup"]:
        require(n["id"] not in known and set(n["parents"]) <= known, "edge")
        known.add(n["id"])
    require(
        len(plan["nodes"]) == 142
        and len(known) == 147
        and plan["release"] == "HOLD"
        and not plan["can_launch"]
        and not plan["can_publish"],
        "authority",
    )
    return plan


def reports():
    return {
        key: read(DOC / (key + ".json"))
        for key in "DATA CONFIRM MODEL SIGNAL FAULT COST ROOT REPLAY REVIEW DELIVERY".split()
    }


def check(r):
    for name, v in r.items():
        require(
            all(
                type(v.get(k)) is type(value) and v[k] == value
                for k, value in DEV.items()
            ),
            "scope",
        )
        if name != "DELIVERY":
            require(
                v["source"] == digest(ROOT / ("tools/v13/a4_" + name.lower() + ".py")),
                "source",
            )
    raw, ind, net, sig, err, cost, extra, play, review, delivery = (
        r[k]
        for k in "DATA CONFIRM MODEL SIGNAL FAULT COST ROOT REPLAY REVIEW DELIVERY".split()
    )
    require(
        raw["panel"]
        == ind["panel"]
        == net["panel"]
        == sig["panel"]
        == digest(DOC / "rows.json")
        and raw["opens"] == digest(DOC / "opens.json")
        and ind["archive"]["raw"] == raw["raw"]
        and ind["archive"]["actions"] == 16490,
        "data",
    )
    require(
        (
            raw["stats"]["train"]["strict"],
            raw["stats"]["eval"]["strict"],
            raw["stats"]["eval"]["non_othello"],
        )
        == (79, 37, 1),
        "reversals",
    )
    require(
        net["rows"] == 3187 + raw["stats"]["train"]["positive"] == 3521
        and len(net["fits"]) == 9
        and all(z["verified_reload"] is True and z["steps"] == 295 for z in net["fits"])
        and sig["model"] == digest(DOC / "MODEL.json")
        and net["heldout"]["kept"] == 1280,
        "fit",
    )
    for seed in range(4109201, 4109204):
        xs = [x for x in net["fits"] if x["seed"] == seed]
        require(
            {x["treatment"] for x in xs} == {"CC", "PR", "TR"}
            and len({(x["initial"], x["order"]) for x in xs}) == 1,
            "pair",
        )
        if seed == 4109201:
            require(
                all(delivery["models"][x["treatment"]] == x["checkpoint"] for x in xs),
                "seed",
            )
    require(
        err["faults"]["n"] == 12
        and err["faults"]["accepted"] == 0
        and err["physical_frames"] == 22,
        "fault",
    )
    require(
        cost["roots"] == 634
        and cost["solver"] == raw["engine"] == delivery["solver"]
        and cost["archive"] == parent.ZIP_SHA
        and extra["counts"]["per_game_hits"] == 0
        and extra["counts"]["certificates"] == 723,
        "certificates",
    )
    require(
        play["contract"]["source"]
        == review["clock"]
        == digest(ROOT / "tools/v13/a4_clock.py")
        and play["contract"]["protocol"] == digest(DOC / "PROTOCOL.md")
        and play["contract"]["weights"]["TR"] == delivery["models"]["TR"],
        "clock",
    )
    require(
        play["totals"]["games"] == len(review["results"]) == 324
        and play["totals"]["turns"] == review["requests"] == 15798
        and play["totals"]["late"] == review["late"] == 300
        and play["totals"]["training_orbit"] == 0
        and review["raw"] == {k: v["stream"] for k, v in play["raw"].items()},
        "replay",
    )
    require(
        review["screen"]["score_p05"] <= 0.45
        and review["screen"]["ratio_p95"] > 0.70
        and review["independent"] is False
        and review["propose"] is False,
        "screen",
    )
    require(
        delivery["engine"] == pkg.NATIVE == err["engine"]
        and delivery["sha"] == review["zip"] == SHA == digest(pkg.ZIP)
        and delivery["commit"] == SHIP
        and delivery["models"] == pkg.verify(pkg.ZIP)["models"],
        "shipment",
    )
    require(
        len(delivery["devices"]) == 36
        and len(delivery["guard"]) == 9
        and delivery["cpu"] == delivery["rollback"] == 3
        and sum(delivery["exact"].values()) == 116,
        "deployment",
    )


def load():
    check(reports())
    return validate(read(PLAN / "DAG.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--changed", nargs="+")
    parser.add_argument("--require", choices=["integrated", "C08", "F01", "P01"])
    args = parser.parse_args()
    if args.write:
        check(reports())
        plan = build()
        (PLAN / "DAG.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    x = load()
    print(
        json.dumps(
            dict(
                nodes=len(x["nodes"]),
                followup=len(x["followup"]),
                prototype=x["prototype"],
                affected=parent.prior.impact(x, args.changed or []),
                full=x["release"],
            )
        )
    )
    if args.require not in (None, "integrated"):
        raise SystemExit("HOLD — full engine")
