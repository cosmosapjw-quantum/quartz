"""Bind the seven alpha.3 outcomes to their parent DAG and releasable bytes."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from . import alpha_plan as prior, a3_package as pkg
from .dev_replay import DEV, digest, require

ROOT = pkg.BASE
DOC = pkg.REPORT
PLAN = prior.PLAN.with_name("quartz-v1.3-production-alpha3-20270101")
BASE = "2f56a18e9c3d23584c458ba7703f1c51f4944c38"
SHIP = "072dfa348864c3356fff828ee14f5ae97a6b147a"
ZIP_SHA = "3499f84fe6074302956b128baaad69800a8f5e9616b09434f984b89d7663c841"
OUTCOMES = {
    "A3DATA": (
        "DATA.md CONFIRM.md DATA.json rows.json SHALLOW.json opens.json",
        "22 train and nine evaluation reversals",
        "Reject overlap or ambiguous maxima",
        "K01",
    ),
    "A3LEDGER": (
        "LEDGER.md LEDGER.json",
        "144 resident resume boundaries, settled faults",
        "Reject duplicate or lost payment",
        "K02",
    ),
    "A3EXACT": (
        "EXACT.md REFINE.md CONFIRM.json",
        "Five old zero gains, 5627 endgame actions cross-checked",
        "Reject any interval escape",
        "K05",
    ),
    "A3MODEL": (
        "MODEL.md MODEL.json RESCORE.md RESCORE.json OMIT.json",
        "Nine matched fits and twelve real-ply evaluations",
        "Reject seed substitution or input mismatch",
        "A3DATA",
    ),
    "A3CLOCK": (
        "CLOCK.md CLOCK.json GPU.md GPU.json OPTION.md LIVE.md LIVE.json",
        "216 fixed pairs and 270 timed games, 60 exploratory games separate",
        "Charge late responses and preserve interrupted records",
        "A3LEDGER",
    ),
    "A3BUILD": (
        "BUILD.md NATIVE.md DELIVERY.json",
        "Rebuilt and reinstalled, 36 GPU combinations",
        "Reject checksum drift or invalid rollback",
        "K09",
    ),
    "A3REVIEW": (
        "REVIEW.md REVIEW.json README.md",
        "Opt-in delivered, no nomination",
        "No stable promotion from reused data",
        "A3CLOCK",
    ),
}
NEXT = [
    (
        "A4FAULT",
        ["A3LEDGER", "A3CLOCK"],
        "Inject timeouts and process restarts, enforce single settlement",
    ),
    (
        "A4VARIETY",
        ["A3DATA", "A3EXACT", "A3MODEL"],
        "Prospective reversals beyond Othello without outcome mining",
    ),
    (
        "A4SIGNAL",
        ["A4VARIETY", "A3MODEL"],
        "Separate gradient and observer effects at matched work",
    ),
    (
        "A4COST",
        ["A4FAULT", "A3EXACT", "A3BUILD"],
        "Test certified reuse and exact-first on fresh histories",
    ),
    (
        "A4REVIEW",
        ["A4COST", "A4SIGNAL", "A3REVIEW"],
        "Freeze a single candidate before authorized independent review",
    ),
]


def read(path):
    return json.loads(path.read_text())


def bindings():
    from .a6_migration import binding

    paths = [
        PLAN / "PLAN_KO.md",
        *DOC.iterdir(),
        *(ROOT / "tools/v13").glob("a3_*.py"),
        *(ROOT / "tests").glob("test_v13_a3_*.py"),
        *(ROOT / ".github/workflows").glob("quartz-alpha3*.yml"),
        *pkg.code().values(),
        pkg.ZIP,
        Path(str(pkg.ZIP) + ".sha256"),
    ]
    out = {}
    for p in sorted(set(paths)):
        require(
            p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT),
            "binding",
        )
        name, pin = binding(p)
        out[name] = pin
    return out


def build():
    plan = prior.load()
    for item in plan["followup"]:
        key = item["id"]
        files, decision, negative, repair = OUTCOMES[key]
        evidence = [str((DOC / f).relative_to(ROOT)) for f in files.split()]
        require(all((ROOT / f).is_file() for f in evidence), "missing report")
        plan["nodes"].append(
            dict(
                id=key,
                parents=item["parents"],
                title=key,
                work=item["task"],
                experiment=item["task"],
                output=evidence[0],
                evidence=evidence,
                check=decision,
                negative_test=negative,
                repair=repair,
                status="executed",
            )
        )
    plan["previous_prototypes"] = [plan.pop("previous_prototype"), plan["prototype"]]
    plan.update(
        schema="quartz.v13.production-plan.12",
        parent_dag=prior.PIN,
        alpha3_base=BASE,
        alpha3_bindings=bindings(),
        prototype=dict(
            version=pkg.VERSION,
            state="DELIVERED",
            scope="opt-in Linux x86-64 bundle, optional CUDA and exact-first",
            commit=SHIP,
            default=False,
            path=str(pkg.ZIP.relative_to(ROOT)),
            sha256=ZIP_SHA,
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
    for row in plan["nodes"] + plan["followup"]:
        require(row["id"] not in known and set(row["parents"]) <= known, "edge")
        known.add(row["id"])
    require(
        len(plan["nodes"]) == 137
        and len(known) == 142
        and plan["release"] == "HOLD"
        and not plan["can_publish"]
        and not plan["can_launch"],
        "authority",
    )
    return plan


def reports():
    return {
        k: read(DOC / (k + ".json"))
        for k in (
            "DATA",
            "MODEL",
            "CONFIRM",
            "LEDGER",
            "DELIVERY",
            "RESCORE",
            "CLOCK",
            "LIVE",
            "REVIEW",
            "GPU",
        )
    }


def check(r):
    for name, d in r.items():
        if name != "LEDGER":
            require(
                all(type(d[k]) is type(v) and d[k] == v for k, v in DEV.items()),
                "scope",
            )
    for name, src in [
        ("DATA", "endings"),
        ("MODEL", "model"),
        ("CONFIRM", "confirm"),
        ("RESCORE", "rescore"),
        ("GPU", "gpu"),
        ("LIVE", "live"),
        ("REVIEW", "review"),
        ("CLOCK", "audit"),
    ]:
        require(
            r[name]["audit" if name == "CLOCK" else "source"]
            == digest(ROOT / f"tools/v13/a3_{src}.py"),
            "source",
        )
    data, confirm, model, rescore, delivery, gpu, clock, live, review, ledger = [
        r[k]
        for k in (
            "DATA",
            "CONFIRM",
            "MODEL",
            "RESCORE",
            "DELIVERY",
            "GPU",
            "CLOCK",
            "LIVE",
            "REVIEW",
            "LEDGER",
        )
    ]
    require(
        data["panel"] == confirm["panel"] == model["panel"] == digest(DOC / "rows.json")
        and data["exact"] == 1814,
        "data",
    )
    require(
        Counter(z["role"] for z in confirm["strict"]) == {"train": 22, "eval": 9}
        and all(
            z["values"][str(z["after"])] == max(z["values"].values())
            and z["values"][str(z["after"])] - z["values"][str(z["before"])]
            == z["delta"]
            > 0
            for z in confirm["strict"]
        ),
        "reversals",
    )
    fits = model["fits"]
    require(
        model["rows"] == 3025 + data["stats"]["train"]["positive"] == 3187
        and len(fits) == 9
        and all(z["steps"] == 270 and z["verified_reload"] is True for z in fits),
        "model",
    )
    for seed in range(4109201, 4109204):
        group = [z for z in fits if z["seed"] == seed]
        require(
            {z["treatment"] for z in group} == {"CC", "PR", "TR"}
            and len({(z["initial"], z["order"]) for z in group}) == 1,
            "pairing",
        )
        if seed == 4109201:
            require(
                all(
                    z["checkpoint"] == delivery["models"][z["treatment"]] for z in group
                ),
                "seed",
            )
    require(
        rescore["n"] == 1280
        and len(rescore["fits"]) == 12
        and rescore["model"] == digest(DOC / "MODEL.json")
        and {z["checkpoint"] for z in fits}
        <= {z["checkpoint"] for z in rescore["fits"]},
        "rescore",
    )
    require(
        delivery["sha"] == live["zip"] == digest(pkg.ZIP) == ZIP_SHA
        and delivery["commit"] == SHIP
        and delivery["engine"]
        == live["bin"]
        == review["candidate"]["engine"]
        == gpu["engine"]
        == pkg.NATIVE
        and delivery["solver"] == data["engine"] == live["solver"],
        "binary",
    )
    require(
        delivery["models"] == pkg.verify(pkg.ZIP)["models"]
        and len(delivery["devices"]) == 36
        and {(z["game"], z["model"]) for z in delivery["devices"]}
        == set(itertools.product(pkg.FAMILY, ("OO", "CC", "PR", "TR"))),
        "installed",
    )
    require(
        gpu["code"] == digest(ROOT / "tools/v13/a3_worker.py")
        and len(gpu["cells"]) == 108
        and all(
            z["exact"]
            and z["max_abs"] == 0
            and z["baseline"]["n"] == z["fast"]["n"] == 24
            for z in gpu["cells"]
        ),
        "gpu",
    )
    for arm in [ledger["faults"], ledger["virtual_per_arm"]]:
        require(
            arm["requested"] == arm["saved"] + arm["wire_rows"]
            and arm["sent"]
            == arm.get("expired", 0) + arm.get("late", 0) + arm["committed"]
            and arm["logical"] == arm["cache"] + arm["committed"],
            "ledger",
        )
    require(
        ledger["virtual_per_arm"]["acks"] == 144
        and clock["games"] == len(clock["results"]) == 270
        and clock["fixed"]["pairs"] == 216
        and live["post_hoc"] is True
        and len(live["results"]) == 60,
        "panel",
    )
    require(
        review["candidate"]["checkpoint"] == delivery["models"]["TR"]
        and review["panel"] == digest(DOC / "CLOCK.json")
        and review["thresholds"] == dict(logical_upper=0.70, score_lower=0.45)
        and review["screen"]["ratio_p95"] > 0.70
        and review["propose"] is False
        and review["independent"] is False,
        "review",
    )


def load():
    p = validate(read(PLAN / "DAG.json"))
    check(reports())
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--changed", nargs="+")
    parser.add_argument("--require", choices=["integrated", "C08", "F01", "P01"])
    args = parser.parse_args()
    if args.write:
        x = build()
        validate(x)
        check(reports())
        (PLAN / "DAG.json").write_text(
            json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    graph = load()
    print(
        json.dumps(
            dict(
                nodes=len(graph["nodes"]),
                followup=len(graph["followup"]),
                prototype=graph["prototype"],
                affected=prior.impact(graph, args.changed or []),
                full=graph["release"],
            )
        )
    )
    if args.require not in (None, "integrated"):
        raise SystemExit("HOLD — full engine")
