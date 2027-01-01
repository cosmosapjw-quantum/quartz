"""Read-only 82-node successor. Validates the predecessor and recomputes comparisons."""

import json
import argparse
from . import fusion_gate as legacy
from . import dev_production as prior
from .deep_capture import OUT
from .dev_replay import DEV, require, digest
from . import recovery
from .a6_migration import historical_path

PLAN = prior.PLAN.with_name("quartz-v1.3-production-clipr-20261230")
PIN = "c26c09d06b0843a7896ddc373a3689be8d65dfee45424f34df2605449b9a9c0f"
J = {"X10": ["Y05"], "X11": ["Y09", "Y10", "Y12"], "X12": ["Y13"]}
DEPS = {
    "Y01": ["B09", "X03", "X05"],
    "Y02": ["Y01", "X01"],
    "Y03": ["Y02", "X03"],
    "Y04": ["Y03"],
    "Y05": ["Y04", "X02"],
    "Y06": ["Y01"],
    "Y07": ["Y06"],
    "Y08": ["Y06", "X05"],
    "Y09": ["Y07", "Y08"],
    "Y10": ["Y01", "X09"],
    "Y11": ["Y01", "X02"],
    "Y12": ["Y11"],
    "Y13": ["X10", "X11", "Y05", "Y09", "Y10", "Y12"],
}
PROOF = "32242d4bb8fe2999ea631a67bcd1019d4ccc8d926cf2e6c1f1415963596458c2"


def validate(obj):
    base = json.loads((prior.PLAN / "DAG.json").read_text())
    prev = {r["id"]: r for r in base["nodes"]}
    require(
        obj["parent_dag"] == prior.PIN
        and obj["fusion"] == legacy.PIN
        and obj["release"] == "HOLD"
        and all(
            obj[k] is False for k in ("can_launch", "receipts_inherited", "can_publish")
        ),
        "authority",
    )
    require(
        all(
            obj[k] == base[k]
            for k in base
            if k not in {"schema", "nodes", "parent_dag", "kind"}
        ),
        "preserve controls",
    )
    g = {}
    for n in obj["nodes"]:
        k = n["id"]
        require(
            k not in g
            and set(n["parents"]) <= g.keys()
            and len(n["parents"]) == len(set(n["parents"])),
            "order",
        )
        if k in prev:
            require(
                n == dict(prev[k], parents=prev[k]["parents"] + J.get(k, [])),
                "inherited contract",
            )
        else:
            require(
                k in DEPS
                and n["parents"] == DEPS[k]
                and all(
                    n[a]
                    for a in (
                        "work",
                        "experiment",
                        "check",
                        "negative_test",
                        "repair",
                        "title",
                        "output",
                        "evidence",
                        "decision",
                    )
                ),
                "missing node",
            )
        g[k] = n
    require(
        set(g) == set(DEPS) | set(prev) and all(n["repair"] in g for n in g.values()),
        "coverage",
    )
    require(
        all({"C08", "P02"} <= recovery.affected(g, [k]) for k in DEPS), "disconnected"
    )
    return g


def check(r):
    require(
        all(all(z.get(k) == v for k, v in DEV.items()) for z in r.values()), "scope"
    )
    a, b, f = r["p0a"], r["p0b"], r["p0fix"]
    require(
        a["timings"]["debug.baseline"]["wall"]["wrong"] == 5
        and a["timings"]["debug.fix"]["wall"]["wrong"] == 5
        and b["native"]["pairs"] == 4170696,
        "lost failure",
    )
    require(
        f["before"] == b["sources"]
        and f["p0b"] == digest(OUT / "p0b.json")
        and f["runs"]["release"]["binary"] == PROOF
        and all(
            digest(historical_path(OUT.parents[2] / k)) == x
            for k, x in f["after"].items()
        ),
        "candidate",
    )
    for mode in ("debug", "release"):
        z = f["runs"][mode]
        require(
            z["timing"]["by_clock"]["wall"]["wrong"] == 0
            and z["cases"]["1"]["search"]["no_value"] == 0
            and z["cases"]["1"]["cli"]["no_value"] == 0
            and z["cases"]["1"]["move"]["no_value"] == 15
            and z["selfplay"]["rows"] == 32,
            "scope leak",
        )
    tail = r["tail"]
    require(
        tail["base"] == r["finalwall"]["joined"]
        and len(tail["cases"]) == 12
        and all(t["rtt"]["n"] == 16 for t in tail["cases"])
        and {(a["key"], a["version"]) for a in tail["cases"]}
        == {(k, v) for k in range(6) for v in range(2)},
        "censored replay",
    )
    events = r["finalwall"]["events"]

    def key(item):
        return tuple(item[k] for k in ("model", "lane", "arm"))

    require(
        len(events) == 6
        and all(key(row) == key(events[row["key"]]) for row in tail["cases"]),
        "replay mismatch",
    )
    q = r["required"]
    require(
        q["binary"] == PROOF
        and set(q["rows"]) == {"virtual0", "virtual1", "wall0", "wall1"}
        and all(
            len(z) == 45 and all(x["sims"] > 0 and x["mode"] == "retained" for x in z)
            for z in q["rows"].values()
        ),
        "required evaluator",
    )
    runs = {**r["wall"]["runs"], "C": r["finalwall"]}
    require(
        set(runs) == set("ABC")
        and runs["C"]["binaries"][1] == PROOF
        and len({x["binaries"][0] for x in runs.values()}) == 1,
        "crossover identity",
    )
    for k, x in runs.items():
        require(
            x["stage"] == k
            and x["requests"] == 2304
            and sum(u["rtt"]["n"] for u in x["breakdown"].values()) == 2304
            and sum(u["over"] for u in x["breakdown"].values()) == len(x["events"]),
            "deadlines",
        )
    trans, sw, nn, alt = (
        r[k] for k in ("transfer", "reopen", "relations", "alternate")
    )
    require(
        sum(z[1] for z in trans["independent"]) == 1747
        and sum(z[2] for z in trans["independent"]) == 8879
        and sum(t["paired"] for t in trans["lanes"].values()) == 1478,
        "panel",
    )
    require(
        trans["capture"]["raw"] == sw["gen"] == nn["capture"]
        and alt["raw"] == sw["alternate"]["raw"]
        and alt["primary"] == digest(OUT / "relations.json"),
        "panel link",
    )
    require(
        sw["delay"] == 2
        and sw["calibration_each"] == 369
        and set(sw["totals"]) == {"AAA", "ABA", "fixed_AAA", "fixed_ABA"},
        "shift",
    )
    for name, group in sw["totals"].items():
        for mode, x in group.items():
            ys = [u[name]["results"][mode]["cost"] for u in sw["lanes"].values()]
            require(list(map(sum, zip(*ys, strict=True))) == x["cost"], "shift totals")
    from .deep_relations import games

    require(
        set(nn["folds"]) == {"othello", "gomoku", "hex", "connect4"}
        and all(
            (w["train"], w["test"]) == games(k) and w["reloaded"]
            for k, w in nn["folds"].items()
        ),
        "family leak",
    )
    for x in (nn, alt):
        for method, z in nn["totals"].items():
            expected = z["regret"] if x is nn else x["regret"][method]
            require(
                expected
                == sum(w["results"][method]["regret"] for w in x["lanes"].values()),
                "transfer drift",
            )

    def family_mean(method):
        losses = {
            k: v["results"][method]["regret"] / v["n"] for k, v in alt["lanes"].items()
        }
        return (
            losses["gravity_connect4"]
            + losses["gomoku7"]
            + losses["hex5"]
            + (losses["othello6"] + losses["othello8"]) / 2
        ) / 4

    require(
        family_mean("kt") == 0.03515625 and family_mean("kt_neural") == 0.0439453125,
        "family reversal",
    )
    train = r["train"]
    require(
        len(train["training"]["fits"]) == 9
        and len(train["games"]) == 108
        and all(
            sum(z["total"][k] for k in "WDL") == 54 for z in train["summary"].values()
        )
        and r["train_tactics"]["counts"]["unique"] == 30,
        "train",
    )
    require(
        r["tree"]["binary"] == r["online"]["binary"]
        and r["tree"]["control"] == trans["capture"]["binary"],
        "reuse",
    )
    require(
        r["tree"]["matched_prefix"] == r["tree"]["matched_endpoint"] == 4032, "prefix"
    )
    for name, w in r["online"]["work"].items():
        require(
            w["sims"] == r["tree"]["sims"][name] == 64512
            and all(
                len(z["picks"][name]) == 84
                and sum(z["picks"][name]) == 42
                and set(z["picks"][name]) <= {0, 1}
                for z in r["online"]["results"]
            ),
            "budget",
        )
    for x in (r["tree"], r["online"]):
        require(
            x["requests"] == 4032
            and len(x["results"]) == 8
            and len(x["work"]) == 6
            and len(set(x["calibration"] + x["evaluation"])) == 168,
            "serial panel",
        )
        for name, u in x["work"].items():
            require(
                [u[k] for k in ("calls", "real_rows", "slots", "uniform_rows")]
                == [672, 3536, 8064, 0]
                and sum(z["regret"][name] for z in x["results"]) == x["totals"][name],
                "matched tree work",
            )


def load():
    legacy.load()
    p = PLAN / "DAG.json"
    require(digest(p) == PIN, "DAG pin")
    obj = json.loads(p.read_text())
    g = validate(obj)
    records = {}
    root = OUT.parents[2]
    for name, h in obj["bindings"].items():
        path = root / name
        require(
            path.is_relative_to(root)
            and ".." not in path.parts
            and not path.is_symlink()
            and digest(historical_path(path)) == h,
            name,
        )
        if path.parent == OUT and path.suffix == ".json":
            records[path.stem] = json.loads(path.read_text())
    check(records)
    return g, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--changed", nargs="+")
    parser.add_argument("--require", choices=["C08", "F01", "P01"])
    args = parser.parse_args()
    g, r = load()
    summary = dict(
        nodes=len(g),
        reports=len(r),
        release="HOLD",
        can_launch=False,
        can_publish=False,
        open=["X10", "X11", "X12"],
        source=PROOF,
    )
    if args.changed:
        summary["affected"] = sorted(recovery.affected(g, args.changed))
    print(json.dumps(summary))
    if args.require:
        raise SystemExit("HOLD — development evidence only")


if __name__ == "__main__":
    main()
