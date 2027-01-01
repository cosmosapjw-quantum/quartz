"""Validate the plan and print scheduling hints only. Never authorizes a release."""

import argparse
import hashlib
import json
from pathlib import Path
from graphlib import TopologicalSorter

BASE = Path(__file__).resolve().parent
ORDER = (
    "N00 "
    + " ".join(f"R{i:02}" for i in range(1, 11))
    + " C01 C02 C03 C04 C05 M01 M02 M03 C06 C07 C08 G01 G02 C09 C10 A01 A02 P01 P02"
).split()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def validate(data, md):
    nodes = data["nodes"]
    graph = {n["id"]: set(n["needs"]) for n in nodes}
    require(
        data["terminal"] == "P02" and [n["id"] for n in nodes] == ORDER,
        "IDs or terminal",
    )
    for j, node in enumerate(nodes):
        key = node["id"]
        deps = graph[key]
        require(
            deps <= graph.keys() and len(deps) == len(node["needs"]),
            "unknown or duplicate parent",
        )
        expected = set(ORDER[j - 1 : j]) if j else set()
        expected = {
            "M02": {"C05"},
            "M03": {"M01", "M02"},
            "G02": {"C08"},
            "C09": {"G01", "G02"},
        }.get(key, expected)
        require(deps == expected, "wrong dependencies " + key)
        row = "| {} | {} | **{}** {} | `{}` | {} |".format(
            key,
            ",".join(node["needs"]) or "-",
            node["title"],
            node["work"],
            node["artifact"],
            node["check"],
        )
        require(
            row in md.splitlines()
            and all(node[k].strip() for k in ("title", "work", "artifact", "check")),
            "plan mismatch " + key,
        )
    require(
        len(list(TopologicalSorter(graph).static_order())) == len(ORDER), "invalid DAG"
    )
    return graph


def schedule(graph, done, changed):
    require((done | changed) <= graph.keys(), "unknown ID")
    stale = set(changed)
    for n in TopologicalSorter(graph).static_order():
        if graph[n] & stale:
            stale.add(n)
    valid = done - stale
    require(all(graph[n] <= valid for n in valid), "done set misses prerequisite")
    return [n for n in ORDER if n not in valid and graph[n] <= valid], [
        n for n in ORDER if n in stale
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--done", nargs="*", default=[], choices=ORDER)
    parser.add_argument("--changed", nargs="*", default=[], choices=ORDER)
    parser.add_argument("--spec", type=Path)
    args = parser.parse_args()
    data = json.loads((BASE / "DAG.json").read_text())
    graph = validate(data, (BASE / "PLAN_KO.md").read_text())
    report = {
        "plan_only": True,
        "nodes": len(graph),
        "edges": sum(map(len, graph.values())),
    }
    if args.spec:
        raw = args.spec.read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == data["spec_sha256"],
            "spec digest mismatch",
        )
        spec = json.loads(raw)
        report.update(
            gates=len(spec["gates"]),
            invariants=len(spec["invariants"]),
            clauses=sum(len(x["clauses"]) for x in spec["gates"].values()),
        )
    report["ready"], report["invalidate"] = schedule(
        graph, set(args.done), set(args.changed)
    )
    print(json.dumps(report))
