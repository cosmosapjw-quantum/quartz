"""Check the plan only. Print affected descendants for one or more changed nodes."""

from pathlib import Path
from graphlib import TopologicalSorter
import re
import sys

HERE = Path(__file__).resolve().parent
ORDER = (
    ["N00"]
    + [f"{t}{j:02}" for t in "RC" for j in range(1, 11)]
    + ["A01", "A02", "P01", "P02"]
)


def parse(s):
    chunks = re.split(r"(?m)^### ([A-Z]\d\d) ", s)[1:]
    if chunks[::2] != ORDER:
        raise ValueError("missing, duplicated or reordered node")
    graph = {}
    outputs = set()
    for node, body in zip(chunks[::2], chunks[1::2]):
        dep = re.findall(r"(?m)^- 선행 (.+)$", body)
        out = re.findall(r"산출 `([a-z0-9_]+\.(?:json|md))`", body)
        if (
            len(dep) != 1
            or len(out) != 1
            or out[0] in outputs
            or body.count("- [ ]") != 3
        ):
            raise ValueError("malformed node " + node)
        outputs.add(out[0])
        graph[node] = set() if dep[0] == "없음" else set(dep[0].split())
    if any(not deps.issubset(graph) for deps in graph.values()):
        raise ValueError("unknown dependency")
    order = list(TopologicalSorter(graph).static_order())
    edges = {(k, n) for n, deps in graph.items() for k in deps}
    shown = set(re.findall(r"(?m)^  (\w+) --> (\w+)$", s))
    if edges != shown:
        raise ValueError("diagram disagreement")
    ancestors = {}
    for n in order:
        ancestors[n] = set().union(*(ancestors[k] | {k} for k in graph[n]))
    if ancestors["P02"] != set(ORDER[:-1]):
        raise ValueError("orphan")
    for i, n in enumerate(ORDER[1:11]):
        if ORDER[i] not in ancestors[n]:
            raise ValueError("missing theory stage")
    for n in ORDER[11:21]:
        if "R10" not in ancestors[n]:
            raise ValueError("coding before freeze")
    for n, req in {
        "C06": {"C04", "C05"},
        "C09": {"C07", "C08"},
        "C10": {"C09"},
        "A01": {"C10"},
        "A02": {"A01"},
        "P01": {"A02"},
        "P02": {"P01"},
    }.items():
        if not req <= graph[n]:
            raise ValueError("bypassed join " + n)
    return ancestors, len(edges)


def main(args):
    s = (HERE / "DAG.md").read_text(encoding="utf-8")
    ancestors, count = parse(s)
    for faulty in [
        s.replace("### C07 ", "### C08 "),
        s.replace("- 선행 없음", "- 선행 P02"),
        s.replace("- 선행 C07 C08", "- 선행 C08").replace("  C07 --> C09\n", ""),
        s.replace("- 선행 R10", "- 선행 X01"),
        s.replace("  A02 --> P01", "  C10 --> P01"),
    ]:
        try:
            parse(faulty)
        except ValueError:
            continue
        raise ValueError("negative test did not fail")
    if set(args) - set(ORDER):
        raise ValueError("unknown node")
    print(
        "PLAN_ONLY", len(ancestors), "nodes", count, "edges, 5 negative tests rejected"
    )
    if args:
        print(
            "revalidate",
            *(n for n in ORDER if n in args or ancestors[n].intersection(args)),
        )


if __name__ == "__main__":
    main(sys.argv[1:])
