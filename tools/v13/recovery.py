"""Recovery status. No experiment or publishing side effects."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess

SRC = Path(__file__).resolve().parents[2]
PLAN = SRC / "docs/superpowers/plans/quartz-v1.3-recovery-20261229"
OLD = PLAN.with_name("quartz-v1.3-20261220")
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
PIN = "a5c255877d1e710f76cf018dda564942c2f75f7892b449934d4eb42515bedd5e"


EVIDENCE_REF = "refs/heads/evidence/quartz-v1.3-recovery-20261229"
BACKUPS = Path(
    "/mnt/extdrive/QuartzResearch/quartz_v13_20261220/backups/recovery_20261229"
)
SUPPORT = {"B06": {"hazard.json"}, "B07": {"architecture.json"}}


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(SRC), *args], text=True).strip()


def affected(graph, changed):
    result = set(changed)
    require(result <= graph.keys(), "unknown node")
    for k, n in graph.items():
        if result.intersection(n["parents"]):
            result.add(k)
    return result


def load_plan():
    require(digest(PLAN / "DAG.json") == PIN, "DAG pin")
    obj = json.loads((PLAN / "DAG.json").read_text())
    require(digest(OLD / "DAG.json") == obj["parent_dag"], "parent DAG")
    require(
        digest(SRC / "docs/production/PRODUCTION_GATES_SPEC.json") == obj["spec"],
        "production spec",
    )
    old = json.loads((OLD / "DAG.json").read_text())
    require(
        all(
            obj[k] == old[k]
            for k in ("joint", "games_tree", "spec", "families", "target")
        ),
        "changed contract",
    )
    graph = {}
    doc = (PLAN / "NODES_KO.md").read_text()
    for n in obj["nodes"]:
        k = n["id"]
        require(
            k not in graph and set(n["parents"]) <= graph.keys(),
            f"cycle or invalid order {k}",
        )
        require(
            len(n["parents"]) == len(set(n["parents"]))
            and (k == "B00" or n["parents"]),
            k,
        )
        require(
            all(
                n[x] and n[x] in doc
                for x in ("title", "experiment", "negative_test", "output")
            ),
            k,
        )
        graph[k] = n
    require(
        len(graph) == 54 and all(n["repair"] in graph for n in graph.values()),
        "incomplete DAG",
    )
    for n in old["nodes"]:
        v = graph[n["id"]]
        require(
            set(n["parents"]) <= set(v["parents"])
            and all(n[k] == v[k] for k in n if k != "parents"),
            n["id"],
        )
    require(len(affected(graph, ["B00"])) == len(graph), "unreachable")
    require(all("P02" in affected(graph, [k]) for k in graph), "detached node")
    return graph


def replay(graph, run, head, ledger):
    """Reconstruct active receipts. Remote and backup witnesses are audited separately."""
    active = {}
    seen = set()
    prev = "0" * 64
    lines = ledger.read_bytes().splitlines(keepends=True) if ledger.exists() else ()
    for line in lines:
        require(line.endswith(b"\n"), "partial receipt")
        r = json.loads(line)
        k = r["id"]
        require(
            r["dag"] == PIN and r["prev"] == prev and k in graph, "broken receipt chain"
        )
        prev = hashlib.sha256(line[:-1]).hexdigest()
        for j in affected(graph, [k]):
            active.pop(j, None)
        if r["state"] == "INVALIDATE":
            require(bool(r["reason"]), "missing reason")
            continue
        require(type(r["attempt"]) is int and r["attempt"] > 0, k)
        require((k, r["attempt"]) not in seen, "attempt reused")
        seen.add((k, r["attempt"]))
        if r["state"] in ("FAILED", "HOLD"):
            require(bool(r["reason"]), "missing reason")
            continue
        require(r["state"] == "DONE", k)
        parents = graph[k]["parents"]
        require(
            all(p in active for p in parents)
            and r["parents"] == {p: active[p]["tip"] for p in parents},
            "missing or stale parent",
        )
        folder = run / f"attempt-{r['attempt']}" / k
        files = r["files"]
        require(
            {"node_review.json", "drift.md", "commands.jsonl", graph[k]["output"]}
            <= files.keys(),
            k,
        )
        require(SUPPORT.get(k, set()) <= files.keys(), "missing supporting evidence")
        require(
            folder.resolve() == folder.absolute()
            and folder.resolve().is_relative_to(run.resolve()),
            "linked folder",
        )
        require(
            re.fullmatch("[0-9a-f]{40}", r["source"])
            and re.fullmatch("[0-9a-f]{40}", r["evidence"])
            and re.fullmatch("[0-9a-f]{64}", r["backup"]),
            "bad identity",
        )
        for name, h in files.items():
            p = folder / name
            require(
                name == Path(name).as_posix()
                and not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and p.resolve() == p.absolute()
                and p.resolve().is_relative_to(folder.resolve())
                and not p.is_symlink()
                and p.is_file()
                and p.stat().st_size
                and digest(p) == h,
                "evidence mismatch " + name,
            )
        review = json.loads((folder / "node_review.json").read_text())
        require(
            review["node"] == k
            and review["source"] == r["source"]
            and review["P0"] == review["P1"] == []
            and review["independent_check"] is True
            and review["result"]
            in ("VERIFIED", "REJECTED_OPTIONAL", "UNRESOLVED_OPTIONAL"),
            k,
        )
        require(
            review["result"] == "VERIFIED" or k in ("G03", "L03", "L04", "M03", "M04"),
            "mandatory claim",
        )
        require(
            review["command_evidence"] in files
            and review["command_evidence"] != "node_review.json",
            "command evidence",
        )
        receipt = folder / "witness.json"
        require(not receipt.is_symlink(), "linked witness")
        w = json.loads(receipt.read_text())
        require(
            digest(receipt) == r["witness"]
            and w["verified"] is True
            and w["files"] == files
            and w["source"] == r["source"]
            and w["evidence"] == r["evidence"]
            and w["backup"] == r["backup"]
            and len(w["backup"]) == 64
            and len(w["evidence"]) == 40,
            k,
        )
        active[k] = dict(
            tip=prev, source=r["source"], folder=folder, files=files, record=r
        )
    for k in list(active):
        if (
            k in active
            and active[k]["source"] != head
            and k in affected(graph, ["D03", "M01", "L01", "C06"])
        ):
            for x in affected(graph, [k]):
                active.pop(x, None)
    return active, prev


def state(run=RUN):
    graph = load_plan()
    active, tip = replay(
        graph, run, git("rev-parse", "HEAD"), run / "recovery-v2" / "journal.jsonl"
    )
    ready = [
        k
        for k, n in graph.items()
        if k not in active and set(n["parents"]) <= active.keys()
    ]
    return graph, active, tip, ready


def verify_ack(run, active, tip, proposed=None):
    ack = proposed or json.loads((run / "recovery-v2" / "latest_ack.json").read_text())
    require(ack["tip"] == tip, "unacknowledged tip")
    remote = git("ls-remote", "--exit-code", "origin", EVIDENCE_REF).split()[0]
    require(remote == ack["evidence"], "remote has moved")
    journal = run / "recovery-v2" / "journal.jsonl"
    archived = BACKUPS / "journal" / (tip + ".jsonl")

    def read(commit, path):
        return subprocess.check_output(
            ["git", "-C", str(SRC), "show", f"{commit}:runs/v13/{path}"]
        )

    require(
        archived.read_bytes()
        == journal.read_bytes()
        == read(remote, "recovery-v2/journal.jsonl"),
        "journal mismatch",
    )
    for item in active.values():
        r = item["record"]
        base = item["folder"].relative_to(run)
        git("merge-base", "--is-ancestor", r["evidence"], remote)
        git("merge-base", "--is-ancestor", r["source"], "HEAD")
        require(
            digest(BACKUPS / "receipts" / (r["backup"] + ".tar")) == r["backup"],
            "backup mismatch",
        )
        for name, h in {**item["files"], "witness.json": r["witness"]}.items():
            commit = remote if name == "witness.json" else r["evidence"]
            require(
                hashlib.sha256(read(commit, base / name)).hexdigest() == h,
                "published evidence mismatch",
            )


def gate(k, run=RUN):
    graph, active, tip, ready = state(run)
    require(k in ready, f"HOLD {k}: ready={ready}")
    require(not git("status", "--porcelain", "--untracked-files=all"), "dirty source")
    verify_ack(run, active, tip)
    require(
        git("rev-parse", "HEAD:src/games")
        == json.loads((PLAN / "DAG.json").read_text())["games_tree"],
        "rules",
    )
    return {j: item["folder"] for j, item in active.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--changed", nargs="+")
    p.add_argument("--require")
    a = p.parse_args()
    graph, active, tip, ready = state()
    result = {
        "dag": PIN,
        "nodes": len(graph),
        "verified_receipts": list(active),
        "tip": tip,
        "ready": ready,
        "release": "HOLD" if "P02" not in active else "REVIEW_POSTRELEASE_RECEIPT",
    }
    if a.changed:
        result["invalidate"] = sorted(affected(graph, a.changed))
    print(json.dumps(result, indent=2))
    if a.require:
        gate(a.require)


if __name__ == "__main__":
    main()
