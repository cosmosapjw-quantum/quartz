"""Read-only structural, provenance and resumption checks. Never certifies a release."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = "88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c"
BASE = "2cf67f9b14be72e47a03e8064bb44ad38b49ecad"
PIN = "9ef71c49fa60a5f6fe4228e443a30c36602521d3c88af816c883824e0f9a8f4b"
IDS = set("N00 N01 F01 V01".split())
for prefix, count in dict(R=10, C=10, D=3, M=4, L=4, G=3, A=2, P=2).items():
    IDS.update(f"{prefix}{i:02}" for i in range(1, count + 1))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate key: {key}")
        result[key] = value
    return result


def load(raw):
    return json.loads(
        raw,
        object_pairs_hook=unique,
        parse_constant=lambda v: require(False, f"invalid number {v}"),
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_plan(plan):
    require(
        plan["schema"] == "quartz.plan.v13.1" and plan["kind"] == "PLAN_ONLY",
        "plan schema",
    )
    require(
        plan["base"] == BASE and plan["spec"] == SPEC and plan["target"] == "v1.3.0",
        "identity",
    )
    rows = plan["nodes"]
    graph = {n["id"]: n for n in rows}
    require(
        len(rows) == len(graph) and set(graph) == IDS, "missing/duplicate/unknown node"
    )
    ancestors = {}
    for n in rows:
        key, deps = n["id"], n["parents"]
        require(
            isinstance(deps, list) and len(deps) == len(set(deps)),
            key + " duplicate parent",
        )
        require(
            set(deps) <= ancestors.keys(), key + " invalid dependency, order or cycle"
        )
        ancestors[key] = set(deps).union(*(ancestors[p] for p in deps))
        require(n["repair"] in ancestors[key] | {key}, key + " invalid repair target")
        require(key == "N00" or "N00" in ancestors[key], key + " unreachable")
        require(
            all(
                isinstance(n[f], str) and n[f].strip()
                for f in ("title", "work", "output", "check")
            ),
            key + " blank",
        )
        require(
            re.fullmatch(r"[A-Za-z0-9_.-]+\.(?:md|tsv|jsonl?)", n["output"]),
            key + " output",
        )
        if key.startswith("R"):
            j = int(key[1:])
            require(
                deps == (["N01"] if j == 1 else [f"R{j - 1:02}"]),
                key + " theory sequence",
            )
        elif key not in ("N00", "N01"):
            require("R10" in ancestors[key], key + " theory bypass")
    require(ancestors["P02"] == IDS - {"P02"}, "orphan branch")
    for key, preds in {
        "F01": ["C08", "M04", "L02", "D03"],
        "V01": ["F01"],
        "C09": ["G01", "G02", "G03", "L04"],
        "A01": ["C10"],
        "A02": ["A01"],
        "P01": ["A02"],
        "P02": ["P01"],
    }.items():
        require(set(preds) <= ancestors[key], key + " required path absent")
    for key in ["G01", "G02", "G03", "L03"]:
        require("V01" in ancestors[key], key + " RC not checked")
    return graph, ancestors


def check_spec(path):
    require(digest(path) == SPEC, "spec SHA256")
    s = load(path.read_bytes())
    gates = s["gates"]
    require(set(gates) == {f"G_PROD_{i:02}" for i in range(1, 9)}, "gate ids")
    require(
        len(s["invariants"]) == 5
        and sum(len(g["clauses"]) for g in gates.values()) == 51,
        "gate counts",
    )


def file_at(root, name):
    require(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_./-]+", name),
        "relative file name",
    )
    path = root
    for part in name.split("/"):
        require(part not in ("", ".", ".."), "unsafe path")
        path = path / part
        require(not path.is_symlink(), "symlink: " + name)
    require(path.is_file() and path.stat().st_size > 0, "missing/empty: " + name)
    return path


def affected(nodes, ancestors):
    require(nodes <= ancestors.keys(), "unknown change")
    return nodes | {k for k, a in ancestors.items() if a & nodes}


def replay(root, raw, graph, ancestors, dag_hash):
    # The append-only log links each record by the SHA256 of its exact UTF-8
    # bytes without the LF delimiter. Anchor its head outside this log.
    done, seen, frozen, tip = {}, set(), {}, "0" * 64
    require(not raw or raw.endswith(b"\n"), "partial journal")
    require(b"\r" not in raw, "journal must be LF only")
    for line in raw.splitlines():
        e = load(line)
        k, state = e["node"], e["state"]
        require(
            k in graph and state in ["DONE", "FAILED", "HOLD", "INVALIDATE"],
            "node/state",
        )
        require(
            e["prev"] == tip and e["dag_sha256"] == dag_hash, "chain or DAG mismatch"
        )
        tip = hashlib.sha256(line).hexdigest()
        if state == "INVALIDATE":
            require(
                isinstance(e["reason"], str) and e["reason"].strip(), "empty reason"
            )
        else:
            a = e["attempt"]
            require(type(a) is int and a > 0 and (k, a) not in seen, "reused attempt")
            seen.add((k, a))
            expected = {p: done[p] for p in graph[k]["parents"] if p in done}
            require(
                len(expected) == len(graph[k]["parents"]) and e["parents"] == expected,
                k + " stale parents",
            )
            for field, width in [
                ("source", 40),
                ("evidence", 40),
                ("backup_manifest", 64),
            ]:
                require(
                    re.fullmatch("[a-f0-9]{%d}" % width, e[field])
                    and int(e[field], 16),
                    "bad " + field,
                )
            files = e["files"]
            need = {"drift.md", "audit.json", "commands.jsonl"}
            if state == "DONE":
                need.add(graph[k]["output"])
            require(
                isinstance(files, dict) and need <= files.keys(),
                k + " evidence missing",
            )
            for name, sha in files.items():
                f = file_at(root, f"attempt-{a}/{k}/" + name)
                require(digest(f) == sha, k + " digest mismatch: " + name)
            if state == "DONE" and (k == "F01" or "F01" in ancestors[k]):
                rc = e["rc_sha256"]
                require(re.fullmatch("[a-f0-9]{64}", rc) and int(rc, 16), "RC hash")
                if k == "F01":
                    require(rc == files["freeze.json"], "wrong freeze")
                    frozen[tip] = (rc, e["source"])
                else:
                    require(frozen[done["F01"]] == (rc, e["source"]), "RC changed")
        for dirty in affected({k}, ancestors):
            done.pop(dirty, None)
        if state == "DONE":
            done[k] = tip
    return done, tip


def table(graph):
    result = [
        "# v1.3 노드별 실행 계약",
        "",
        "DAG.json의 순서와 일치한다. 각 노드의 입력은 직전 유효 부모의 산출물 전체다. 우선 복귀는 첫 진단 지점이다. 원인이 다르면 실제 원인 노드부터 무효화한다. 상세 규정은 [PLAN_KO.md](PLAN_KO.md)를 따른다.",
        "",
    ]
    for k, n in graph.items():
        result += [
            f"## {k} · {n['title']}",
            "",
            f"선행 {', '.join(n['parents']) or '없음'} · 산출물 `{n['output']}` · 우선 복귀 {n['repair']}",
            "",
            n["work"],
            "",
            f"**검증** {n['check']}",
            "",
        ]
    return "\n".join(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", type=Path)
    ap.add_argument(
        "--run", type=Path, help="directory with journal.jsonl and attempt-N/"
    )
    ap.add_argument("--tip", help="externally anchored journal event hash")
    ap.add_argument("--changed", nargs="+", default=[])
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    path = HERE / "DAG.json"
    require(digest(path) == PIN, "DAG digest changed")
    graph, anc = check_plan(load(path.read_bytes()))
    if args.render:
        sys.stdout.write(table(graph))
        return
    require(
        (HERE / "NODES_KO.md").read_text(encoding="utf-8") == table(graph),
        "stale node table",
    )
    if args.spec:
        check_spec(args.spec)
    done, tip = {}, None
    if args.run:
        require(args.tip is not None, "supply independent --tip")
        log = args.run / "journal.jsonl"
        require(not log.is_symlink(), "invalid journal path")
        done, tip = replay(args.run, log.read_bytes(), graph, anc, digest(path))
    if args.tip is not None:
        require(args.tip == tip, "wrong journal tip")
    invalid = affected(set(args.changed), anc)
    act = set(done) - invalid
    print(
        json.dumps(
            dict(
                mode="STRUCTURE_ONLY_NOT_RELEASE_APPROVAL",
                nodes=len(graph),
                edges=sum(len(n["parents"]) for n in graph.values()),
                dag_sha256=digest(path),
                spec_checked=bool(args.spec),
                journal_tip=tip,
                recorded=len(act),
                invalidate=[k for k in graph if k in invalid],
                ready=[
                    k
                    for k, n in graph.items()
                    if k not in act and set(n["parents"]) <= act
                ],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, TypeError, ValueError, KeyError) as exc:
        sys.exit("REJECT: " + str(exc))
