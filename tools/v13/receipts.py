"""Seal one reviewed, already published node. Never publishes or authorizes release.

Run with the recovery source branch and origin evidence objects present locally.
A separate evidence commit and ack are required after sealing. Do not run the
legacy node_close publisher on the recovery namespace.
"""

import argparse
import fcntl
import json
import os
import subprocess
import tempfile
from tools.v13.recovery import (
    RUN,
    SRC,
    BACKUPS,
    PIN,
    EVIDENCE_REF,
    git,
    digest,
    require,
    load_plan,
    replay,
    verify_ack,
)


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def immutable(p, data):
    if p.exists():
        require(
            not p.is_symlink() and p.read_bytes() == data, "conflicting stored bytes"
        )
        return
    with p.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def run(args):
    root = RUN / "recovery-v2"
    root.mkdir(exist_ok=True)
    ledger = root / "journal.jsonl"
    graph = load_plan()
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        head = git("rev-parse", "HEAD")
        active, tip = replay(graph, RUN, head, ledger)
        remote = git("ls-remote", "--exit-code", "origin", EVIDENCE_REF).split()[0]
        if args.ack:
            require(ledger.exists() and not args.node, "use --ack alone")
            snapshot = BACKUPS / "journal" / (tip + ".jsonl")
            immutable(snapshot, ledger.read_bytes())
            proposed = dict(tip=tip, evidence=remote)
            verify_ack(RUN, active, tip, proposed)
            dest = root / "latest_ack.json"
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
                f.write(encode(proposed) + b"\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, dest)
            print("ACK", tip, remote)
            return
        node = args.node
        require(node in graph, "invalid node")
        row = dict(id=node, state=args.state, dag=PIN, prev=tip)
        if args.state != "INVALIDATE":
            require(type(args.attempt) is int and args.attempt > 0, "attempt")
            row["attempt"] = args.attempt
        if ledger.exists():
            last = json.loads((root / "latest_ack.json").read_text())
            require(last["tip"] == tip, "unacknowledged previous event")
            git("merge-base", "--is-ancestor", last["evidence"], remote)
            require(
                subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(SRC),
                        "show",
                        remote + ":runs/v13/recovery-v2/journal.jsonl",
                    ]
                )
                == ledger.read_bytes(),
                "diverged journal",
            )
        if args.state == "DONE":
            require(
                not git("status", "--porcelain", "--untracked-files=all"),
                "dirty source",
            )
            require(node not in active, "invalidate before repeating")
            base = f"attempt-{args.attempt}/{node}"
            folder = RUN / base
            review = json.loads((folder / "node_review.json").read_text())
            require(
                review["source"] == head and review["independent_check"] is True,
                "review missing",
            )
            parents = graph[node]["parents"]
            require(set(parents) <= active.keys(), "missing parents")
            files = {}
            for p in sorted(folder.rglob("*")):
                require(not p.is_symlink(), "linked file")
                if p.is_file() and p != folder / "witness.json":
                    name = p.relative_to(folder).as_posix()
                    data = subprocess.check_output(
                        [
                            "git",
                            "-C",
                            str(SRC),
                            "show",
                            f"{remote}:runs/v13/{base}/{name}",
                        ]
                    )
                    require(data == p.read_bytes(), "unpublished file " + name)
                    files[name] = digest(p)
            with tempfile.NamedTemporaryFile() as f:
                subprocess.run(
                    ["tar", "-cf", f.name, "-C", str(folder), "--", *files], check=True
                )
                h = digest(type(folder)(f.name))
                immutable(BACKUPS / "receipts" / (h + ".tar"), f.read())
            body = dict(source=head, evidence=remote, files=files, backup=h)
            w = folder / "witness.json"
            immutable(w, encode(dict(verified=True, **body)) + b"\n")
            row.update(
                body, parents={p: active[p]["tip"] for p in parents}, witness=digest(w)
            )
        else:
            require(args.reason and args.reason.strip(), "reason required")
            row["reason"] = args.reason
        prior = ledger.read_bytes() if ledger.exists() else b""
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            f.write(prior + encode(row) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        candidate = type(ledger)(f.name)
        try:
            _, new_tip = replay(graph, RUN, head, candidate)
            immutable(
                BACKUPS / "journal" / (new_tip + ".jsonl"), candidate.read_bytes()
            )
            os.replace(candidate, ledger)
        finally:
            candidate.unlink(missing_ok=True)
        print("PENDING_ACK", new_tip)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node")
    parser.add_argument("--attempt", type=int)
    parser.add_argument(
        "--state", choices=["DONE", "HOLD", "FAILED", "INVALIDATE"], default="DONE"
    )
    parser.add_argument("--reason")
    parser.add_argument("--ack", action="store_true")
    run(parser.parse_args())
