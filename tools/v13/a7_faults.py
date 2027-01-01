"""Two-store CPU fault rehearsal on a frozen G3 game. No real cutoff or Elo update."""

import argparse
from contextlib import ExitStack
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
from unittest.mock import patch

from . import a6_state as journal
from .a6_state import _check as check, _digest as digest

G3 = "76b16556b05fb710d4edb5d2bafb16e046e1dd92da5c98488e0959175eb14820"
POINTS = (
    "before_launch",
    "after_launch",
    "after_move",
    "pgn_bytes",
    "pgn_staged_bytes",
    "pgn_committed",
    "before_cutoff",
    "cutoff_backup_data",
    "cutoff_committed",
    "cutoff_mirrored",
    "after_cutoff",
)


def source(folder, receipt):
    import chess
    from quartz import panel_elo as pe
    from . import a6_report
    from .dev_replay import fingerprint

    check(digest(receipt) == G3, "G3 receipt mismatch")
    snap = json.loads(receipt.read_bytes())
    check(snap["generation"] == 3 and snap["opponent_allowed"], "G3 state")
    for name in ("ledger.json", "games.gz", "roster.json", "summary.json"):
        check(digest(folder / name) == snap["files"][name], "G3 input drift")
    ledger = json.loads((folder / "ledger.json").read_bytes())
    rating = pe.campaign(**ledger)
    summary = json.loads((folder / "summary.json").read_bytes())
    check(
        rating["receipt"] == snap["metadata"]["last"] == summary["panel"]["receipt"],
        "G3 ledger",
    )
    games = json.loads(gzip.decompress((folder / "games.gz").read_bytes()))
    check(fingerprint(games) == summary["games"], "G3 games")
    g = games[0]
    op = json.loads((folder / "roster.json").read_bytes())["train"][0]
    pgn = a6_report.replay(g, op, "train")
    check(g["turns"][-1]["actor"] == "sf" and g["termination"] == "CHECKMATE", "G3 job")
    b = chess.Board()
    for m in g["moves"][:-1]:
        b.push_uci(m)
    mates = []
    for m in b.legal_moves:
        c = b.copy()
        c.push(m)
        if c.is_checkmate():
            mates.append(m.uci())
    check(mates == g["moves"][-1:], "expected unique one-move mate")
    return (
        dict(
            state=G3,
            panel=rating["receipt"],
            sample=0,
            opening=fingerprint(op["moves"]),
            games=snap["files"]["games.gz"],
            parent=summary["fit"]["parent"],
            candidate=summary["fit"]["candidate"],
            move=mates[0],
        ),
        b,
        pgn,
    )


def worker(paths, pipe, point, meta, pgn):
    def stop(name):
        if name == point:
            os.kill(os.getpid(), signal.SIGKILL)

    head = journal.load(*paths)
    check(head and not head["degraded"], "missing head")
    if head["generation"] == 0:
        check(head["opponent_allowed"], "unauthorized launch")
        stop("before_launch")
        pipe.send("launch")
        check(pipe.recv() == "Stockfish 16", "different engine")
        stop("after_launch")
        pipe.send("move")
        check(pipe.recv() == meta["move"], "mate changed")
        stop("after_move")
        stage = paths[0] / "working.pgn"
        with stage.open("wb") as f:
            f.write(pgn.encode())
            f.flush()
            os.fsync(f.fileno())
        stop("pgn_bytes")
        with patch.object(journal, "_point", lambda at: stop("pgn_" + at)):
            token = journal.save(
                *paths,
                generation=1,
                previous=head["receipt"],
                metadata=dict(meta, train_ids=[meta["opening"]], cutoff_requested=True),
                files={"game.pgn": stage},
                opponent_allowed=True,
            )
        head = journal.load(*paths, expected=token)
    check(
        head["metadata"]["cutoff_requested"]
        and head["files"]["game.pgn"].read_text() == pgn,
        "consumed job",
    )
    if head["opponent_allowed"]:
        stop("before_cutoff")
        with patch.object(journal, "_point", lambda at: stop("cutoff_" + at)):
            token = journal.save(
                *paths,
                generation=1,
                previous=head["receipt"],
                metadata=head["metadata"],
                files=head["files"],
                opponent_allowed=False,
            )
        head = journal.load(*paths, expected=token)
        stop("after_cutoff")
    check(not head["opponent_allowed"], "cutoff missing")
    pipe.send("launch")
    check(pipe.recv() is None, "launch after cutoff")
    pipe.send("done")


def _launch(stack, paths):
    from . import a6_play

    state = journal.load(*paths)
    enabled = (
        not state["degraded"]
        and state["opponent_allowed"]
        and not state["metadata"].get("cutoff_requested", False)
        and state["generation"] == 0
    )
    return a6_play.opponent(stack, enabled)


def run(paths, point, meta, board, pgn):
    # The supervisor owns UCI, so a killed request worker cannot orphan Stockfish.
    import chess.engine

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(paths, child, point, meta, pgn))
    proc.start()
    child.close()
    events = []
    try:
        with parent, ExitStack() as services:
            sf = None
            while True:
                check(parent.poll(30), "worker timed out")
                try:
                    op = parent.recv()
                except EOFError:
                    break
                if op == "done":
                    break
                if op == "launch":
                    sf = _launch(services, paths)
                    events.append("ready" if sf else "denied")
                    parent.send(sf.id["name"] if sf else None)
                else:
                    check(op == "move" and sf is not None, "unbound request")
                    answer = sf.play(board, chess.engine.Limit(depth=1)).move.uci()
                    events.append(answer)
                    parent.send(answer)
        proc.join(30)
        check(not proc.is_alive(), "worker exit timeout")
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
    return proc.exitcode, events


def main():
    import chess
    from . import a6_play

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("g3", "receipt", "local", "mirror"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    meta, board, pgn = source(args.g3, args.receipt)
    args.local.mkdir(mode=0o700)
    args.mirror.mkdir(mode=0o700)
    check(args.local.stat().st_dev != args.mirror.stat().st_dev, "need two stores")
    rows = []
    for fault in (None, *POINTS):
        name = fault or "control"
        paths = args.local / name, args.mirror / name
        journal.save(
            *paths,
            generation=0,
            metadata=dict(meta, pending_ids=[meta["opening"]]),
            files={},
            opponent_allowed=True,
        )
        rc, events = run(paths, fault, meta, board, pgn)
        check(rc == (-signal.SIGKILL if fault else 0), "worker status")
        state = journal.load(*paths)
        expect = 0 if name in POINTS[:5] else 1 if name in POINTS[5:8] else 2
        check(
            state["seq"] == expect
            and not state["degraded"]
            and state["opponent_allowed"] == (expect < 2),
            "commit boundary",
        )
        resumed = []
        if fault:
            rc2, resumed = run(paths, None, meta, board, pgn)
            check(rc2 == 0, "restart")
        check(
            (resumed if fault else events)
            == (
                ["ready", meta["move"], "denied"]
                if not fault or not expect
                else ["denied"]
            ),
            "restart launch",
        )
        done = journal.load(*paths)
        check(
            not done["degraded"] and not done["opponent_allowed"] and done["seq"] == 2,
            "cutoff state",
        )
        check(done["files"]["game.pgn"].read_text() == pgn, "PGN drift")
        for store in paths:
            check(
                (store / "receipts" / "CUTOFF").read_text() == done["receipt"],
                "cutoff marker",
            )
        try:
            journal.save(
                *paths,
                generation=1,
                metadata=done["metadata"],
                files=done["files"],
                previous=done["receipt"],
                opponent_allowed=True,
            )
        except ValueError as exc:
            check("irreversible cutoff" in str(exc), "unexpected recovery failure")
        else:
            raise ValueError("opponent re-enabled")
        if not fault:
            control = done["receipt"]
        check(control == done["receipt"], "recovery diverged")
        rows.append(
            dict(
                point=name,
                exit=rc,
                sequence=expect,
                events=events,
                restart=resumed,
                receipt=done["receipt"],
            )
        )
        print(name, rc, events, resumed, flush=True)
    (args.local / "game.pgn").write_text(pgn)
    report = dict(
        schema="quartz-a7-cpu-ops-v1",
        source=meta,
        pgn=digest(args.local / "game.pgn"),
        binary=a6_play.c.SF,
        engine="Stockfish 16",
        chess=chess.__version__,
        depth=1,
        script=digest(Path(__file__)),
        journal=digest(Path(journal.__file__)),
        launcher=digest(Path(a6_play.__file__)),
        runs=rows,
        two_filesystems=True,
        scope="G3 replay, live final UCI move, SIGKILL of request worker, supervised engine, simulated local cutoff",
    )
    (args.local / "FAULTS.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
