"""Supervised A7. New protocol and cohorts use their own namespaces.
Reuse the A6 journal format; starting positions, models and games are never pooled.
"""

import fcntl
import os
from pathlib import Path
import re
import shutil
from unittest.mock import patch
from contextlib import ExitStack
from . import a6_cycle as q, a6_play as a, a6_proof as p, a7_recovery as rec
from .dev_replay import digest, require
from quartz import chess_rapid, stability

ENGINE = "3383acfaf486072a3d9253414b2a6841c87ef61ca58a9b7c1a415ce918b49946"


def binary():
    exe = Path(os.environ["B2"]) / "a7/release/mcts_demo"
    require(digest(exe) == ENGINE, "A7 engine changed")
    return exe


def permit(prior, model, excluded, seal):
    require(type(prior) is bool, "cutoff")
    if not prior or seal is None:
        return prior
    campaign, witness, spec, receipt = seal
    report = chess_rapid.audit(
        campaign,
        witness,
        candidate=model,
        spec=spec,
        receipt=receipt,
        excluded=excluded,
    )
    return not report["human_1000"]


def target(env):
    keys = ("A7_CAMPAIGN", "A7_WITNESS", "A7_SPEC_SHA", "A7_RECEIPT")
    if not any(k in env for k in keys):
        return None
    require(all(env.get(k) for k in keys), "partial target")
    return (
        chess_rapid._read(Path(env[keys[0]])),
        chess_rapid._read(Path(env[keys[1]])),
        env[keys[2]],
        env[keys[3]],
    )


def main():
    import chess
    from quartz.dead import Board
    from . import a6_receipt

    name = os.environ["A7_RUN"]
    k = int(os.environ["A7_GEN"])
    require(
        re.fullmatch("a7_[A-Za-z0-9][A-Za-z0-9_-]{0,43}", name) and k > 0, "A7 campaign"
    )
    require(
        not any(
            os.environ.get(t)
            for t in ("A6_TARGET", "A6_WITNESS", "A6_POOL_SHA", "A6_RECEIPT")
        ),
        "legacy evidence",
    )
    backup = Path(os.environ["Z"]) / "alpha06/live" / name
    primary = p.ROOT / "sessions" / name
    root = Path(os.environ["B2"]) / "alpha06-sessions" / name
    require(
        Path("/media", Path.home().name, "backup").is_mount()
        and primary.parent.stat().st_dev != Path(os.environ["Z"]).stat().st_dev,
        "backup",
    )
    require(
        shutil.disk_usage(p.ROOT).free > 200_250_000_000
        and shutil.disk_usage(root.parent).free > 20_250_000_000,
        "storage reserve",
    )
    root.mkdir(exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((root / "lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        for store in (primary, backup):
            store.mkdir(exist_ok=True, parents=True)
            q.put(
                store / "protocol.json",
                dict(
                    engine=digest(binary()),
                    launcher=digest(Path(__file__)),
                    cohort=digest(Path(chess_rapid.__file__)),
                    recovery=digest(Path(rec.__file__)),
                    rules=digest(Path(__file__).parents[2] / "quartz/dead.py"),
                    sf=digest(Path(os.environ["SF"])),
                ),
            )
        # This is a standalone single-campaign process. Restrict Board adaptation to its lifetime.
        stack.enter_context(patch.object(chess, "Board", Board))
        stack.enter_context(patch.object(a, "binary", binary))
        stack.enter_context(patch.object(q, "put", rec.publish))
        stack.enter_context(patch.object(q, "permit", permit))
        q.cycle(k, root, (primary, backup), target(os.environ))
        audit = a6_receipt.inspect(name, k)
        report = stability.assess(campaign=True, **audit["ledger"])
        folder = root / f"round-{k:05}"
        q.put(folder / "audit.json", audit)
        q.put(folder / "diagnostic.json", report)
        print(
            "VERIFIED",
            audit["receipt"],
            report["attempts"][-1]["stability"],
            flush=True,
        )


if __name__ == "__main__":
    main()
