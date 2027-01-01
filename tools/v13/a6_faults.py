"""Exercise dual-store crash recovery with real pilot game replays on CPU.

This is a fault test, not an Elo attempt or model selection. A tiny CPU
value regressor drives optimizer/RNG state changes. Exercise the real
ReaderV13 pilot checkpoint independently without retraining it here.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal

from . import a6_state as journal

PILOT_STEP = "d8b9b8f9bce9ec2c1c4f09cb37cb257e339813ba1849a1a1b56853e1404798dd"
POINTS = (
    "before_move",
    "after_move",
    "before_save",
    "staged_bytes",
    "local_data",
    "backup_data",
    "committed",
    "mirrored",
)


def _games():
    import chess.pgn

    base = (
        Path(__file__).resolve().parents[2]
        / "docs/research/quartz-alpha5-20270101/verification"
    )
    games = []
    for section in ("self", "eval"):
        with (base / f"{section}.pgn").open() as fp:
            for _ in range(2):
                game = chess.pgn.read_game(fp)
                journal._check(game is not None and not game.errors, "PGN")
                games.append(
                    dict(
                        id=game.headers["OpeningID"],
                        result=game.headers["Result"],
                        moves=[m.uci() for m in game.mainline_moves()],
                    )
                )
                chess.pgn.read_game(fp)  # skip color reversal
    journal._check(len({g["id"] for g in games}) == 4, "exposure")
    return games


def _play(base, backup, fault):
    import chess
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(4109201)
    torch.use_deterministic_algorithms(True)
    model = torch.nn.Linear(2, 1)
    optim = torch.optim.AdamW(model.parameters())
    games = _games()
    current = journal.load(base, backup)
    if current:
        journal._check(not current["degraded"], "unexpected degradation")
        meta = current["metadata"]
        s = torch.load(
            current["files"]["step.pt"], weights_only=True, map_location="cpu"
        )
        model.load_state_dict(s["model"], strict=True)
        optim.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"])
        generation = current["generation"]
        journal._check(current["opponent_allowed"] == (generation == 0), "cutoff lost")
        previous = current["receipt"]
    else:
        meta = dict(
            pending_ids=[g["id"] for g in games],
            train_ids=[],
            eval_ids=[],
            replay_ids=[],
            moves=games[0]["moves"][:-1],
            archive=[],
            ledger=[],
            losses=[],
        )
        generation, previous = 0, None

    def point(name):
        if fault == name:
            os.kill(os.getpid(), signal.SIGKILL)

    def commit():
        tmp = base / "working.pt"
        with tmp.open("wb") as f:
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=optim.state_dict(),
                    rng=torch.get_rng_state(),
                ),
                f,
            )
        return journal.save(
            base,
            backup,
            generation=generation,
            previous=previous,
            metadata=meta,
            opponent_allowed=generation == 0,
            files={"step.pt": tmp},
        )

    if not current:
        previous = commit()
    journal._point = point
    for i in range(generation, 2):
        g, held = games[i], games[i + 2]
        board = chess.Board()
        prefix = meta["moves"]
        journal._check(prefix == g["moves"][: len(prefix)], "move prefix")
        for token in prefix:
            board.push_uci(token)
        point("before_move")
        for token in g["moves"][len(prefix) :]:
            board.push_uci(token)
            prefix.append(token)
        point("after_move")
        journal._check(board.result() == g["result"] != "*", "game replay")
        meta["archive"].append(prefix)
        meta["moves"] = []
        z = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}[g["result"]]
        x = torch.tensor([[len(prefix) / 100, len(board.piece_map()) / 32]])
        loss = (model(x + torch.rand_like(x)) - z).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        meta["losses"].append(float(loss.detach()))
        meta["train_ids"].append(g["id"])
        meta["eval_ids"].append(held["id"])
        meta["ledger"].append(held)
        for token in (g["id"], held["id"]):
            meta["pending_ids"].remove(token)
        meta["replay_ids"] = [
            meta["train_ids"][j] for j in torch.randperm(i + 1).tolist()
        ]
        generation += 1
        previous = commit()


def _run(*args):
    proc = mp.get_context("spawn").Process(target=_play, args=args)
    proc.start()
    proc.join(90)
    if proc.is_alive():
        proc.kill()
        proc.join()
        raise TimeoutError("unexpected worker timeout")
    return proc.exitcode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("local", type=Path)
    p.add_argument("backup", type=Path)
    p.add_argument("pilot", type=Path)
    args = p.parse_args()
    for d in (args.local, args.backup):
        d.mkdir(parents=True)
    journal._check(
        args.local.stat().st_dev != args.backup.stat().st_dev, "one filesystem"
    )
    results = []
    for fault in (None, *POINTS):
        name = fault or "control"
        paths = args.local / name, args.backup / name
        status = _run(*paths, fault)
        if fault is not None:
            journal._check(status == -signal.SIGKILL, f"kill {fault}: {status}")
            interrupted = journal.load(*paths)
            crossed = fault in ("committed", "mirrored")
            journal._check(
                interrupted["generation"] == int(crossed)
                and interrupted["opponent_allowed"] != crossed,
                "commit boundary",
            )
            journal._check(_run(*paths, None) == 0, "worker restart")
        else:
            journal._check(status == 0, "control worker")
        final = journal.load(*paths)
        journal._check(
            final["generation"] == 2
            and not final["opponent_allowed"]
            and not final["degraded"]
            and not final["metadata"]["pending_ids"],
            "unfinished replay",
        )
        if not fault:
            receipt = final["receipt"]
        journal._check(final["receipt"] == receipt, "resume diverged")
        results.append(
            dict(
                point=name,
                status=status,
                recovered_generation=interrupted["generation"] if fault else None,
                final_receipt=final["receipt"],
            )
        )
        print(name, status, receipt, flush=True)
    import torch
    from .a5_restart import exact
    from .dev_replay import fingerprint

    journal._check(journal._digest(args.pilot) == PILOT_STEP, "A5 payload")
    pair = args.local / "reader", args.backup / "reader"
    token = journal.save(
        *pair,
        generation=0,
        metadata={},
        opponent_allowed=False,
        files={"step9.pt": args.pilot},
    )
    restored = journal.load(*pair, expected=token)
    payload = torch.load(
        restored["files"]["step9.pt"], weights_only=True, map_location="cpu"
    )
    semantic = fingerprint(exact(payload))
    journal._check(
        semantic == "a98937c3476b0615623bec3a7a05889b9a412469d6ffd6c16898036a3afe08e8",
        "A5 semantic replay",
    )
    result = dict(
        schema="a6-state-1",
        two_devices=True,
        runs=results,
        pilot=PILOT_STEP,
        pilot_semantic=semantic,
        optimizer_slots=len(payload["optimizer"]["state"]),
        model_tensors=len(payload["model"]),
        order_size=len(payload["order"]),
        tests="bounded CPU process death, simulated cutoff, two updates",
        state_source=journal._digest(Path(journal.__file__)),
        test_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (args.local / "STATE.json").write_text(json.dumps(result, indent=2) + "\n")
    print("verified", semantic)


if __name__ == "__main__":
    main()
