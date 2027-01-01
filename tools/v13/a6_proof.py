"""Finite chess witnesses. Generation never observes engine evaluations."""

import random
import json
from pathlib import Path
import os
from .dev_replay import digest, require, fingerprint, encode
from . import a5_chess as c

ROOT = Path(os.environ.get("V6", c.ROOT.parent.with_name("alpha06")))
DOC = c.v.DOC.with_name("quartz-alpha6-20270101")
SEED = 4109201


def mates(board):
    moves = []
    for a in list(board.legal_moves):
        if board.gives_check(a):
            board.push(a)
            if board.is_checkmate():
                moves.append(a.uci())
            board.pop()
    return sorted(moves)


def sample(rng):
    import chess

    b = chess.Board()
    for _ in range(140):
        if b.is_game_over():
            return
        # Proposals may favor forcing moves, proof labels may not.
        actions = list(b.legal_moves)
        rng.shuffle(actions)
        checks = [a for a in actions if b.gives_check(a)]
        if checks:
            m = mates(b)
            if m:
                return dict(
                    moves=[a.uci() for a in b.move_stack], mate=m, position=b.epd()
                )
        b.push(rng.choice(checks or actions))


def generate():
    rng = random.Random("quartz/a6/mate/reachable")
    examples = {}
    for trial in range(5000):
        p = sample(rng)
        if p:
            examples.setdefault(p["position"], p)
        if len(examples) == 352:
            break
    require(len(examples) == 352, "mate yield")
    path = ROOT / "proof" / "witness.json"
    with path.open("x") as f:
        print(
            encode(
                dict(
                    train=list(examples.values())[:256],
                    test=list(examples.values())[256:],
                )
            ),
            file=f,
        )
    print(trial + 1, digest(path), flush=True)


def certify(p, enc, rules):
    import chess

    b = chess.Board()
    history = []
    ids = []
    for move in p["moves"]:
        require(not b.is_game_over(), "post terminal")
        rev = {s: i for i, s in rules.read("chess", history).items()}
        ids.append(rev[move])
        history.append(move)
        b.push_uci(move)
    state = enc.read("chess", ids)
    lookup = rules.read("chess", history)
    c.legal(b, lookup, state["legal"])
    require(
        b.epd() == p["position"]
        and c.outcome(b, state) is None
        and state["player"] == (1 if b.turn else -1),
        "root",
    )
    win = []
    for i, s in lookup.items():
        b.push_uci(s)
        after = enc.read("chess", ids + [i])
        if c.outcome(b, after) == state["player"]:
            require(b.is_checkmate(), "terminal certificate")
            win.append(i)
        b.pop()
    require(win and sorted(lookup[i] for i in win) == p["mate"], "mate mismatch")
    return dict(
        state,
        lane="chess",
        ply=len(ids),
        terminal_z=1,
        finished=True,
        visit_probs=[[i, 1 / len(win)] for i in win],
    )


def check(binary):
    from . import dev_learning as learn
    from contextlib import closing
    import gzip

    raw = ROOT / "proof" / "witness.json"
    src = json.loads(raw.read_text())
    by_part = {}
    seen = set()
    with closing(learn.PlanesEncoder(binary)) as enc, c.LegalProbe(binary) as rules:
        for part, items in src.items():
            rows = []
            for x in items:
                row = certify(x, enc, rules)
                key = learn.symmetry_orbit_key_v174("chess", row)[2]
                require(key not in seen, "duplicate proof")
                seen.add(key)
                rows.append(row)
            payload = ROOT / "proof" / (part + ".gz")
            payload.write_bytes(gzip.compress(encode(rows).encode(), mtime=0))
            by_part[part] = dict(
                roots=len(rows),
                actions=sum(len(x["legal"]) for x in rows),
                mates=sum(len(x["visit_probs"]) for x in rows),
                rows=fingerprint(rows),
                raw=digest(payload),
            )
            print(part, by_part[part], flush=True)
    (ROOT / "proof" / "PROOF.json").write_text(
        json.dumps(
            dict(
                binary=digest(binary),
                witness=digest(raw),
                source=digest(Path(__file__)),
                parts=by_part,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        generate()
    else:
        check(Path(sys.argv[1]))
