"""Independent finite-game check via the frozen Rust terminal and legality interface."""

from collections import Counter
from contextlib import closing
import json
import sys

from .dev_link import BASE, DATA, OUT, d, read_jsonl, ttt_regret, value


def solve(read):
    table, counts, edges = {}, Counter(), Counter()

    immediate, exposure, terminal = {}, Counter(), set()

    def visit(board, history):
        if board in table:
            return table[board]
        r = read(history)
        p = 1 if len(history) % 2 == 0 else -1
        d.require(r["player"] == p, "turn")
        if r["finished"]:
            d.require(not r["legal"] and r["outcome_p1"] in (-1, 0, 1), "terminal")
            u = int(r["outcome_p1"])
            terminal.add(board)
            counts[u] += 1
            immediate[board] = u == p
        else:
            d.require(
                sorted(r["legal"]) == [i for i, x in enumerate(board) if not x], "legal"
            )
            moves = []
            for a in r["legal"]:
                child = board[:a] + (p,) + board[a + 1 :]
                x = visit(child, history + [a])
                moves.append((a, x, child))
            immediate[board] = any(
                immediate_child in table
                and table[immediate_child] == p
                and immediate_child in terminal
                for _, _, immediate_child in moves
            )
            u = (max if p == 1 else min)(x for _, x, _ in moves)
            for a, x, child in moves:
                regret = p * (u - x)
                d.require(
                    ttt_regret(history, a) == regret, "negamax vs absolute minimax"
                )
                edges[regret] += 1
                # A terminal child is dangerous only when the old mover has just lost.
                exposure[
                    ("exposed" if immediate[child] else "unexposed")
                    + f"_regret_{regret}"
                ] += 1
        d.require(value(tuple(p * v for v in board)) == p * u, "state value")
        table[board] = u
        return u

    start = visit((0,) * 9, [])
    return dict(
        one_ply_vs_regret=dict(exposure),
        start_p1=start,
        states=len(table),
        terminals_p1=dict(counts),
        edges_by_regret=dict(edges),
        after_center={a: ttt_regret([4], a) for a in range(9) if a != 4},
    )


def audit(folder):
    from .l02_architectures import PlanesEncoder

    d.require(
        folder.resolve().parent == OUT and d.digest(d.BIN) == d.BINARY, "frozen oracle"
    )
    raw = BASE / "crossover/tmpbn5sm7_t/joined.jsonl"
    src = folder / "link.json"
    r = json.loads(src.read_text())
    d.require(
        r["source"] == d.digest(d.Path(__file__).with_name("dev_link.py"))
        and d.digest(raw)
        == r["joined"]
        == json.loads((DATA / "crossover.json").read_text())["joined"]
        and all(d.digest(folder / k) == sha for k, sha in r["files"].items()),
        "source drift",
    )
    with closing(PlanesEncoder(d.BIN)) as enc:
        result = solve(lambda h: enc.read("tictactoe", h))
    d.require(result["start_p1"] == 0 and result["states"] == 5478, "finite graph")
    exceptions = []
    for row in read_jsonl(raw):
        if row["lane"] != "tictactoe":
            continue
        a = row["response"]["chosen_idx"]
        hist = row["request"]["moves"]
        regret = ttt_regret(hist, a)
        if regret:
            exceptions.append(
                dict(
                    arm=row["arm"],
                    model=row["model"],
                    version=row["version"],
                    request=d.fingerprint(row["request"]),
                    history=hist,
                    action=a,
                    regret=regret,
                    sims=row["response"]["sims_total"],
                    rtt_ns=row["rtt_ns"],
                    search_miss=row["response"]["deadline_miss"],
                )
            )
    result.update(
        exceptions=exceptions, source=d.digest(d.Path(__file__)), parent=d.digest(src)
    )
    r.update(exact_ttt=result)
    with (folder / "exact_report.json").open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)
        f.write("\n")
    return result


if __name__ == "__main__":
    print(audit(d.Path(sys.argv[1])))
