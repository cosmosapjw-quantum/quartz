#!/usr/bin/env python3
"""Independent replay audit of shadow certificates (pure Python, no engine).

For every searched move that carried a shadow certificate, rebuild the board
from the opening and move list, recompute the certificate kind with an
independent brute-force 2-ply/3-ply check, and report what happened next.
"""

import collections
import json
import sys

N, W = 7, 4


def wins(board, mv, p):
    r0, c0 = divmod(mv, N)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for s in (1, -1):
            r, c = r0 + s * dr, c0 + s * dc
            while 0 <= r < N and 0 <= c < N and board[r * N + c] == p:
                cnt += 1
                r += s * dr
                c += s * dc
        if cnt >= W:
            return True
    return False


def legal(b):
    return [i for i in range(N * N) if b[i] == 0]


def opp_has_win(b, p):
    return any(wins(b, m, -p) for m in legal(b))


def safe_moves(b, p):
    out = []
    for m in legal(b):
        b[m] = p
        if not opp_has_win(b, p):
            out.append(m)
        b[m] = 0
    return out


def main(path):
    stats = collections.Counter()
    for line in open(path):
        g = json.loads(line)
        b = [0] * (N * N)
        p = 1
        for m in json.loads(json.dumps(g["opening_id"].split("_")[1:])):
            pass
        mv0 = [int(x) for x in g["opening_id"].split("_")[1:]]
        for m in mv0:
            b[m] = p
            p = -p
        moves = g["moves"]
        for i, rec in enumerate(moves):
            meta = rec.get("meta") or {}
            cert = meta.get("shadow_certificate")
            if cert and rec["side"] == "X":
                kind = cert["kind"]
                if not any(wins(b, m, p) for m in legal(b)):
                    sm = safe_moves(b, p)
                    indep = "lost" if not sm else ("block" if len(sm) == 1 else "multi")
                else:
                    indep = "win"
                stats[(kind, indep)] += 1
                best = rec["best"]
                b2 = list(b)
                b2[best] = p
                nxt = moves[i + 1]["best"] if i + 1 < len(moves) else None
                opp_won_next = nxt is not None and wins(b2, nxt, -p)
                stats[
                    (kind, "opp_won_next" if opp_won_next else "opp_not_won_next")
                ] += 1
            b[rec["best"]] = p
            p = -p
    for k, v in sorted(stats.items()):
        print(k, v)


if __name__ == "__main__":
    main(sys.argv[1])
