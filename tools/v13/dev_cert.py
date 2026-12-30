"""Two-ply, deadline-free Omok certificates. Never reads a future outcome for the target."""

from collections import Counter
from contextlib import closing
import gzip
import json
import math
from pathlib import Path
import tempfile

from . import dev_replay as d

LANE = "gomoku15_omok"
OLD = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"
RULE_SHA = "274c31b93ac181a685bda98606a9fc878bf23094b2acd672ce2c5eb34f4ef2e8"


def project(legal, safe, visits):
    """Given a complete certificate, return (mode, sparse CE target)."""
    support = dict(visits)
    d.require(
        len(set(legal)) == len(legal)
        and len(safe) == len(set(safe))
        and set(safe) <= set(legal)
        and set(support) <= set(legal)
        and len(support) == len(visits)
        and all(math.isfinite(p) and p >= 0 for p in support.values())
        and math.isclose(math.fsum(support.values()), 1.0, abs_tol=1e-6),
        "bad support",
    )
    retained = [[a, support[a]] for a in safe if support.get(a, 0.0) > 0]
    mass = math.fsum(p for _, p in retained)
    if mass > 0:
        return "renormalized", [[i, p / mass] for i, p in retained]
    if len(safe) == 1:
        return "single", [[safe[0], 1.0]]
    return "mask", []


def wins(stones, move, player):
    """An Omok win through a legal newly placed stone. Black needs exactly five."""
    x, y = divmod(move, 15)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for k in (-1, 1):
            i, j = x + k * dx, y + k * dy
            while 0 <= i < 15 and 0 <= j < 15 and i * 15 + j in stones:
                n += 1
                i, j = i + k * dx, j + k * dy
        if n == 5 or (n > 5 and player == -1):
            return True
    return False


def exhaustive(read, history, player, legal):
    d.require(
        len(set(history)) == len(history)
        and set(history) <= set(range(225))
        and player == (-1) ** len(history),
        "history",
    )
    root = read(history)
    d.require(
        not root["finished"]
        and root["player"] == player
        and sorted(root["legal"]) == sorted(legal)
        and len(set(legal)) == len(legal)
        and legal,
        "root mismatch",
    )
    own, other = (
        set(history[len(history) % 2 :: 2]),
        set(history[1 - len(history) % 2 :: 2]),
    )
    safe, replies, terminal, checked = [], {}, {}, 0
    for action in legal:
        child = read(history + [action])
        d.require(child["player"] == -player, "turn mismatch")
        if child["finished"]:
            z = child["outcome_p1"]
            d.require(
                z in (-1, 0, 1) and (z == player) == wins(own, action, player),
                "terminal mismatch",
            )
            terminal[action] = z
            if z != -player:
                safe.append(action)
            continue
        opp = child["legal"]
        d.require(
            opp
            and len(set(opp)) == len(opp)
            and not wins(own, action, player)
            and set(opp) <= set(range(225)) - own - other - {action},
            "child mismatch",
        )
        # A legal placement changes one cell. A new line must contain that cell.
        # The previous mover's stone cannot contribute to a line of the other colour.
        threats = [a for a in opp if wins(other, a, -player)]
        checked += len(opp)
        if not threats:
            safe.append(action)
        for reply in threats:
            leaf = read(history + [action, reply])
            d.require(
                leaf["finished"] and leaf["outcome_p1"] == -player, "witness mismatch"
            )
        replies[action] = threats
    return dict(safe=safe, replies=replies, terminal=terminal, checked=checked)


def run(folder, out):
    from .l02_architectures import PlanesEncoder

    panel, games = folder / "panel.json", folder / (LANE + ".jsonl.gz")
    old = json.loads((OLD / "veto.json").read_text())
    d.require(
        d.digest(panel) == d.digest(OLD / "panel.json")
        and d.digest(games)
        == old["input"]
        == json.loads(panel.read_text())["files"][games.name]
        and d.digest(d.BIN) == old["binary"] == d.BINARY
        and d.digest(OLD.parents[2] / "src/games/gomoku15.rs") == RULE_SHA,
        "source mismatch",
    )
    prior = {(e["role"], e["gid"], e["arm"], e["ply"]): e for e in old["cases"]}
    cases, seen = [], set()
    raw = out / "evidence.jsonl"
    with (
        closing(PlanesEncoder(d.BIN)) as enc,
        gzip.open(games, "rt") as f,
        raw.open("x") as stream,
    ):

        def read(h):
            return enc.read(LANE, h)

        for pair in map(json.loads, f):
            for g in pair["games"]:
                for r in g["rows"]:
                    ply = r["ply"]
                    a = r["chosen_idx"]
                    visits = r["visit_probs"]
                    if a in dict(visits):
                        continue
                    key = pair["role"], pair["gid"], g["arm"], ply
                    d.require(
                        key in prior
                        and key not in seen
                        and a == g["moves"][ply]
                        and a == prior[key]["chosen"]
                        and a in r["legal"],
                        "unknown conflict",
                    )
                    history = g["moves"][:ply]
                    proof = exhaustive(read, history, r["player"], r["legal"])
                    mode, target = project(r["legal"], proof["safe"], visits)
                    # Previous certificate checked *all* replies after the chosen and visited moves.
                    before = prior[key]["visited_results"]
                    d.require(
                        set(map(int, before)) == set(dict(visits)), "visited mismatch"
                    )
                    for action, result in [
                        (a, prior[key]["selected_result"]),
                        *((int(i), x) for i, x in before.items()),
                    ]:
                        d.require(
                            proof["replies"].get(action, []) == result["replies"]
                            and proof["terminal"].get(action) == result["terminal"],
                            "prior mismatch",
                        )
                    case = dict(
                        lane=LANE,
                        role=key[0],
                        gid=key[1],
                        arm=key[2],
                        ply=ply,
                        history=history,
                        player=r["player"],
                        chosen=a,
                        visited=list(dict(visits)),
                        legal=r["legal"],
                        safe=proof["safe"],
                        target=target,
                        mode=mode,
                        replies_checked=proof["checked"],
                        direct_wins=len(proof["terminal"]),
                        winning_replies=sum(map(len, proof["replies"].values())),
                        proof_sha256=d.fingerprint(proof),
                    )
                    stream.write(d.encode(dict(case=case, proof=proof)) + "\n")
                    seen.add(key)
                    cases.append(case)
    d.require(
        len(cases) == len(old["cases"]) == 15 and seen == set(prior),
        "incomplete coverage",
    )
    return dict(
        **d.DEV,
        binary=d.BINARY,
        rule_sha256=RULE_SHA,
        input=d.digest(games),
        panel=d.digest(panel),
        prior=d.digest(OLD / "veto.json"),
        evidence_sha256=d.digest(raw),
        cases=cases,
        summary=dict(
            roles=dict(Counter(x["role"] for x in cases)),
            modes=dict(Counter(x["mode"] for x in cases)),
            chosen_unique=sum(x["safe"] == [x["chosen"]] for x in cases),
            legal=sum(len(x["legal"]) for x in cases),
            checked=sum(x["replies_checked"] for x in cases),
            winning_replies=sum(x["winning_replies"] for x in cases),
        ),
    )


if __name__ == "__main__":
    base = d.OUT / "fusion/cert"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=base))
    print(out, flush=True)
    report = run(d.OUT / "p01/learn/panel-1s4_ui8m", out)
    (out / "cert.json").write_text(
        json.dumps(report, allow_nan=False, sort_keys=True) + "\n"
    )
    print(report["summary"])
