"""Replay the January live tickets using only the raw evidence, NumPy and SciPy.

TTT calibration uses the Lo Shu magic square. Rank values use the incomplete
beta integral. Bellman updates use the positive part, independent of the
production implementation. This script checks supplied endgame labels and
actual action costs. The independent game-rule oracle is a separate check.
"""

import argparse
from collections import Counter
from functools import cache
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.special import betainc

MANIFESTS = {
    "tree/tmpr85d62b8": "fb01626a75ac3ed297f81226d127e2ca66519f2a7f56bd280e36826d39c861e2",
    "replica/Gen2-174-b8t4s6cv": "d7150020090d1eed017cca279bd06c2f69eacbe23d83885a34e2b45e3a2b016e",
    "replica/Combo171-ffklln8e": "3feaa4a649aad83d6c419f7c2db769ef8a7044c79ed35d4cfa9185bfadea9a73",
}
LANES = ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")
MODES = ("alternate", "gap", "static", "reopen", "rank", "likelihood")
MAGIC = (8, 1, 6, 3, 5, 7, 4, 9, 2)


def check(flag, label):
    if not flag:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def solve(a, b):
    if any(sum(k) == 15 for k in itertools.combinations(b, 3)):
        return -1
    free = set(range(1, 10)) - set(a) - set(b)
    return max([-solve(b, tuple(sorted((*a, x)))) for x in free], default=0)


def q(moves, x):
    a = [MAGIC[i] for i in moves[::2]]
    b = [MAGIC[i] for i in moves[1::2]]
    if len(moves) % 2:
        a, b = b, a
    return -solve(tuple(b), tuple(sorted((*a, MAGIC[x]))))


def keys(row, short):
    n = len(row["legal"])
    p = dict(short["visit_probs"])
    a, b = sorted([0, *p.values()], reverse=True)[:2]
    sig = [
        short["root_value"] >= 0,
        a >= 0.5,
        sum(w > 0 for w in p.values()) * 2 >= n,
        a == b,
        p.get(short["chosen_idx"], 0) == a,
        len(row["moves"]) % 2,
        n <= short["sims_total"],
        (a - b) * n > 1,
    ]
    return np.arange(28), np.array(
        [2 * x + y for x, y in itertools.combinations(sig, 2)]
    )


def gap(z):
    a, b = sorted([0, *dict(z["visit_probs"]).values()], reverse=True)[:2]
    return b - a


def calibrate(path, expected):
    check(digest(path) == expected, "calibration hash")
    cal = [
        i
        for i in map(json.loads, path.read_text().splitlines())
        if i["lane"] == "tictactoe" and i["short"]["blocks"] == 2
    ][::2]
    check(len(cal) == 84, "calibration count")
    nf = np.zeros((28, 4))
    flips = nf.copy()
    gain = nf.copy()
    for row in cal:
        ij = keys(row, row["short"])
        nf[ij] += 1
        x, y = [row[tag]["chosen_idx"] for tag in ("short", "long")]
        check(x in row["legal"] and y in row["legal"], "calibration action")
        flips[ij] += x != y
        gain[ij] += q(row["moves"], y) - q(row["moves"], x)
    prob = (flips + 0.5) / (nf + 1)
    utility = prob * (gain / (flips + 2.5))
    scores = [float(np.mean(utility[keys(row, row["short"])])) for row in cal]
    gaps = [gap(row["short"]) for row in cal]
    return prob, utility, tuple(scores), tuple(gaps)


@cache
def dp(n, c, rank):
    # E[max(B,A+S)] = B + E[(S-(B-A))_+].
    v = np.zeros(1)
    table = {}
    for k in range(1, n + 1):
        t = n - k + 1
        if rank:
            vals, z = np.unique(c, return_counts=True)
            x = np.cumsum(z)[:-1] / len(c)
            r = np.arange(1, t + 1)[:, None]
            values = vals[-1] - betainc(r, t + 1 - r, x[None, :]) @ np.diff(vals)
        else:
            values = np.array(c)
        table[k] = (np.diff(v), values)
        v = np.r_[
            0,
            v[1:] + np.maximum(values[None, :] - np.diff(v)[:, None], 0).mean(1),
            v[-1] + np.mean(c),
        ]
    return table


def load_file(directory, meta, lane):
    path = directory / (lane + ".jsonl")
    check(digest(path) == meta["lanes"][lane]["raw"], "raw digest")
    return list(map(json.loads, path.read_text().splitlines()))


def work(z, r):
    w = z["work"]
    check(
        w["uniform_rows"] == 0
        and w["real_rows"] == sum(w["requests"])
        and 0 < w["real_rows"] <= w["slots"],
        "meter",
    )
    check(
        sum(a[0] for a in w["graphs"]) == w["real_rows"]
        and sum(a[1] for a in w["graphs"]) == w["slots"],
        "graphs",
    )
    p = dict(z["visit_probs"])
    check(
        len(p) == len(z["visit_probs"])
        and set(p) <= set(r["legal"])
        and z["chosen_idx"] in r["legal"]
        and min(p.values()) >= 0
        and abs(sum(p.values()) - 1) < 1e-6,
        "legality",
    )
    check(z["gpu_blocks"] == len(w["requests"]), "GPU requests")
    return Counter(
        calls=len(w["requests"]),
        slots=w["slots"],
        real=w["real_rows"],
        sims=z["sims_total"],
        requests=1,
    )


def loss(row, z):
    table = dict(zip(row["legal"], row["values"], strict=True))
    check(
        len(table) == len(row["legal"]) and set(table.values()) <= {-1, 0, 1}, "oracle"
    )
    return max(table.values()) - table[z["chosen_idx"]]


def replay(mode, records, indices, raw, cal, discrepancy):
    n = len(indices)
    prob, utility, C, H = cal
    policy = dp(n, H if mode == "gap" else C, mode == "rank")
    h = np.ones(28) / 28
    delay = []
    age = 0
    seq = []
    tie = np.random.default_rng(410005).permutation(n)
    b = n // 2
    purchased = []
    for i, j in enumerate(indices):
        row = records[j]
        r = raw[j]
        ij = keys(r, row["short"])
        while delay and delay[0][0] <= i:
            _, like = delay.pop(0)
            h *= like
            age += 1
            h = h / h.sum()
            if mode != "likelihood":
                h = (h * age + 1 / 28) / (age + 1)
        val = (
            gap(row["short"])
            if mode == "gap"
            else 0.0
            if mode == "alternate"
            else float(h @ utility[ij])
        )
        ticket = row["ticket"]
        check(
            ticket["observed"] == age and ticket["b"] == b and ticket["i"] == i,
            "receipt order",
        )

        def verify(k, v):
            err = abs(ticket[k] - v)
            check(err <= 1e-11, k)
            discrepancy[k] = max(discrepancy.get(k, 0.0), float(err))

        verify("raw", val)
        rank = 1 + sum(k < (val, tie[i]) for k in seq)
        seq.append((val, tie[i]))
        check(ticket["rank"] == rank, "rank")
        cut, ordered = policy[n - i]
        score = ordered[rank - 1] if mode == "rank" else val
        verify("score", score)
        if 0 < b < n - i:
            c = 0.0 if mode == "alternate" else cut[b - 1]
            verify("cutoff", c)
            buy = bool(score > c or (score == c and 2 * b >= n - i))
        else:
            check(ticket["cutoff"] is None, "forced")
            buy = b == n - i
        check(buy == ticket["buy"], "decision")
        if buy and mode in ("reopen", "rank", "likelihood"):
            like = (
                prob[ij]
                if row["short"]["chosen_idx"] != row["actual"]["chosen_idx"]
                else 1 - prob[ij]
            )
            delay.append((i - i % 2 + 4, like))
        b -= buy
        purchased.append(buy)
    check(b == 0 and sum(purchased) == n // 2, "quota")
    return purchased


def audit(inputs, cases, cal):
    totals = {tag: Counter() for tag in ("short", "long", *MODES)}
    lanes = {}
    errors = {}
    selected = {}
    for idx, lane in enumerate(LANES):
        raw = cases[lane]
        tables = {tag: {} for tag in totals}
        for folder, meta in inputs:
            rows = load_file(folder, meta, lane)
            for row in rows:
                tag = row["kind"]
                check(row["lane"] == lane and row["i"] not in tables[tag], "duplicate")
                tables[tag][row["i"]] = row
        check(list(tables["short"]) == list(range(len(raw))), "unobserved prefix")
        ix = []
        for i, x in tables["short"].items():
            z = x["actual"]
            totals["short"].update(work(z, raw[i]))
            if (z["blocks"], z["sims_total"]) == (2, 32):
                ix.append(i)
        n = len(ix) // 2 * 2
        check(
            n > 0 and all(meta["lanes"][lane]["n"] == n for _, meta in inputs),
            "horizon",
        )
        ix = ix[:n]
        selected[lane] = ix
        check(all(list(tables[k]) == ix for k in ("long", *MODES)), "root alignment")
        regrets = {}
        for k in ("short", "long"):
            regrets[k] = [loss(raw[i], tables[k][i]["actual"]) for i in ix]
        for i in ix:
            z = tables["long"][i]["actual"]
            totals["long"].update(work(z, raw[i]))
            check((z["blocks"], z["sims_total"]) == (10, 160), "suffix")
            check(
                z["work"] == tables["short"][i]["actual"]["work"],
                "nonzero marginal GPU work",
            )
        gain = [a - b for a, b in zip(regrets["short"], regrets["long"], strict=True)]
        oracle = sum(regrets["short"]) - sum(sorted(gain, reverse=True)[: n // 2])
        costs = {}
        for mode in MODES:
            records = tables[mode]
            flags = replay(mode, records, ix, raw, cal, errors)
            cost = 0
            for i, flag in zip(ix, flags, strict=True):
                row = records[i]
                pre = tables["short"][i]["actual"]
                check(
                    row["short"]["seed"] == 4101000 + 1000 * idx + i
                    and all(
                        v == row["short"][k]
                        for k, v in pre.items()
                        if k not in ("work", "rtt_ns")
                    ),
                    "prefix mismatch",
                )
                end = tables["long" if flag else "short"][i]["actual"]
                z = row["actual"]
                check(
                    {k: v for k, v in z.items() if k != "rtt_ns"}
                    == {k: v for k, v in end.items() if k != "rtt_ns"},
                    "actual mismatch",
                )
                cost += loss(raw[i], z)
                totals[mode].update(work(z, raw[i]))
            check(
                cost
                == sum(regrets["short"])
                - sum(g for g, bought in zip(gain, flags, strict=True) if bought),
                "payoff",
            )
            costs[mode] = cost
        lanes[lane] = dict(
            all_roots=len(raw),
            n=n,
            bought=n // 2,
            oracle=oracle,
            short=sum(regrets["short"]),
            long=sum(regrets["long"]),
            improved=sum(g > 0 for g in gain),
            harmed=sum(g < 0 for g in gain),
            regret=costs,
        )
    check(all(totals[m] == totals["alternate"] for m in MODES), "unequal work")
    aggregate = {}
    for mode in MODES:
        cost = {k: lane_data["regret"][mode] for k, lane_data in lanes.items()}
        macro = (
            sum(
                (0.5 if k.startswith("othello") else 1) * v / lanes[k]["n"]
                for k, v in cost.items()
            )
            / 4
        )
        aggregate[mode] = dict(regret=sum(cost.values()), macro=macro)
    return dict(
        work=totals,
        lanes=lanes,
        totals=aggregate,
        max_absolute_error=errors,
        oracle=sum(s["oracle"] for s in lanes.values()),
    ), selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--run",
        type=Path,
        default=Path.home() / "quantum/research/quartz_v13_dev_run_20261230",
    )
    args = parser.parse_args()
    root = args.run / "jan01"
    dirs = []
    for name, expected in MANIFESTS.items():
        p = root / name / "manifest.json"
        check(digest(p) == expected, "manifest")
        meta = json.loads(p.read_text())
        check(
            not meta["eligible_for_release"] and not meta["eligible_for_confirmation"],
            "scope",
        )
        if dirs:
            check(meta["primary"] == next(iter(MANIFESTS.values())), "primary")
            check(
                meta["extra"] == digest(Path(__file__).with_name("jan_replica.py")),
                "replica",
            )
            check(
                all(
                    meta[k] == dirs[0][1][k]
                    for k in (
                        "base",
                        "binary",
                        "calibration",
                        "panel",
                        "policy",
                        "source",
                    )
                ),
                "assembly",
            )
        dirs.append((p.parent, meta))
    base = dirs[0][1]
    check(
        digest(Path(__file__).with_name("jan_rank.py")) == base["policy"]
        and digest(Path(__file__).with_name("jan_tree.py")) == base["source"],
        "source",
    )
    check(
        base["checkpoint"] == dirs[1][1]["checkpoint"] != dirs[2][1]["checkpoint"],
        "evaluators",
    )
    panel = root / "panel/six/panel.jsonl"
    check(digest(panel) == base["panel"], "panel")
    cases = {k: [] for k in LANES}
    for row in map(json.loads, panel.read_text().splitlines()):
        cases[row["lane"]].append(row)
    cal = calibrate(
        args.run / "fusion/bridge/tmpxjpzkr0b/raw.jsonl", base["calibration"]
    )
    a, ix = audit(dirs[:2], cases, cal)
    b, other = audit(dirs[2:], cases, cal)
    check(ix == other, "common support")
    output = dict(
        scope="development_only",
        eligible_for_release=False,
        eligible_for_confirmation=False,
        source=digest(Path(__file__)),
        manifests=MANIFESTS,
        panel=base["panel"],
        calibration=base["calibration"],
        equal_evaluator_support=True,
        zero_extra_suffix_gpu_work=True,
        results={"Gen2-174": a, "Combo171": b},
    )
    with args.output.open("x") as f:
        f.write(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for model, z in output["results"].items():
        print(model, z["totals"], z["max_absolute_error"], z["work"]["rank"])


if __name__ == "__main__":
    main()
