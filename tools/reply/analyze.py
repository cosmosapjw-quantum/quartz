"""Audit paired reply games. Usage: analyze.py MAIN RESULTS > summary.json.

MAIN is the depth experiment's evidence directory. RESULTS contains the new
gate charges and arena logs. Clocks in raw traces use ns. Reported costs use s.
A score is from Risk's perspective, regardless of the starting colour.
Two-element cost and loss arrays are ordered [Risk, opponent]. Prefix
counts include the first failed decision. Absolute costs include training,
one load per fit and the appropriate per-policy calibration charge.
"""
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth"))
from rules import check  # independent scalar game rules

SEEDS = range(291201, 291209)
OPPONENTS = ("Direct", "Fifth", "Sham")
MODES = ("Risk", *OPPONENTS)
SCHEDULE = {(x, y) for m in OPPONENTS for x, y in [("Risk", m), (m, "Risk")]}
GAMES = {"g15": 15, "o8": 8}
CLOCKS = (3500, 7000)
NS = 1_000_000_000
GATES = ("eligible", "screens", "added", "followed", "extra_visits")


def load(folder, name):
    with gzip.open(folder / (name + ".jsonl.gz"), "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def fraction(x, y):
    return x / y if y else None


def ratio(x):
    return fraction(max(x), min(x))


def statistics(seed_twice, primary):
    """Each seed contributes 12 scores in half-point units, including losses."""
    assert len(seed_twice) == 8 and all(0 <= x <= 24 for x in seed_twice)
    centered = [x - 12 for x in seed_twice]
    observed = abs(sum(centered))
    extreme = sum(abs(sum(s*z for s, z in zip(signs, centered))) >= observed
                  for signs in itertools.product((-1, 1), repeat=8))
    # Two-sided t_7. Two primary contrasts share a family error rate of 5%.
    critical = 2.841244248588 if primary else 2.364624251593
    half = critical * stdev(seed_twice) / (24 * math.sqrt(8))
    point = sum(seed_twice) / 192
    return dict(score=point, seed_scores=[x / 24 for x in seed_twice],
                ci=[point-half, point+half], ci_level=.975 if primary else .95,
                sign_p=extreme/256, primary=primary)


def validate_tick(t, mode):
    for k in ("sims", "sumsq", "active", "kept", "frontier", "plies", "deep",
              "maxpath", "prep", "cpu", "wall", "signature", *GATES):
        assert type(t[k]) is int and t[k] >= 0, (mode, k, t[k])
    assert type(t["late"]) is bool
    kept, n, active = t["kept"], t["sims"], t["active"]
    assert 1 <= kept == min(4, t["legal"])
    assert active <= min(n, kept) and bool(active) == bool(n)
    assert n*n <= t["sumsq"]*active and t["sumsq"] <= n*n
    assert t["eligible"] <= t["frontier"] <= n and t["deep"] <= n
    assert t["changed"] is False and t["restored_played"] is False
    assert t["swaps_below"] == 0
    assert t["skipped_below"] + t["added"] >= t["eligible"]
    assert 1 <= t["ties"] <= kept
    if n == active:
        assert t["ties"] == (n or kept)
    assert n+2*t["deep"] <= t["plies"] <= n*t["maxpath"]
    assert t["prep"] <= t["cpu"] and t["wall"] > 0
    assert t["followed"] <= t["added"] <= t["eligible"] <= active
    assert t["screens"] <= t["eligible"]
    assert t["followed"] <= t["extra_visits"] <= n - active
    assert bool(t["followed"]) == bool(t["extra_visits"])
    if mode == "Direct":
        assert t["added"] == t["screens"] == 0
    elif mode == "Fifth":
        assert t["added"] == t["eligible"] and t["screens"] == 0
    else:
        assert t["added"] <= t["screens"]


def measure(ts):
    def total(field):
        return sum(t[field] for t in ts)
    n = total("sims")
    valid = [t for t in ts if t["sims"]]
    wall = sorted(t["wall"] for t in ts)
    counts = {k: total(k) for k in GATES}
    return dict(moves=len(ts), sims=n, late=total("late"), empty=len(ts)-len(valid),
                cpu=total("cpu")/NS, wall=sum(wall)/NS, prep=total("prep")/NS,
                us=mean(wall)/1000, p90=wall[math.ceil(.9*len(wall))-1]/1000,
                visited=total("active")/len(ts), paths=n/len(ts),
                effective=mean(t["sims"]**2/t["sumsq"] for t in valid) if valid else None,
                depth=fraction(total("plies")-n, n), deep=fraction(total("deep"), n),
                screened_rate=fraction(counts["screens"], counts["eligible"]),
                added_rate=fraction(counts["added"], counts["eligible"]),
                followed_rate=fraction(counts["followed"], counts["added"]),
                extra_visit_fraction=fraction(counts["extra_visits"], n), **counts)


def compare(blocks, opponent, train, calibration, primary):
    pair = ("Risk", opponent)
    modes = {a: [] for a in pair}
    prefix = {a: [] for a in pair}
    first_loss = [0, 0]
    scores, terminal, seed_twice = [], [], []
    for block in blocks:
        pts = []
        for r in block:
            if opponent not in (r["plus"], r["minus"]):
                continue
            sign = 1 if r["plus"] == "Risk" else -1
            pts.append(1 + sign*r["scored"])
            terminal.append(1 + sign*r["result"])
            stopped = False
            for t in r["trace"]:
                m = r["plus" if t["player"] == 1 else "minus"]
                modes[m].append(t)
                if not stopped:
                    prefix[m].append(t)
                    if t["late"]:
                        first_loss[pair.index(m)] += 1
                        stopped = True
        assert len(pts) == 12
        scores.extend(pts)
        seed_twice.append(sum(pts))
    stats = statistics(seed_twice, primary)
    cost = {}
    for metric in ("cpu", "wall"):
        load_time = sum(rs[0]["load_" + metric] for rs in blocks) / NS
        common = train[metric] + load_time
        fit = [calibration[metric] if m in ("Risk", "Sham") else 0. for m in pair]
        service = [sum(t[metric] for t in modes[m])/NS for m in pair]
        charged = [sum(t[metric] for t in prefix[m])/NS for m in pair]
        full = [common+f+s for f, s in zip(fit, service)]
        pre = [common+f+s for f, s in zip(fit, charged)]
        average = [x/len(modes[m]) for m, x in zip(pair, service)]
        cost[metric] = dict(train=train[metric], load=load_time, base=common, calibration=fit,
                            service=service, mean=average, full=full, prefix=charged,
                            prefix_full=pre, total_ratio=ratio(full), mean_ratio=ratio(average),
                            service_ratio=ratio(service), prefix_ratio=ratio(pre))
    matched = all(v["total_ratio"] <= 1.05 and v["mean_ratio"] is not None
                  and v["mean_ratio"] <= 1.10 for v in cost.values())
    return dict(**stats, strict_wdl=[scores.count(i) for i in (2, 1, 0)],
                terminal=sum(terminal)/192, terminal_wdl=[terminal.count(i) for i in (2, 1, 0)],
                late_games=sum(first_loss), first_loss=first_loss,
                prefix_moves=[len(prefix[m]) for m in pair], matched=matched,
                cost=cost, modes={m: measure(modes[m]) for m in pair})


def study(main, results):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    fits = load(main, "fits")
    manifest = json.loads((results/"env.json").read_text())
    assert len(manifest["cpu"]) == 1
    assert manifest["fits"] == hashlib.sha256((main/"fits.jsonl.gz").read_bytes()).hexdigest()
    assert {(r["game"], r["seed"]) for r in fits} == set(itertools.product(GAMES, SEEDS))
    assert len(fits) == len({r["model"] for r in fits}) == len({r["data"] for r in fits}) == 16
    assert all(r["steps"] == 600 and r["games"] == 1024 and 0 <= r["parity"] < 2e-5
               and r["clock"] > 0 and r["cpu"] > 0 for r in fits)
    out = dict(games=0, moves=0, passes=0, late_games=0, late_moves=0,
               total_calibration=dict(cpu=0., wall=0.), distinct_openings={}, cells={})
    for g, n in GAMES.items():
        f = sorted((r for r in fits if r["game"] == g), key=lambda r: r["seed"])
        train = dict(cpu=sum(r["cpu"] for r in f), wall=sum(r["clock"] for r in f),
                     rows=sum(r["rows"] for r in f))
        gate = [json.loads((results/f"{g}-{s}-fit.json").read_text()) for s in SEEDS]
        for seed, rec in zip(SEEDS, gate):
            assert rec["seed"] == 3101000 + 1000*(seed-291201)
            assert len(rec["examples"]) == 64
            assert rec["gate"] == json.loads((results/f"{g}-{seed}-gate.json").read_text())
        calibration = {}
        for field in ("cpu", "wall"):
            assert all(type(r[field]) is int and r[field] > 0 for r in gate)
            calibration[field] = sum(r[field] for r in gate)/NS
            out["total_calibration"][field] += calibration[field]
        starts = {}
        for clock in CLOCKS:
            blocks = []
            whole = {m: [] for m in MODES}
            opening = {m: [] for m in MODES}
            for seed in SEEDS:
                rs = load(results, f"{g}-{seed}-{clock}")
                assert len(rs) == 36
                assert len({(r["load_cpu"], r["load_wall"]) for r in rs}) == 1
                assert rs[0]["load_cpu"] >= 0 and rs[0]["load_wall"] >= 0
                blocks.append(rs)
                for i in range(6):
                    batch = [r for r in rs if r["index"] == i]
                    assert len(batch) == 6 and {(r["plus"], r["minus"]) for r in batch} == SCHEDULE
                    for r in batch:
                        assert (r["n"], r["width"], r["fixed"], r["time"], r["seed"]) == (
                            n, 4, 0, clock*1000, 1101000+1000*(seed-291201))
                        start = (tuple(r["opening"]), r["trace"][0]["signature"])
                        assert starts.setdefault((seed, i), start) == start
                        out["passes"] += check(r)
                        opening[r["plus"]].append(r["trace"][0])
                        out["games"] += 1
                        out["moves"] += len(r["trace"])
                        for t in r["trace"]:
                            mode = r["plus" if t["player"] == 1 else "minus"]
                            validate_tick(t, mode)
                            whole[mode].append(t)
            contrasts = {"Risk_"+m: compare(blocks, m, train, calibration,
                                             clock == 7000 and m == "Direct") for m in OPPONENTS}
            out["late_games"] += sum(c["late_games"] for c in contrasts.values())
            out["late_moves"] += sum(t["late"] for ts in whole.values() for t in ts)
            out["cells"][f"{g}_{clock}"] = dict(train=train, calibration=calibration,
                opening={m: measure(ts) for m, ts in opening.items()},
                modes={m: measure(ts) for m, ts in whole.items()}, comparisons=contrasts)
        assert len(starts) == 48
        out["distinct_openings"][g] = len({x[0] for x in starts.values()})
    assert out["games"] == 1152 and out["late_games"] <= out["late_moves"]
    primary = [x for cell in out["cells"].values()
               for x in cell["comparisons"].values() if x["primary"]]
    assert len(primary) == 2
    out["joint_positive"] = all(x["ci"][0] > .5 and x["matched"] for x in primary)
    return out


if __name__ == "__main__":
    print(json.dumps(study(*map(Path, sys.argv[1:])), indent=1, allow_nan=False))
