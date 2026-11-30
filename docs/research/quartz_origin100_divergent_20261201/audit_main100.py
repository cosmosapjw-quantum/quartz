"""Origin100 locked main arena: independent replay and paired family analysis.

The estimands, arms, clustering and posterior are fixed in MAIN_ANALYSIS_PLAN100.md.
No engine calls, refitting, weight changes or arm selection occur in this program.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import gzip
import hashlib
import inspect
import json
import math
import os
import sys
import time

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", QUARTZ_NO_COMPILE="1")
import numpy as np

BB_REPS = 5000
BB_SEEDS = {"NN": 2026120110011, "RAPFI": 2026120110012}
BASE = {"NN": "B32", "RAPFI": "B128"}
PRICES = {"NN": .01, "RAPFI": .002}
FIELDS = ("Y", "score", "own_calls", "own_moves", "cpu_ms", "wall_ms", "net")
STAGES = (0, 1, 2, 4)
NEW_ARMS = ("PAID_PRIOR", "PC_ADD", "PC_JOINT")
CONTRACT_SHA = "483e5e842e274343b9f350db9ded6d2456c2542a98eab2cb6b51ee1942e7681a"


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def close(a, b, tol=1e-11):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def same_nested(a, b):
    """Integer/key identity; numerical trace values allow 1e-11 arithmetic tolerance."""
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(same_nested(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same_nested(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return isinstance(b, (int, float)) and close(a, b)
    return a == b


def play_one(board, history, move, n, k):
    """Independent coordinate line oracle; freestyle runs of length >= k win."""
    require(type(move) is int and 0 <= move < n*n and board[move] == 0, ("illegal move", move, history))
    side = 1 - 2*(len(history) % 2)
    board[move] = side
    history.append(move)
    y, x = divmod(move, n)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        run = 1
        for sign in (-1, 1):
            yy, xx = y + sign*dy, x + sign*dx
            while 0 <= yy < n and 0 <= xx < n and board[n*yy+xx] == side:
                run += 1
                yy += sign*dy
                xx += sign*dx
        if run >= k:
            return side
    return 0 if len(history) == n*n else None


def replay(history, n, k):
    board = [0]*(n*n)
    seen = []
    winner = None
    for move in history:
        require(winner is None, ("continued after terminal", seen))
        winner = play_one(board, seen, move, n, k)
    return board, seen, winner


def cache_audit(receipt, history, ct):
    z = receipt["cache_receipt"]
    seen, hits = set(), []
    for i, item in enumerate(z["keys"]):
        require(len(item) == 4, "cache key arity")
        black, white, side, path = item
        hh = history + path
        require(all(type(m) is int and 0 <= m < 49 for m in hh) and len(set(hh)) == len(hh), "cache path legality")
        require(black == sum(1 << m for m in hh[0::2]) and white == sum(1 << m for m in hh[1::2]), "cache bitboard/path identity")
        require(side == 1 - 2*(len(hh) % 2), "cache side identity")
        key = (black, white, side, tuple(path))
        if key in seen:
            hits.append(i)
        seen.add(key)
    require(len(seen) == receipt["actual_nn"] == receipt["physical_nn"] == z["physical"], "NN physical cache accounting")
    require(len(z["keys"]) == z["logical"] == z["physical"] + z["hits"], "NN logical cache accounting")
    require(hits == z["hit_indices"] and len(hits) == z["hits"], "cache hit ledger")
    ct["nn_cache_keys"] += z["logical"]
    ct["nn_cache_hits"] += z["hits"]


def prefix_audit(receipt, history, ct):
    prefix = receipt.get("prefix87")
    if prefix is None:
        return []
    snapshots = prefix["trace"]
    if receipt.get("compact90"):
        # Compact receipts intentionally omit snapshots for native decisions.
        dd = receipt["geom89"]["decisions"]
        require([d["k"] for d in dd] == list(STAGES[:len(dd)]), "compact stage schedule")
        require(dd and all(d["go"] for d in dd[:-1]) and not dd[-1]["go"], "compact stop")
        require(receipt["move"] == dd[-1]["move"] == prefix["chosen"], "compact chosen")
        require(receipt["cap"] == receipt["visits"] == dd[-1]["k"] == len(prefix["paths"]), "compact visit accounting")
        require([s["k"] for s in snapshots] == [d["k"] for d in dd if not d["native"]], "compact fallback snapshots")
        for s in snapshots:
            d = next(d for d in dd if d["k"] == s["k"])
            require(s["history"] == history and d["move"] in s["safe"], "compact fallback safe")
        ct["nn_compact_receipts"] += 1
        ct["nn_compact_native_decisions"] += sum(d["native"] for d in dd)
        return snapshots
    require(snapshots and [s["k"] for s in snapshots] == list(STAGES[:len(snapshots)]), "prefix stage schedule")
    require(receipt["cap"] == receipt["visits"] == snapshots[-1]["k"], "prefix final visits")
    require(receipt["move"] == prefix["chosen"] and receipt["move"] in snapshots[-1]["safe"], "prefix safe move")
    require(receipt["actual_nn"] == snapshots[-1]["physical"], "prefix physical count")
    first = snapshots[0]
    require(first["physical"] == first["logical"] == 1, "initial root evaluation")
    require(all(e[1] == 0 and e[2] == 0 for e in first["edges"]), "initial n=0")
    for s in snapshots:
        require(s["history"] == history and s["safe"] == first["safe"] and s["bounds"] == first["bounds"] and s["geometry"] == first["geometry"], "paid root invariants")
        require(s["incumbent"] in s["safe"], "prefix safe incumbent")
        bounds = {a: (lo, hi) for a, lo, hi in s["bounds"]}
        require(len(s["safe"]) == len(set(s["safe"])) and all(a not in history and bounds[a][1] > -1 for a in s["safe"]), "safe mask/bounds")
        k = s["k"]
        require(len(s["steps"]) == len(s["paths"]) == k, "prefix steps")
        require(s["steps"] == snapshots[-1]["steps"][:k] and s["paths"] == snapshots[-1]["paths"][:k], "prefix filtration")
        n, w = Counter(), defaultdict(float)
        terminal = 0
        for step, path in zip(s["steps"], s["paths"]):
            require(path and step[0] == path[0] and path[0] in s["safe"], "prefix root edge")
            _, _, outcome = replay(history+path, 7, 4)
            require(bool(step[2]) == (outcome is not None), "prefix terminal flag")
            require(math.isfinite(step[1]) and -1-1e-11 <= step[1] <= 1+1e-11, "bounded backup")
            n[step[0]] += 1
            w[step[0]] += step[1]
            terminal += bool(step[2])
        require(s["logical"] == 1+k-terminal, "prefix logical count")
        if k:
            require(s["physical"] == s["steps"][-1][4] and s["logical"] == s["steps"][-1][3], "prefix step cost")
        initial_edges = {e[0]: e for e in first["edges"]}
        for e in s["edges"]:
            require(e[1] == n[e[0]] and close(e[2], w[e[0]]) and e[3] == initial_edges[e[0]][3], "edge reconstruction")
    allocation = receipt.get("allocation65")
    if allocation:
        require(allocation["steps"] == snapshots[-1]["steps"] and allocation["edges"] == snapshots[-1]["edges"], "allocation final state")
    ct["nn_full_prefix_receipts"] += 1
    ct["nn_full_prefix_snapshots"] += len(snapshots)
    return snapshots


class Auditor:
    def __init__(self, models, ctx, old, neural, resident, verifier):
        self.models, self.ctx, self.old = models, ctx, old
        self.neural, self.resident, self.verifier = neural, resident, verifier
        self.ct = Counter()
        self.nn_diag = defaultdict(Counter)
        self.rap_diag = defaultdict(Counter)

    def nn(self, row, seed):
        r = row["receipt"]
        require(row["calls"] == r["actual_nn"] == r["physical_nn"], "NN row call receipt")
        require(row["move"] == r.get("played", r["move"]), "NN row move receipt")
        require(row["visits"] == r["visits"] <= row["cap"] == r["cap"] and row["calls"] <= row["visits"]+1, "NN cap accounting")
        cache_audit(r, row["history"], self.ct)
        ss = prefix_audit(r, row["history"], self.ct)
        arm = row["arm"]
        z = self.nn_diag[arm]
        z["moves"] += 1
        z["calls"] += row["calls"]
        if arm in self.models:
            ctrl = self.neural.Controller(self.models[arm], seed, self.ctx, self.old.base_decision)
            if ss:
                decisions = [ctrl(s) for s in ss]
                require(all(v[0] for v in decisions[:-1]) and not decisions[-1][0], "controller stopping schedule")
                require(decisions[-1][1] == row["move"] and same_nested(ctrl.trace, row["trace"]), "frozen controller replay")
                require(all(t["extra_calls"] == 0 and t["move"] in s["safe"] for t, s in zip(ctrl.trace, ss)), "controller zero extra/safe")
                for s, t in zip(ss, ctrl.trace):
                    go, base = self.old.base_decision(s, seed, self.ctx)
                    require(bool(go) == t["go"] and int(base) == t["base"], "same baseline continuation")
                z["active_readouts"] += 1
                z["changed_from_same_state_GEOM"] += int(ctrl.trace[-1]["move"] != ctrl.trace[-1]["base"])
                z["stage_"+str(ss[-1]["k"])] += 1
                z["paid_alternative_root"] += int(sum(e[1] > 0 for e in ss[-1]["edges"]) > 1)
                self.ct["nn_replayed_controller_roots"] += 1
            else:
                require(not row["trace"] and not ctrl.trace and row["calls"] == 0 and r["kind"] in ("CERTIFICATE", "PARTIAL47"), "controller proof bypass")
                z["proof_bypass"] += 1
        elif arm == "SAFE_PRIOR0" and ss:
            from options95 import prior
            require(len(ss) == 1 and ss[0]["k"] == 0 and row["move"] == int(prior(ss[0])), "SAFE_PRIOR0 selector")
        if r.get("geom89"):
            require(r["geom89"]["seed"] == seed, "NN checkpoint context identity")
        self.ct["nn_receipts"] += 1

    def rap(self, row, job):
        a, q, arm = row["receipt"], row["request"], row["arm"]
        h = row["history"]
        require(q["history"] == h and q["seed"] == self.old.rf.e.seed(job, len(h)), "Rapfi request context/seed")
        require(q["horizons"] is None and q["trace"] is False, "Rapfi request mode")
        require(row["move"] == a["best"] and row["visits"] == a["visits"] and row["side"] == a["player"], "Rapfi receipt output")
        require(row["calls"] == a.get("physical_nn", a["NN_calls"]), "Rapfi physical calls")
        require(row["visits"] <= a["cap"] and a["NN_calls"] <= a["cap"], "Rapfi baseline budget")
        diag = self.rap_diag[arm]
        diag["moves"] += 1
        diag["base_calls"] += a["NN_calls"]
        diag["physical_calls"] += row["calls"]
        if arm == "B128":
            require(q["cmd"] == "research_rapfi_k36" and q["cap"] == 128 and q["lock"] is False, "B128 request")
            require(not any(k in q for k in ("resident100", "target99", "probe94")), "baseline lacks controller")
            self.old.safe.verify(a, q)
        else:
            require(q["cmd"] == "research_rapfi_k48" and q["cap"] == 64 and q["lock"] and q["budget88"], "Rapfi Q64 root request")
            if arm in ("D50", "D100"):
                expected = dict(delta=.5 if arm == "D50" else 1., guard=True, audit=False, mask=15)
                require(q.get("resident100") == expected and "target99" not in q, "resident100 request")
                self.verifier.verify_rap(a, q)
                z = a.get("resident100")
                if z:
                    root = a["result"]
                    inc = z["incumbent"]
                    bd = {v[0]: v[1:] for v in a["partial"]["bounds"]}
                    ps = dict(root["candidates"])
                    ns = {e["move"]: e["n"] for e in root["edges"]}
                    pool = [m for m in ps if m != inc and bd[m][1] > -1 and bd[m][1] > bd[inc][0]]
                    rival = max(pool, key=lambda m: (ns.get(m, 0), ps[m], -m)) if pool else None
                    reach = self.old.rf.e.reach(root)
                    cell = int(root["candidates"][0][0] != inc) + 2*int(reach is not None and reach <= 8)
                    require(z["rival"] == rival and z["cell"] == cell and z["mask"] == 15 and z["played"] == row["move"], "native100 target selection")
                    require(bool(z.get("inactive", False)) == (rival is None), "native100 activation")
                self.native_diag(diag, z, a)
            elif arm in ("GUARD99", "BROAD4"):
                require(q.get("target99") == [3 if arm == "GUARD99" else 4, 15] and "resident100" not in q, "resident99 request")
                self.resident.verify_rap(a, q)
                self.native_diag(diag, a.get("resident99"), a)
            else:
                require(arm == "Q64" and not any(k in q for k in ("resident100", "target99", "probe94")), "Q64 request")
                self.old.safe.verify(a, q)
        self.ct["rapfi_receipts"] += 1

    @staticmethod
    def native_diag(diag, z, a):
        if z is None:
            diag["proof_bypass"] += 1
        elif z.get("inactive"):
            diag["inactive"] += 1
        else:
            diag["active"] += 1
            diag["skipped"] += bool(z["skipped"])
            diag["purchased"] += not z["skipped"]
            diag["extra_calls"] += z["extra"]
            diag["extra_visits"] += 0 if z["skipped"] else 4
            diag["changed_from_incumbent"] += z["played"] != z["incumbent"]
            diag["cell_"+str(z["cell"])] += 1
            require(a["physical_nn"] == a["NN_calls"]+z["extra"], "resident extra call ledger")

    def game(self, g, lane):
        n, k = (7, 4) if lane == "NN" else (15, 5)
        board, h, winner = replay(g["job"]["opening"], n, k)
        require(winner is None and g["color"] in (-1, 1), "nonterminal opening/colour")
        for r in g["rows"]:
            require(winner is None and r["history"] == h and r["receipt"]["history"] == h, "game history prefix")
            side = 1 - 2*(len(h) % 2)
            require(r["side"] == side and r["arm"] == (g["arm"] if side == g["color"] else BASE[lane]), "same evaluator/side role")
            for name in ("calls", "visits", "cpu_ns", "wall_ns"):
                require(type(r[name]) is int and r[name] >= 0, ("nonnegative counter", name))
            if lane == "NN":
                self.nn(r, g["seed"])
            else:
                self.rap(r, g["job"])
            winner = play_one(board, h, r["move"], n, k)
            self.ct["moves"] += 1
            self.ct["calls"] += r["calls"]
        require(winner is not None and winner == g["winner"] and h == g["history"], "terminal game replay")
        self.ct["games"] += 1


def measure(g, color, price):
    rows = [r for r in g["rows"] if r["side"] == color]
    y = g["winner"]*color
    calls = sum(r["calls"] for r in rows)
    return dict(Y=y, score=(y+1)/2, own_calls=calls, own_moves=len(rows),
                cpu_ms=sum(r["cpu_ns"] for r in rows)/1e6,
                wall_ms=sum(r["wall_ns"] for r in rows)/1e6, net=y-price*calls)


def means(rows):
    require(bool(rows), "empty summaries")
    return {f: math.fsum(r[f] for r in rows)/len(rows) for f in FIELDS}


def posterior(samples, empirical_mean):
    q = np.quantile(samples, [.025, .975])
    return dict(mean=float(empirical_mean), posterior_mean=float(np.mean(samples)),
                q025=float(q[0]), q975=float(q[1]), lower95=float(q[0]),
                probability_positive=float(np.mean(samples > 0)),
                probability_negative=float(np.mean(samples < 0)),
                interpretation="empirical-support Bayesian bootstrap; not a frequentist guarantee")


def arm_summary(families, seats, draws, physical_games):
    a = np.asarray([[r[k] for k in FIELDS] for r in families], float)
    q = means(families)
    samples = draws @ a
    ps = {k: posterior(samples[:, i], q[k]) for i, k in enumerate(FIELDS)}
    ratios = (("calls_per_move", "own_calls"), ("cpu_ms_per_move", "cpu_ms"), ("wall_ms_per_move", "wall_ms"))
    for name, numerator in ratios:
        ni, di = FIELDS.index(numerator), FIELDS.index("own_moves")
        require(np.all(samples[:, di] > 0) and q["own_moves"] > 0, "nonzero own moves")
        q[name] = q[numerator]/q["own_moves"]
        ps[name] = posterior(samples[:, ni]/samples[:, di], q[name])
    q.update(calls_per_game=q["own_calls"], own_moves_per_game=q["own_moves"],
             cpu_ms_per_game=q["cpu_ms"], wall_ms_per_game=q["wall_ms"],
             physical_games=physical_games, logical_seats=len(seats), families=len(families),
             W=sum(r["Y"] == 1 for r in seats), D=sum(r["Y"] == 0 for r in seats), L=sum(r["Y"] == -1 for r in seats),
             own_calls_total=sum(r["own_calls"] for r in seats), own_moves_total=sum(r["own_moves"] for r in seats))
    return dict(summary=q, posterior=ps, per_family=families)


def contrast(a, b, draws, name_a, name_b):
    require(len(a) == len(b), "paired family count")
    rows = []
    for x, y in zip(a, b):
        require((x["job_id"], x["family"]) == (y["job_id"], y["family"]), "paired family identity")
        rows.append(dict(family=x["family"], job_id=x["job_id"], **{"delta_"+k: x[k]-y[k] for k in FIELDS}))
    post = {}
    for field in FIELDS:
        key = "delta_"+field
        v = np.asarray([r[key] for r in rows], float)
        post[key] = posterior(draws @ v, float(v.mean()))
    return dict(arm_A=name_a, arm_B=name_b, direction="A minus B", families=len(rows), per_family=rows, posterior=post)


def lane_analysis(lane, idx, plan, freeze, only_seed=None):
    jobs = plan["nn" if lane == "NN" else "rapfi"]
    seeds = [only_seed] if only_seed is not None else sorted(map(int, plan["models"])) if lane == "NN" else [0]
    base = BASE[lane]
    arms = [base]+freeze["nn_arms" if lane == "NN" else "rapfi_arms"]
    require(len(jobs) == 12, "exact twelve opening clusters")
    draws = np.random.default_rng(BB_SEEDS[lane]).dirichlet(np.ones(len(jobs)), size=BB_REPS)
    all_families, all_seats = {}, {}
    for arm in arms:
        families, allrows = [], []
        for job in jobs:
            seed_rows = []
            for seed in seeds:
                rr = [measure(idx[(job["id"], seed, arm, 1 if arm == base else c)], c, PRICES[lane]) for c in (-1, 1)]
                seed_rows.append(dict(seed=seed, **means(rr)))
                allrows.extend(rr)
            families.append(dict(job_id=job["id"], family=job["family"], checkpoints=len(seeds),
                                 logical_seats=2*len(seeds), per_checkpoint=seed_rows, **means(seed_rows)))
        all_families[arm] = families
        all_seats[arm] = allrows
    for arm in arms:
        for i, row in enumerate(all_families[arm]):
            refs = [("baseline", base)] + ([("GEOM", "COMPACT_GEOM")] if lane == "NN" else [])
            for suffix, ref in refs:
                for field in FIELDS:
                    row["delta_"+field+"_vs_"+suffix] = row[field]-all_families[ref][i][field]
    out = dict(cluster_unit="opening family; checkpoints and colours averaged within family", families=12,
               checkpoints=seeds, price=PRICES[lane], baseline=base,
               posterior_method=dict(name="Bayesian bootstrap", draws=BB_REPS, seed=BB_SEEDS[lane],
                                     weights="Dirichlet(1,...,1), shared by all arms/contrasts", independent_clusters=12,
                                     certification=False), arms={}, contrasts={})
    for arm in arms:
        physical = len(jobs)*len(seeds)*(1 if arm == base else 2)
        out["arms"][arm] = arm_summary(all_families[arm], all_seats[arm], draws, physical)
    for i, a in enumerate(arms):
        for b in arms[:i]:
            out["contrasts"][a+"__minus__"+b] = contrast(all_families[a], all_families[b], draws, a, b)
    return out


def paired_parity(idx, jobs):
    checks = Counter()
    for job in jobs:
        for color in (-1, 1):
            a = idx[(job["id"], 0, "D100", color)]
            b = idx[(job["id"], 0, "GUARD99", color)]
            require(a["history"] == b["history"] and a["winner"] == b["winner"], "D100/GUARD99 terminal identity")
            require(len(a["rows"]) == len(b["rows"]), "D100/GUARD99 root count")
            for x, y in zip(a["rows"], b["rows"]):
                require(all(x[k] == y[k] for k in ("history", "side", "move", "calls", "visits")), "D100/GUARD99 root identity")
                require(x["request"]["seed"] == y["request"]["seed"], "D100/GUARD99 root seed")
                checks["same_root_receipts"] += 1
                if x["side"] != color:
                    continue
                u, v = x["receipt"].get("resident100"), y["receipt"].get("resident99")
                require((u is None) == (v is None), "resident parity availability")
                if u is None:
                    checks["proof_bypasses"] += 1
                    continue
                for k in ("incumbent", "rival", "played", "cell", "mask", "extra"):
                    require(u[k] == v[k], ("resident parity", k))
                require(bool(u.get("inactive")) == bool(v.get("inactive")), "resident parity inactive")
                if u.get("inactive"):
                    checks["inactive"] += 1
                    continue
                require(x["receipt"]["result"] == y["receipt"]["result"], "resident same pre-readout root")
                for k in ("skipped", "old", "new", "intervals", "bounds", "chosen"):
                    require(same_nested(u[k], v[k]), ("resident parity readout", k))
                require(same_nested(u["values"], v["values"]), "delta1 versus pooled values")
                checks["active_readouts"] += 1
                checks["skipped"] += bool(u["skipped"])
                checks["paid_pair_readouts"] += not u["skipped"]
            checks["terminal_games"] += 1
    return dict(status="implementation-verified", exact_game_history_and_physical_call_parity=True,
                counts=dict(checks), scope="same-path equivalence at delta=1; no independent strength credit")


def dependencies():
    import paths100 as p
    import live95 as old
    import neural100 as neural
    import resident99 as resident
    import verify100 as verifier
    return p, old, neural, resident, verifier


def self_test():
    # Independent win oracle: both diagonal directions, rows, columns, both sizes.
    wins = 0
    for n, k in ((7, 4), (15, 5)):
        targets = [[i for i in range(k)], [n*i for i in range(k)],
                   [(n+1)*i for i in range(k)], [n*i+n-1-i for i in range(k)]]
        for target in targets:
            fillers = [n*(n-1)+2*i for i in range(k-1)]
            h = []
            for i, move in enumerate(target):
                h.append(move)
                if i < k-1:
                    h.append(fillers[i])
            require(replay(h, n, k)[2] == 1, "synthetic line oracle")
            try:
                replay(h+[n*n-2], n, k)
            except AssertionError:
                pass
            else:
                raise AssertionError("terminal continuation not detected")
            wins += 1
    try:
        replay([0, 0], 7, 4)
    except AssertionError:
        pass
    else:
        raise AssertionError("duplicate move not detected")
    g = dict(winner=1, rows=[dict(side=1,calls=3,cpu_ns=2000000,wall_ns=3000000),
                            dict(side=-1,calls=7,cpu_ns=5000000,wall_ns=6000000)])
    a, b = measure(g, 1, .01), measure(g, -1, .01)
    require(means([a,b])["Y"] == 0 and means([a,b])["score"] == .5, "one mirror both seats")
    require(close(means([a,b])["net"], -.05), "signed Y and own cost units")
    fs = [dict(job_id=i, family=str(i), **dict(Y=0.,score=.5,own_calls=2.*i+1,own_moves=float(i+1),cpu_ms=float(i+1),wall_ms=2.*(i+1),net=-.01*(2*i+1))) for i in range(12)]
    w = np.random.default_rng(BB_SEEDS["NN"]).dirichlet(np.ones(12), BB_REPS)
    require(w.shape == (5000, 12) and np.allclose(w.sum(axis=1),1), "family draw matrix")
    zero = contrast(fs, fs, w, "a", "a")
    require(all(v["q025"] == 0 and v["q975"] == 0 for v in zero["posterior"].values()), "paired zero contrast")
    ss = arm_summary(fs, fs, w, 12)["summary"]
    require(close(ss["calls_per_move"], sum(x["own_calls"] for x in fs)/sum(x["own_moves"] for x in fs)), "ratio of sums")
    # Averaging checkpoints before family inference must preserve 12 clusters.
    require(len(fs) == 12 and len(means([a,b])) == len(FIELDS), "cluster/metric dimensions")
    print(json.dumps(dict(status="implementation-verified", synthetic_winning_lines=wins,
                          duplicate_and_postterminal_rejected=True, mirror_units=True,
                          dirichlet_draw_shape=list(w.shape), paired_zero=True, ratio_of_sums=True)), flush=True)


def fixture_test():
    p, old, neural, resident, verifier = dependencies()
    info = read(p.D/"NEURAL_CHECK100.json")
    raw = p.RUN/"NEURAL_CHECK100.jsonl.gz"
    require(sha(raw) == info["raw_sha"], "C06 fixture identity")
    models = read(p.D/"NN_MODELS100.json")
    auditor = Auditor(models, old.nn_setup(), old, neural, resident, verifier)
    contexts = 0
    for line in gzip.open(raw, "rt"):
        g = json.loads(line)
        h = g["job"]["opening"]
        for arm, r, trace in [(a,v["receipt"],v["controller"]) for a,v in g["candidates"].items()] + [("COMPACT_GEOM", g["native_compact"], [])]:
            row = dict(receipt=r, history=h, move=r["move"], calls=r["actual_nn"], visits=r["visits"], cap=r["cap"], arm=arm, trace=trace)
            auditor.nn(row, g["seed"])
        contexts += 1
    require(contexts == 36, "C06 fixture contexts")
    print(json.dumps(dict(status="implementation-verified", source="frozen C06 nonterminal integration receipts only",
                          contexts=contexts, counts=dict(auditor.ct), raw_sha=sha(raw))), flush=True)


def markdown(out):
    lines = ["# Origin100 main arena analysis", "", "Status: implementation-verified. All 528 planned terminal games passed completeness, independent board replay, receipt/call accounting and frozen controller checks.", "",
             "Both lanes use twelve opening-family clusters. NN's three checkpoints and both colours are averaged inside each family. Baseline mirror games are counted once physically and use both seats for colour-balanced cost. Net is signed terminal Y minus the lane's price times own physical calls; displayed score is (Y+1)/2.", "",
             "The 5,000 Dirichlet(1) Bayesian-bootstrap summaries are conditional on these empirical families. The lower endpoint is the 2.5% posterior quantile, not a frequentist guarantee or a non-inferiority certificate.", ""]
    for lane, result in out["lanes"].items():
        lines += ["## "+lane, "", "| Arm | Score | Own calls/game | Own moves/game | Calls/move | CPU ms/game | CPU ms/move | Wall ms/game | Net |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, a in result["arms"].items():
            s = a["summary"]
            lines.append("| "+arm+" | "+" | ".join(f"{s[k]:.6g}" for k in ("score","calls_per_game","own_moves_per_game","calls_per_move","cpu_ms_per_game","cpu_ms_per_move","wall_ms_per_game","net"))+" |")
        lines += ["", "| Paired contrast (A − B) | Δ score | 95% posterior interval | Δ net | 95% posterior interval | P(Δ net > 0) |", "|---|---:|---|---:|---|---:|"]
        for key, c in result["contrasts"].items():
            s,n = c["posterior"]["delta_score"],c["posterior"]["delta_net"]
            lines.append(f"| {c['arm_A']} − {c['arm_B']} | {s['mean']:.6g} | [{s['q025']:.6g}, {s['q975']:.6g}] | {n['mean']:.6g} | [{n['q025']:.6g}, {n['q975']:.6g}] | {n['probability_positive']:.4f} |")
        lines += [""]
    lines += ["## Implementation and resource evidence", "", "Physical totals: `"+json.dumps(out["physical_totals"],sort_keys=True)+"`.", "",
              "D100 versus GUARD99: exact terminal-history and per-root physical-call parity passed in all 24 paired colour/family games. Readout values are compared at floating-point tolerance 1e-11; game/move/call identities are exact. This equivalence is not a second independent strength sample.", "",
              "NN diagnostic readouts: `"+json.dumps(out["diagnostics"]["NN"],sort_keys=True)+"`.", "",
              "Rapfi diagnostic readouts: `"+json.dumps(out["diagnostics"]["RAPFI"],sort_keys=True)+"`.", "",
              "## Limits", ""]
    lines += ["- "+s for s in out["limits"]]
    lines += ["", "The JSON preserves every actual family-level metric and paired difference, plus checkpoint-disaggregated diagnostics. No arm is selected, refitted or promoted by this analysis. Source/evidence identities are in the JSON provenance section.", ""]
    return "\n".join(lines)


def run():
    p, old, neural, resident, verifier = dependencies()
    lockfile = p.D/"ARENA_LOCK100.json"
    require(lockfile.exists(), "ARENA_LOCK100.json absent: prospective evidence access is blocked")
    require(sha(p.D/"MAIN_ANALYSIS_PLAN100.md") == CONTRACT_SHA, "pre-outcome analysis contract identity")
    lock, freeze = read(lockfile), read(p.D/"ARENA_FREEZE100.json")
    require(lock["freeze"] == sha(p.D/"ARENA_FREEZE100.json"), "arena lock/freeze")
    for path, digest in freeze["files"].items():
        require(sha(path) == digest, ("frozen file changed", path))
    plan = read(p.D/"PLAN100.json")
    require(plan["nn_arms"] == ["COMPACT_GEOM","SAFE_PRIOR0","PAID_PRIOR","PC_ADD","PC_JOINT"] and plan["rapfi_arms"] == ["Q64","GUARD99","D50","D100","BROAD4"], "frozen arm order")
    require(freeze["nn_arms"] == plan["nn_arms"] and freeze["rapfi_arms"] == plan["rapfi_arms"], "freeze arms")
    require(plan["price_nn"] == PRICES["NN"] and plan["price_rapfi"] == PRICES["RAPFI"], "utility price")
    require(sorted(map(int,plan["models"])) == [41,101,211], "frozen checkpoints")
    for v in list(plan["models"].values())+plan["rapfi_assets"]:
        require(sha(v["path"]) == v["sha256"], ("evaluator identity", v["path"]))
    require(sha(old.NATIVE) == plan["nn_reference_binary"], "NN runtime identity")
    native = read(p.D/"BINARY_NATIVE100.json")
    rapbin = p.RUN/"mcts_native100"
    require(sha(rapbin) == native["binaries"][str(rapbin)], "Rapfi runtime identity")
    for path,digest in native["sources"].items():
        require(sha(p.ROOT/path) == digest, ("native source identity",path))
    require(str(rapbin) in freeze["files"] and str(old.NATIVE) in freeze["files"], "both exact runtime binaries frozen")
    models = read(p.D/"NN_MODELS100.json")
    fit = read(p.D/"NN_FIT100.json")
    require(sha(p.D/"NN_MODELS100.json") == fit["models_sha"] and sha(p.D/"neural100.py") == fit["module_sha"], "NN fit/runtime identities")
    expected_shards = {("NN",41),("NN",101),("NN",211),("RAPFI",0),("RAPFI",1)}
    require({(f["lane"],f["shard"]) for f in lock["files"]} == expected_shards and len(lock["files"]) == 5, "complete locked shard set")
    # Check all compressed evidence identities before reading any game.
    for f in lock["files"]:
        file = p.RUN/f["file"]
        require(file.suffix == ".gz" and file.resolve().parent == (p.RUN/"evidence").resolve(), "locked evidence path")
        require(read(p.RUN/f"{f['lane']}100_{f['shard']}_DONE.json") == f, "DONE receipt identity")
        require(sha(file) == f["sha256"], ("locked raw sha",f["file"]))
    auditor = Auditor(models, old.nn_setup(), old, neural, resident, verifier)
    indexes = {"NN":{}, "RAPFI":{}}
    totals, lane_totals = Counter(), defaultdict(Counter)
    for f in lock["files"]:
        lane = f["lane"]
        local, families = Counter(), set()
        jobs = {j["id"]:j for j in plan["nn" if lane == "NN" else "rapfi"]}
        for line in gzip.open(p.RUN/f["file"],"rt"):
            g = json.loads(line)
            require(g["job"] == jobs[g["job"]["id"]], "exact registered job identity")
            require((g.get("seed") == f["shard"]) if lane == "NN" else (g["job"]["id"] % 2 == f["shard"]), "shard membership")
            key = (g["job"]["id"],g.get("seed",0),g["arm"],g["color"])
            require(key not in indexes[lane], ("duplicate game",lane,key))
            auditor.game(g,lane)
            indexes[lane][key] = g
            local.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
            families.add(g["job"]["id"])
        local["families"] = len(families)
        require(dict(local) == f["counts"], ("shard counters",f["file"],dict(local),f["counts"]))
        totals.update(local)
        lane_totals[lane].update(local)
        print("MAIN_AUDIT_SHARD",lane,f["shard"],dict(local),flush=True)
    require(dict(totals) == lock["counts"], "locked total counters")
    require(totals["games"] == 528 and lane_totals["NN"]["games"] == 396 and lane_totals["RAPFI"]["games"] == 132, "planned physical games")
    for lane, idx in indexes.items():
        jobs = plan["nn" if lane == "NN" else "rapfi"]
        require(len(jobs) == 12 and len({json.dumps(j["family"],sort_keys=True) for j in jobs}) == 12, "unique twelve families")
        seeds = sorted(map(int,plan["models"])) if lane == "NN" else [0]
        arms = plan["nn_arms" if lane == "NN" else "rapfi_arms"]
        expected = {(j["id"],s,BASE[lane],1) for j in jobs for s in seeds}
        expected.update((j["id"],s,a,c) for j in jobs for s in seeds for a in arms for c in (-1,1))
        require(set(idx) == expected, ("exact planned game set",lane))
    parity = paired_parity(indexes["RAPFI"],plan["rapfi"])
    lanes = {lane:lane_analysis(lane,idx,plan,freeze) for lane,idx in indexes.items()}
    checkpoint = {str(seed):lane_analysis("NN",indexes["NN"],plan,freeze,seed) for seed in (41,101,211)}
    for v in checkpoint.values():
        v["scope"] = "checkpoint disaggregation diagnostic; same twelve opening families; not independent additional samples"
    sources = {}
    for module in (old,neural,resident,verifier,inspect.getmodule(old.base_decision),inspect.getmodule(old.nn_setup),old.safe,old.rf):
        path = str(Path(module.__file__).resolve())
        sources[path] = sha(path)
    # Imported project Python dependencies are recorded for faithful reproduction.
    for module in list(sys.modules.values()):
        path = getattr(module,"__file__",None)
        if path and Path(path).suffix == ".py" and Path(path).resolve().is_relative_to(p.ROOT):
            sources[str(Path(path).resolve())] = sha(path)
    out = dict(schema="quartz_main_analysis100_v1",status="implementation-verified",
               provenance=dict(contract_sha=CONTRACT_SHA,analysis_source_sha=sha(__file__),
                               plan_sha=sha(p.D/"PLAN100.json"),freeze_sha=sha(p.D/"ARENA_FREEZE100.json"),
                               lock_sha=sha(lockfile),evidence=lock["files"],frozen_files=freeze["files"],
                               model_sha=sha(p.D/"NN_MODELS100.json"),source_files=sources,
                               nn_runtime=dict(path=str(old.NATIVE),sha256=sha(old.NATIVE)),
                               rapfi_runtime=dict(path=str(rapbin),sha256=sha(rapbin)),numpy_version=np.__version__),
               physical_totals=dict(totals),physical_lanes={k:dict(v) for k,v in lane_totals.items()},
               audit=dict(auditor.ct),lanes=lanes,checkpoint_diagnostics=checkpoint,
               diagnostics=dict(NN={k:dict(v) for k,v in auditor.nn_diag.items()},RAPFI={k:dict(v) for k,v in auditor.rap_diag.items()}),
               D100_vs_GUARD99_parity=parity,
               limits=["Twelve opening families per lane; all checkpoints/roles clustered within family. No P2/non-inferiority or best-arm promotion claim.",
                       "Bayesian-bootstrap intervals condition on empirical family support and are not calibrated frequentist guarantees or a complete model of population uncertainty.",
                       "All pairwise contrasts are descriptive; no multiplicity-adjusted selection or confirmatory rejection is performed.",
                       "CPU and wall measurements are retained separately and describe these concurrent host runs; arithmetic time outside execution boundaries is excluded or included according to each frozen wrapper.",
                       "Compact GEOM omits native-only safe-mask snapshots; its hash-pinned native decisions and present fallback snapshots are audited, while new NN controllers carry full prefixes and are replayed offline.",
                       "Safe denotes the native proof mask and the registered game's legality; it is not an optimal-play or terminal-value certificate.",
                       "D100/GUARD99 same-path equality is implementation evidence; it does not add independent strength samples.",
                       "No outcome-driven refit, gene mutation, price change, arm selection or MathHarness weight edit is performed by this script."])
    dump(p.D/"MAIN_ANALYSIS100.json",out)
    (p.D/"MAIN_ANALYSIS100.md").write_text(markdown(out))
    print("MAIN_ANALYSIS100_OK",json.dumps(dict(physical=dict(totals),clusters={k:12 for k in lanes},json_sha=sha(p.D/"MAIN_ANALYSIS100.json"),markdown_sha=sha(p.D/"MAIN_ANALYSIS100.md")),sort_keys=True),flush=True)
    for lane, result in lanes.items():
        for arm, item in result["arms"].items():
            s = item["summary"]
            print(lane,arm,"score",s["score"],"net",s["net"],"calls_game",s["calls_per_game"],"CPU_ms_move",s["cpu_ms_per_move"],flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true",help="synthetic replay and paired-statistic checks; no main outcome access")
    ap.add_argument("--fixture-test",action="store_true",help="C06 implementation receipts only; no main outcome access")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.fixture_test:
        fixture_test()
    else:
        run()
