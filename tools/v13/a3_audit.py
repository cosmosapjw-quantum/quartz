"""CPU replay of the A3CLOCK panel and independent, opening-matched recount."""

from collections import Counter, defaultdict
from contextlib import closing
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

from prototype.gq4 import adapter
from . import a3_clock as c, alpha_play_audit as prior, dev_replay as d
from .dev_replay import digest, fingerprint, require

ARMS = ("OO", "CC", "PR", "TR", "STAT")
CAP = 8_000_000


def score(rows, timely=False):
    family = defaultdict(list)
    for g in rows:
        lo, hi = {"W": (1, 1), "D": (0.5, 0.5), "L": (0, 0), "C": (0, 1)}[g["result"]]
        if timely and g["late"]:
            lo = hi = 0
        family[d.GAMES[g["lane"]]].append((lo, hi))
    return [
        mean(mean(v[i] for v in group) for group in family.values()) for i in (0, 1)
    ]


def ratio(x, y):
    return x / y if y else None


def fixed(pairs):
    ref = []
    opt = []
    sims = logical = rows = 0
    for pair in pairs:
        require(
            set(pair) == {"OO", "ref"} and pair["OO"]["state"] == pair["ref"]["state"],
            "unmatched fixed state",
        )
        action, value, pi, blocks, n, b, first, sizes, graphs = pair["ref"]["state"]
        check_batches(sizes, graphs)
        require(
            0 <= blocks <= 4
            and n >= 0
            and len(sizes) <= b
            and (pi or (first == action and value is None and n == b == blocks == 0)),
            "fixed budget",
        )
        for name, target in (("OO", opt), ("ref", ref)):
            ns = pair[name]["time"]
            require(type(ns) is int and ns > 0, "fixed RTT")
            target.append(ns)
        sims += n
        logical += b
        rows += sum(sizes)
    return dict(
        pairs=len(pairs),
        ref_ms=sum(ref) / 1e6,
        OO_ms=sum(opt) / 1e6,
        reduction=1 - sum(opt) / sum(ref),
        median_saving_us=median((a - b) / 1e3 for a, b in zip(ref, opt)),
        faster=sum(a > b for a, b in zip(ref, opt)),
        sims_per_arm=sims,
        logical_per_arm=logical,
        rows_per_arm=rows,
    )


def fixed_replay(k, ops, pairs, enc, gate):
    for index, pair in enumerate(pairs):
        j = index if index < 12 else 23 - index
        op = ops[j % 3]
        legal = enc.read(k, op["indices"])["legal"]
        action, _, pi, _, _, _, first, _, _ = pair["ref"]["state"]
        require(type(action) is int and action in legal, "fixed action")
        if k in adapter.GAMES:
            result = gate.choose(k, op["moves"], lambda: (first, pi), veto=True)
            require(
                result.first == first
                and result.action == action
                and result.skipped == (not pi),
                "fixed gate",
            )
        else:
            require(first is None, "fixed unsupported gate")
        if pi:
            adapter.ranking(action if first is None else first, legal, pi)


def check_batches(sizes, graphs):
    require(
        all(type(n) is int and 1 <= n <= 48 for n in sizes)
        and graphs == [[n, next(t for t in (1, 12, 48) if t >= n)] for n in sizes],
        "graph tiers",
    )


def work(row):
    q, w = row["response"], row["work"]
    sizes, graphs = w["requests"], w["graphs"]
    check_batches(sizes, graphs)
    n = len(sizes)
    e, b, dropped = row["expired"], q["gpu_blocks"], q["late_dropped"]
    require(
        all(
            type(x) is int and x >= 0
            for x in (
                e,
                b,
                dropped,
                q["sims_total"],
                q["blocks"],
                q["optional_skipped"],
            )
        )
        and e <= dropped
        and n + e <= b + dropped
        and q["iters"] == q["sims_total"]
        and w["variant"] == "native"
        and w["uniform_rows"] == 0
        and w["offered"] == w["real_rows"] == sum(sizes)
        and w["slots"] == sum(cap for _, cap in graphs),
        "paid work",
    )
    # An optional failure can occur before dispatch. No exact cache attribution
    # from an uninstrumented response if any optional work was dropped.
    return dict(
        calls=n,
        logical_blocks=b,
        rows=sum(sizes),
        slots=w["slots"],
        expired=e,
        dropped=dropped,
        cache_min=max(0, b - n),
        cache_max=min(b, b + dropped - e - n),
        skipped=q["optional_skipped"],
        sims=q["sims_total"],
        blocks=q["blocks"],
        internal_late=int(q["request_deadline_miss"]),
    )


def step(row, k, history, state, arm, seat, rank, weights, obs, gate):
    mode = "veto" if k in adapter.GAMES else "raw"
    actor = arm if state["player"] == seat else "ref"
    seed = 7600000 + 10000 * list(d.GAMES).index(k) + 1000 * rank + len(history)
    req = d.request(k, history, d.A, seed, True, "wall")
    if mode == "veto":
        req.update(gq4=mode)
    require(
        not state["finished"]
        and row["ply"] == len(history)
        and row["actor"] == actor
        and row["seed"] == seed
        and row["player"] == state["player"]
        and row["gate"] == mode
        and row["request"] == fingerprint(req),
        "request identity",
    )
    q = row["response"]
    require(
        q["controller_mode"] == d.A
        and q["clock"] == "wall"
        and q["budget_scope"] == "request"
        and q["budget_us"] == 8000
        and q["budget_reserve_us"] == 1250
        and 0 <= q["search_budget_us"] <= 8000
        and q["request_deadline_miss"] is (q["request_wall_ms"] > 8),
        "budget",
    )
    require(
        q["evaluator_loaded"] is True
        and q["evaluator_kind"] == "gpu_socket_batched"
        and q["evaluator_sha256"] == weights[actor]
        and q["weights_digest"] == int(weights[actor][:16], 16)
        and (q["observer_kind"], q["observer_sha256"])
        == (("stat", None) if actor == "STAT" else ("plastic_ctm", obs)),
        "network or feedback",
    )
    key = q["chosen_idx"]
    require(type(key) is int and key in state["legal"], "illegal")
    extra = prior.ruling(gate, k, history, q, mode)
    first = q.get("gq4", {}).get("first", key)
    if not extra.get("bypass"):
        adapter.ranking(first, state["legal"], q["visit_probs"])
        require(math.isfinite(q["root_value"]), "value")
    counts = work(row)
    counts.update(extra)
    t = prior.elapsed(row)
    return dict(
        actor=actor,
        side="opponent" if actor == "ref" else "candidate",
        seq=row["seq"],
        ply=len(history),
        action=key,
        first=first,
        visits=fingerprint(q["visit_probs"]),
        ns=t,
        work=counts,
    )


def divergence(new, base):
    for x, y in zip(new, base):
        require(x["ply"] == y["ply"] and x["side"] == y["side"], "misaligned turns")
        if x["action"] != y["action"]:
            return dict(
                side=x["side"],
                ply=x["ply"],
                proposal_equal=x["first"] == y["first"],
                visits_equal=x["visits"] == y["visits"],
                current=x,
                OO=y,
            )
    require(len(new) == len(base), "impossible prefix")
    return dict(side="identical")


def audit_game(g, k, op, arm, seat, i, learn, enc, replay, gate, weights, obs, orbits):
    mode = "veto" if k in adapter.GAMES else "raw"
    require(
        (
            g["lane"],
            g["model"],
            g["seat"],
            g["rank"],
            g["seed"],
            g["mode"],
            g["opening"],
        )
        == (k, arm, seat, i, 4109201, mode, op["opening_hash"]),
        "roster",
    )
    ids = list(op["indices"])
    hist = list(op["moves"])
    start = len(ids)
    state = enc.read(k, ids)
    players = []
    trace = []
    overlap = 0
    for row in g["turns"]:
        require(len(ids) < learn.SELFPLAY_MAX_PLIES[k], "beyond cap")
        orbit = learn.symmetry_orbit_key_v174(k, state)[2]
        if not players:
            require(orbit == g["opening"] and orbit not in orbits, "opening leak")
        overlap += int(orbit in orbits)
        players.append(state["player"])
        t = step(row, k, hist, state, arm, seat, i, weights, obs, gate)
        trace.append(t)
        q = row["response"]
        ids.append(t["action"])
        hist.append(q["move_str"] if k == "chess" else t["action"])
        state = enc.read(k, ids)
        require(
            state["finished"] == q["next_is_terminal"]
            and (
                state["finished"]
                or state["player"]
                == (-1 if q["next_player"] == 2 else q["next_player"])
            ),
            "next state",
        )
    require(players and hist == g["moves"], "trajectory")
    final = state["finished"] or (
        k == "gomoku15_omok"
        and len(ids) == 224
        and not state["legal"]
        and state["player"] == 1
        and state["outcome_p1"] == 0
    )
    if final:
        z = state["outcome_p1"]
        replay(k, hist, ids[start:], start, players, z)
        result = {1: "W", 0: "D", -1: "L"}[seat * z]
    else:
        require(len(ids) == learn.SELFPLAY_MAX_PLIES[k], "cut")
        result = "C"
    require(result == g["result"], "result")
    return dict(
        lane=k,
        model=arm,
        rank=i,
        seat=seat,
        result=result,
        opening=g["opening"],
        turns=len(players),
        played=fingerprint(hist),
        overlap=overlap,
        late=sum(t["side"] == "candidate" and t["ns"] > CAP for t in trace),
        opp_late=sum(t["side"] == "opponent" and t["ns"] > CAP for t in trace),
        trace=trace,
    )


def folded(turns):
    counts = Counter()
    times = []
    for t in turns:
        counts.update(t["work"])
        times.append(t["ns"])
    return dict(clock=prior.clock(times), work=dict(counts))


def metrics(rows, base):
    def summary(data, side):
        return folded(t for g in data for t in g["trace"] if t["side"] == side)

    a, b, oo = (
        summary(rows, "candidate"),
        summary(rows, "opponent"),
        summary(base, "candidate"),
    )

    def logical(s):
        return s["work"].get("logical_blocks", 0)

    def per_move(data, side):
        v = defaultdict(list)
        for g in data:
            v[d.GAMES[g["lane"]]].extend(
                t["work"]["logical_blocks"] for t in g["trace"] if t["side"] == side
            )
        return mean(mean(x) for x in v.values() if x) if any(v.values()) else None

    ca = per_move(rows, "candidate")
    cb = per_move(rows, "opponent")
    co = per_move(base, "candidate")
    return dict(
        wdlc=[sum(g["result"] == x for g in rows) for x in "WDLC"],
        macro=score(rows),
        on_time=score(rows, True),
        late_games=sum(g["late"] > 0 for g in rows),
        candidate=a,
        opponent=b,
        logical_ratio=ratio(logical(a), logical(b)),
        logical_vs_OO=ratio(logical(a), logical(oo)),
        family_per_move=dict(
            candidate=ca,
            opponent=cb,
            OO=co,
            ratio=ratio(ca, cb) if ca is not None else None,
            vs_OO=ratio(ca, co) if ca is not None else None,
        ),
    )


def panel(games):
    baseline = [g for g in games if g["model"] == "OO"]
    return {
        arm: metrics([g for g in games if g["model"] == arm], baseline) for arm in ARMS
    }


def audit():
    from . import dev_learning as learn

    meta = c.p.read(c.a.DOC / "DATA.json")
    require(
        digest(c.a.DOC / "opens.json") == meta["opens"]
        and digest(c.a.DOC / "rows.json") == meta["panel"],
        "panel hashes",
    )
    plan = c.p.read(c.a.DOC / "opens.json")["clock"]
    members = {k: sha for k, (_, sha) in c.assets().items()}
    require(
        members["STAT"] == members["TR"]
        and members["OO"] == members["ref"]
        and set(plan) == set(d.GAMES)
        and digest(d.BIN) == d.BINARY
        and digest(prior.GATE)
        == "66df71a4e94faf23cda9b9a78151a27586fa3b96a668277cbbd8ade8c20e0c83",
        "panel",
    )
    train, _, _ = c.p.training()
    orbits = {
        k: {learn.symmetry_orbit_key_v174(k, x)[2] for x in train[k]} for k in plan
    }
    for r in c.p.read(c.a.DOC / "rows.json"):
        if r["role"] == "train":
            orbits[r["lane"]].add(r["orbit"])
    inv = d.load_assets()
    root = c.ROOT / "raw"
    require(
        {p.name for p in root.iterdir()}
        == {k + ext for k in plan for ext in (".gz", ".json")},
        "incomplete or extra files",
    )
    raw = {}
    games = []
    bench = []
    by_lane = {}
    peak = worst = drops = 0
    contract = None
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        learn.rules(d.BIN) as replay,
        adapter.Gate(prior.GATE) as gate,
    ):
        for k, ops in plan.items():
            require(
                len(ops) == len({op["opening_hash"] for op in ops}) == 3, "openings"
            )
            file, mark = root / (k + ".gz"), root / (k + ".json")
            z = c.p.read(mark)
            if contract is None:
                cfg = z["contract"]
                require("NVIDIA" in cfg["device"], "device")
                contract = dict(
                    **d.DEV,
                    binary=c.NATIVE,
                    weights=members,
                    ops=fingerprint(plan),
                    source=digest(Path(c.__file__)),
                    worker=digest(Path(c.__file__).with_name("a3_worker.py")),
                    device=cfg["device"],
                    torch=cfg["torch"],
                    protocol=digest(c.a.DOC / "PROTOCOL.md"),
                )
            obs = inv["observers"][f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"]
            require(
                not file.is_symlink()
                and not mark.is_symlink()
                and z["raw"] == digest(file)
                and z["observer"] == obs
                and z["contract"] == contract
                and len(z["fixed"]) == 24
                and set(z["counters"]) == set(members)
                and z["peak"] > 0,
                "seal " + k,
            )
            raw[k] = dict(metadata=digest(mark), stream=z["raw"])
            by_lane[k] = fixed(z["fixed"])
            fixed_replay(k, ops, z["fixed"], enc, gate)
            bench.extend(z["fixed"])
            peak = max(peak, z["peak"])
            counts = defaultdict(Counter)
            seq = Counter()
            previous = 0
            tally = []
            schedule = []
            for i, op in enumerate(ops):
                order = [(arm, s) for arm in ARMS for s in (1, -1)]
                if (list(d.GAMES).index(k) + i) % 2:
                    order.reverse()
                schedule.extend((i, op, arm, s) for arm, s in order)
            with gzip.open(file, "rt") as fp:
                for g, (i, op, arm, s) in zip(
                    map(json.loads, fp), schedule, strict=True
                ):
                    row = audit_game(
                        g,
                        k,
                        op,
                        arm,
                        s,
                        i,
                        learn,
                        enc,
                        replay,
                        gate,
                        members,
                        obs,
                        orbits[k],
                    )
                    games.append(row)
                    tally.append([arm, s, row["result"], row["turns"]])
                    for t, step_row in zip(row["trace"], g["turns"], strict=True):
                        require(
                            step_row["t_send_mono_ns"] > previous,
                            "overlapping requests",
                        )
                        previous = step_row["t_recv_mono_ns"]
                        a = t["actor"]
                        require(t["seq"] > seq[a], "reused sequence")
                        seq[a] = t["seq"]
                        counts[a].update(t["work"])
            require(tally == z["results"], "tally")
            for name, meter in z["counters"].items():
                require(
                    all(
                        counts[name][key] == meter[key]
                        for key in ("calls", "rows", "expired")
                    )
                    and 0 <= meter["diff"] < 1e-4,
                    "meter",
                )
                worst = max(worst, meter["diff"])
                drops += meter["drops"]
            print("replayed", k, len(tally), flush=True)
    all_stats = folded(t for g in games for t in g["trace"])
    lanes = {k: panel([g for g in games if g["lane"] == k]) for k in plan}
    arms = panel(games)
    refs = {(g["lane"], g["rank"], g["seat"]): g for g in games if g["model"] == "OO"}
    changes = defaultdict(Counter)
    for g in games:
        arm = g["model"]
        k, i, s = g["lane"], g["rank"], g["seat"]
        if arm != "OO" or s == 1:
            base = refs[k, i, -s if arm == "OO" else s]
            if arm == "OO":
                x = base["trace"]
                original = [
                    dict(
                        t, side="opponent" if t["side"] == "candidate" else "candidate"
                    )
                    for t in x
                ]
            else:
                original = base["trace"]
            div = divergence(g["trace"], original)
            g["first_difference"] = div
            changes[arm][div["side"]] += 1
            changes[arm]["equal_proposal_changed_action"] += int(
                div.get("proposal_equal", False)
            )
        for side in ("candidate", "opponent"):
            g[side] = folded(t for t in g["trace"] if t["side"] == side)
    for g in games:
        g.pop("trace")
    result = dict(
        **d.DEV,
        audit=digest(Path(__file__)),
        contract=contract,
        raw=raw,
        gate=digest(prior.GATE),
        games=len(games),
        clock=all_stats["clock"],
        cost=all_stats["work"],
        peak_cuda_mib=peak,
        graph_max_abs=worst,
        slow_peer_drops=drops,
        overlap=sum(g["overlap"] for g in games),
        opening_overlap=0,
        arms=arms,
        lanes=lanes,
        fixed=dict(**fixed(bench), lanes=by_lane),
        divergence=dict(changes),
        results=games,
    )
    target = c.ROOT / "CLOCK.json"
    payload = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if not target.exists():
        tmp = target.with_suffix(".tmp")
        with tmp.open("x") as fp:
            fp.write(payload)
        tmp.rename(target)
    require(target.read_text() == payload, "report drift")
    print(digest(target), result["clock"], result["fixed"]["reduction"], flush=True)


if __name__ == "__main__":
    audit()
