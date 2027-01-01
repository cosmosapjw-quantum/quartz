"""Reconstruct scores with the frozen rules binary and repeat GQ4 via alpha.1."""

from collections import Counter, defaultdict
from contextlib import closing
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from . import alpha_play as run, alpha_play_plan as p, dev_replay as d
from .dev_replay import digest, require
from prototype.gq4 import adapter

GATE = d.OUT / "proto01/speed/proto_gate"


def elapsed(row):
    dt = row["rtt_ns"]
    require(
        0 < dt == row["t_recv_mono_ns"] - row["t_send_mono_ns"]
        and min(row["ser_ns"], row["parse_ns"]) >= 0
        and row["e2e_ns"] == dt + row["ser_ns"] + row["parse_ns"],
        "clock",
    )
    return row["e2e_ns"]


def clock(times):
    if not times:
        return dict(n=0, late=0, p99_ms=None, mean_ms=None)
    ordered = sorted(times)
    return dict(
        n=len(times),
        late=sum(t > 8_000_000 for t in times),
        p99_ms=ordered[math.ceil(0.99 * len(times)) - 1] / 1e6,
        mean_ms=mean(times) / 1e6,
    )


def value(games):
    groups = defaultdict(list)
    for g in games:
        groups[d.GAMES[g["lane"]]].append(g["result"])
    require(
        groups and all(w in ("W", "D", "L", "C") for v in groups.values() for w in v),
        "score",
    )
    return [
        mean(
            (values.count("W") + 0.5 * values.count("D") + i * values.count("C"))
            / len(values)
            for values in groups.values()
        )
        for i in (0, 1)
    ]


def diff(u, v):
    return [u[0] - v[1], u[1] - v[0]]


def ruling(gate, k, moves, q, mode):
    if mode == "raw":
        require("gq4" not in q, "unsupported gate")
        return {}
    z = q["gq4"]
    ref = gate.choose(
        k, moves, lambda: (z["first"], q["visit_probs"]), veto=mode == "veto"
    )
    require(
        z["mode"] == mode
        and z["skipped"] is ref.skipped
        and z["first"] == ref.first
        and q["chosen_idx"] == ref.action
        and len(ref.probes) == z["probes_count"]
        and z["proof_ns"] >= 0,
        "native choice",
    )
    if ref.skipped:
        require(
            not q["visit_probs"]
            and q["blocks"] == q["sims_total"] == q["gpu_blocks"] == 0
            and q["root_value"] is None,
            "skipped work",
        )
    return dict(
        native=1,
        bypass=int(ref.skipped),
        changed=int(ref.action != ref.first),
        probes=len(ref.probes),
        proof_ns=z["proof_ns"],
    )


def verify(row, k, ids, history, seat, model, mode, state, seed, weights, obs, gate):
    actor = model if state["player"] == seat else "ref"
    actual = mode if actor == model else ("proof" if k in adapter.GAMES else "raw")
    req = d.request(k, history, d.A, seed + len(ids), True, "wall")
    if actual != "raw":
        req["gq4"] = actual
    require(
        not state["finished"]
        and row["player"] == state["player"]
        and row["gate"] == actual
        and row["actor"] == actor
        and row["ply"] == len(ids)
        and row["seed"] == req["seed"]
        and row["request"] == d.fingerprint(req),
        "wrong actor or request",
    )
    q = row["response"]
    require(
        q["controller_mode"] == d.A
        and q["clock"] == "wall"
        and q["budget_scope"] == "request"
        and q["budget_us"] == 8000
        and q["budget_reserve_us"] == 1250
        and 0 <= q["search_budget_us"] <= 8000,
        "wall",
    )
    require(
        q["evaluator_loaded"] is True
        and q["evaluator_sha256"] == weights[actor]
        and q["weights_digest"] == int(weights[actor][:16], 16)
        and q["observer_sha256"] == obs
        and q["observer_kind"] == "plastic_ctm",
        "evaluator",
    )
    legal = state["legal"]
    require(q["chosen_idx"] in legal, "action")
    work = row["work"]
    sizes = work["requests"]
    graphs = work["graphs"]
    require(
        work["variant"] == "native"
        and work["uniform_rows"] == 0
        and work["real_rows"]
        == work["offered"]
        == sum(sizes)
        == sum(n for n, _ in graphs)
        and work["slots"] == sum(b for _, b in graphs)
        and all(0 < n <= b and b in (1, 12, 48) for n, b in graphs)
        and row["expired"] >= 0
        and len(sizes) + row["expired"] <= q["gpu_blocks"] + q["late_dropped"],
        "GPU ledger",
    )
    extras = ruling(gate, k, history, q, actual)
    if not extras.get("bypass"):
        adapter.ranking(
            q.get("gq4", {}).get("first", q["chosen_idx"]), legal, q["visit_probs"]
        )
    counts = dict(
        calls=len(sizes),
        rows=sum(sizes),
        expired=row["expired"],
        logical_blocks=q["gpu_blocks"],
        dropped=q["late_dropped"],
        count_shortfall=max(0, q["gpu_blocks"] - len(sizes) - row["expired"]),
        count_excess=max(0, len(sizes) + row["expired"] - q["gpu_blocks"]),
        slots=work["slots"],
        sims=q["sims_total"],
        internal_late=int(q["request_deadline_miss"]),
        **extras,
    )
    return actor, elapsed(row), counts


def reconstruct(learn, enc, replay, gate, train, design, plan, inv, s, k, j):
    key = d.fingerprint(design)
    record = run.read(s, k, j, key)
    obs = inv["observers"][f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"]
    weights = {u: design["models"][f"{s}-{u}.pt"] for u in p.MODELS}
    weights["ref"] = weights["OO"]
    require(set(record["bindings"]) == set(weights), "arms")
    for a, sha in weights.items():
        z = record["bindings"][a]
        require(
            z["observer"] == obs and z["model"] == sha and 0 <= z["diff"] < 1e-4,
            "graph",
        )
    require(record["peak_mib"] > 0 and "NVIDIA" in record["gpu"], "gpu")
    op = plan["ops"][k][j]
    counts = {a: Counter() for a in weights}
    tallies = []
    trace = []
    with gzip.open(run.stem(s, k, j).with_suffix(".jsonl.gz"), "rt") as file:
        for row, (model, mode, seat) in zip(
            map(json.loads, file), p.schedule(s, k, j), strict=True
        ):
            require(
                (
                    row["lane"],
                    row["model"],
                    row["mode"],
                    row["seed"],
                    row["rank"],
                    row["seat"],
                )
                == (k, model, mode, s, j, seat)
                and row["opening"] == op["opening_hash"],
                "roster",
            )
            ids, history = list(op["indices"]), list(op["moves"])
            start = len(ids)
            state = enc.read(k, ids)
            timing = []
            cand = Counter()
            seen = 0
            players = []
            for step in row["turns"]:
                key = learn.symmetry_orbit_key_v174(k, state)[2]
                if not players:
                    require(
                        key == op["opening_hash"] and key not in train[k], "opening"
                    )
                seen += int(key in train[k])
                players.append(state["player"])
                a, dt, work = verify(
                    step,
                    k,
                    ids,
                    history,
                    seat,
                    model,
                    mode,
                    state,
                    p.search(k, j),
                    weights,
                    obs,
                    gate,
                )
                counts[a].update(work)
                if a == model:
                    timing.append(dt)
                    cand.update(work)
                trace.append((a, dt, work))
                q = step["response"]
                action = q["chosen_idx"]
                ids.append(action)
                history.append(q["move_str"] if k == "chess" else action)
                state = enc.read(k, ids)
                require(
                    state["finished"] == q["next_is_terminal"]
                    and (
                        state["finished"]
                        or state["player"]
                        == (-1 if q["next_player"] == 2 else q["next_player"])
                    ),
                    "state",
                )
            require(players and history == row["moves"], "game history")
            if state["finished"] or (
                k == "gomoku15_omok"
                and len(ids) == 224
                and not state["legal"]
                and state["player"] == 1
                and state["outcome_p1"] == 0
            ):
                outcome = state["outcome_p1"]
                replay(k, history, ids[start:], start, players, outcome)
                result = {-1: "L", 0: "D", 1: "W"}[seat * outcome]
            else:
                require(len(ids) == learn.SELFPLAY_MAX_PLIES[k], "early cut")
                result = "C"
            require(row["result"] == result, "score")
            tallies.append(
                dict(
                    lane=k,
                    model=model,
                    mode=mode,
                    seat=seat,
                    seed=s,
                    rank=j,
                    turns=len(players),
                    result=result,
                    played=d.fingerprint(history),
                    overlap=seen,
                    times=timing,
                    work=dict(cand),
                )
            )
    require(
        record["results"] == [[x["result"], x["turns"]] for x in tallies], "pair tally"
    )
    for a, c in counts.items():
        z = record["counters"][a]
        require(
            all(c[u] == z[u] for u in ("rows", "calls", "expired")),
            "batch reconciliation",
        )
    return tallies, trace, record


def metrics(games):
    tally = Counter(g["result"] for g in games)
    times = [dt for g in games for dt in g["times"]]
    cost = Counter()
    for g in games:
        cost.update(g["work"])
    return dict(
        wdlc=[tally[x] for x in "WDLC"],
        macro=value(games),
        clock=clock(times),
        work=dict(cost),
    )


def panel(games):
    arms = {m: [g for g in games if g["model"] == m] for m in p.MODELS}

    def contrast(key=None):
        strata = {
            m: value([x for x in rows if key is None or key(x)])
            for m, rows in arms.items()
        }
        return {
            a + "-" + b: diff(strata[a], strata[b])
            for a, b in [("PR", "CC"), ("PR", "OO"), ("CC", "OO")]
        }

    return dict(
        arms={m: metrics(seq) for m, seq in arms.items()},
        all=contrast(),
        seeds={str(s): contrast(lambda x: x["seed"] == s) for s in p.SEEDS},
        ranks={str(j): contrast(lambda x: x["rank"] == j) for j in range(3)},
        families={
            f: contrast(lambda x: d.GAMES[x["lane"]] == f)
            for f in sorted({d.GAMES[g["lane"]] for g in games})
        },
    )


def summarize(games):
    require(
        len(games) == 756
        and len(
            {
                (g["seed"], g["lane"], g["model"], g["rank"], g["seat"], g["mode"])
                for g in games
            }
        )
        == 756,
        "panel",
    )
    reference = [g for g in games if g["mode"] != "veto"]
    native = [g for g in games if g["mode"] == "proof"]
    veto = [g for g in games if g["mode"] == "veto"]
    require((len(reference), len(native), len(veto)) == (486, 270, 270), "coverage")
    control = defaultdict(set)
    for g in reference:
        if g["model"] == "OO":
            control[g["seed"], g["lane"], g["rank"]].add(g["played"])
    require(len(control) == 81, "null pairs")

    def impact(g):
        return {
            m: diff(
                value([x for x in g if x["mode"] == "veto" and x["model"] == m]),
                value([x for x in g if x["mode"] == "proof" and x["model"] == m]),
            )
            for m in p.MODELS
        }

    lanes = {}
    for k in d.GAMES:
        modes = ("proof", "veto") if k in p.NATIVE else ("raw",)
        lanes[k] = {
            gate: {
                m: metrics(
                    [
                        x
                        for x in games
                        if x["lane"] == k and x["mode"] == gate and x["model"] == m
                    ]
                )
                for m in p.MODELS
            }
            for gate in modes
        }
    return dict(
        baseline=panel(reference),
        proof=panel(native),
        veto=panel(veto),
        lanes=lanes,
        veto_minus_proof=impact(native + veto),
        by_seed={
            str(s): impact([g for g in native + veto if g["seed"] == s])
            for s in p.SEEDS
        },
        null_pair_trajectory_differences=sum(len(v) > 1 for v in control.values()),
    )


def audit():
    from . import dev_learning as learn

    plan = p.read(p.PLAN)
    design = run.contract()
    require(
        p.read(p.ROOT / "design.json") == design and p.prepare() == plan,
        "source changed",
    )
    require(
        digest(GATE)
        == "66df71a4e94faf23cda9b9a78151a27586fa3b96a668277cbbd8ade8c20e0c83",
        "alpha.1",
    )
    train, _, _ = p.training()
    require(d.fingerprint(train) == plan["training"], "raw rows")
    orbits = {
        k: {learn.symmetry_orbit_key_v174(k, x)[2] for x in rows}
        for k, rows in train.items()
    }
    inv = d.load_assets()
    raw = {}
    games = []
    work = Counter()
    times = []
    peak = diff_max = 0
    workers = set()
    dropped = 0
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        learn.rules(d.BIN) as replay,
        adapter.Gate(GATE) as gate,
    ):
        for s in p.SEEDS:
            for k in d.GAMES:
                for j in range(3):
                    stats, trace, record = reconstruct(
                        learn, enc, replay, gate, orbits, design, plan, inv, s, k, j
                    )
                    games.extend(stats)
                    for a, dt, c in trace:
                        times.append(dt)
                        work.update(c)
                        if c["rows"] > 0:
                            workers.add(record["bindings"][a]["model"])
                    peak = max(peak, record["peak_mib"])
                    diff_max = max(
                        diff_max, max(v["diff"] for v in record["bindings"].values())
                    )
                    dropped += sum(v["drops"] for v in record["counters"].values())
                    raw[run.stem(s, k, j).name] = dict(
                        record=digest(run.stem(s, k, j).with_suffix(".json")),
                        stream=record["sha"],
                    )
                print("replayed", s, k, len(games), len(times), flush=True)
    require(
        len(workers) == 9
        and len(raw) == 81
        and len(times) == sum(g["turns"] for g in games),
        "completeness",
    )
    totals = summarize(games)
    result = dict(
        **d.DEV,
        design=design,
        audit=digest(Path(__file__)),
        adapter=digest(Path(adapter.__file__)),
        gate=digest(GATE),
        games=len(games),
        groups=len(raw),
        device=record["gpu"],
        peak_cuda_mib=peak,
        graph_max_abs=diff_max,
        slow_peer_drops=dropped,
        active_weights=len(workers),
        cost=dict(work),
        clock=clock(times),
        overlap=sum(g["overlap"] for g in games),
        overlap_games=sum(g["overlap"] > 0 for g in games),
        opening_overlap=0,
        summary=totals,
        raw=raw,
    )
    check = p.ROOT / "checked.json"
    if not check.exists():
        run.commit(check, games)
    require(p.read(check) == games, "recount drift")
    result["checked"] = digest(check)
    dest = p.ROOT / "PLAY.json"
    if not dest.exists():
        with dest.open("x") as fp:
            fp.write(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    require(p.read(dest) == result, "report drift")
    print("audited", digest(dest), result["clock"], result["cost"])


if __name__ == "__main__":
    audit()
