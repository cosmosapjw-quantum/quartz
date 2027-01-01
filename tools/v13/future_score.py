"""Recompute paid decisions, first-move scores, deadlines and resource use."""

from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
from . import future_follow as f, future_mid as m, future_search as s
from .dev_replay import require, digest, DEV
from .future_route import decide


def account(start, arrival, finish, prior, period, limit):
    require(
        start >= max(arrival, prior) and finish >= start and period > 0 and limit > 0,
        "clock",
    )
    wait = start - arrival
    service = finish - start
    require(
        m.wait(wait, service, period) == max(0, finish - arrival - period), "backlog"
    )
    return wait, service, finish - arrival, int(finish - arrival <= limit)


def pair_stat(ds):
    require(all(-2 <= x <= 2 for x in ds), "delta")
    return dict(
        plus=sum(x > 0 for x in ds),
        minus=sum(x < 0 for x in ds),
        ties=ds.count(0),
        score_gain=sum(ds),
    )


def cost(record):
    z = record["actual"]
    w = record["work"]
    require(
        z["gpu_blocks"] == len(w["requests"])
        and sum(w["requests"]) == w["real_rows"] == sum(x[0] for x in w["graphs"])
        and not w["uniform_rows"],
        "rows",
    )
    return Counter(
        calls=z["gpu_blocks"],
        rows=w["real_rows"],
        slots=w["slots"],
        sims=z["sims_total"],
    )


def read_scores(enc, model, k, batch, folder, summary):
    name = f"{model}-{k}.jsonl.gz"
    e = summary["logs"][name]
    other = m.MODELS[1 - m.MODELS.index(model)]
    require(
        e["model"] == other
        and digest(folder / name) == e["raw"]
        and e["sha"] == digest(s.d.ASSETS / "models" / s.d.MODELS[other]),
        "wrong continuation",
    )
    values = [{} for _ in batch]
    turns = 0
    with gzip.open(folder / name, "rt") as g:
        for game in map(json.loads, g):
            i, a = game["i"], game["first"]
            x, r, w, z, act = batch[i]
            require(a in act and a not in values[i] and i == x["i"], "key")
            path = x["moves"] + [a]
            for j, (
                seed,
                player,
                action,
                sims,
                calls,
                rows,
                slots,
                done,
                result,
            ) in enumerate(game["turns"]):
                pos = enc.read(k, path)
                require(
                    not pos["finished"]
                    and player == pos["player"]
                    and seed == 100 * x["seed"] + j
                    and action in pos["legal"]
                    and 0 <= calls <= rows <= slots
                    and sims >= 0,
                    "transition",
                )
                path.append(action)
                turns += 1
            terminal = enc.read(k, path)
            require(
                game["turns"]
                and done
                and terminal["finished"]
                and result == game["winner"] == terminal["outcome_p1"],
                "outcome",
            )
            values[i][a] = f.score(x["player"], result)
    require(
        all(set(y) == set(r[-1]) for y, r in zip(values, batch, strict=True))
        and sum(map(len, values)) == e["games"]
        and turns == e["turns"],
        "missing game",
    )
    return values


def paired(batch, values):
    eligible = []
    full = {k: Counter() for k in m.LIVE}
    for i, (x, r, _, _, _) in enumerate(batch):
        end = r["end"]
        if end["3"]["actual"]["sims_total"] == 48:
            eligible.append(i)
        by = r["live"]
        for k in full:
            z = by[k]
            s.check_tree(z, end["3"]["actual"], end["10"]["actual"], x["seed"])
            full[k].update(cost(z))
            full[k].update(
                n=1,
                score=values[i][z["actual"]["chosen_idx"]],
                paid=int(bool(z["ticket"] and z["ticket"]["buy"])),
            )
    arms = ["first", "second", "u", "reentry", "spread", "swap"]
    active = {k: Counter() for k in arms}
    fixed = {k: Counter() for k in arms}
    diff = {k: [] for k in ("u_fair", "u_middle", "reentry_u")}
    edge = 0
    for j in range(0, len(eligible) - 1, 2):
        pair = eligible[j : j + 2]
        choose = {"first": True, "second": False}
        for k in m.LIVE:
            a, b = [batch[i][1]["live"][k]["ticket"] for i in pair]
            require(
                a["buy"] != b["buy"] and a["i"] == j and b["i"] == j + 1, "purchase"
            )
            choose[k] = a["buy"]
        q = batch[pair[0]][1]["end"]["3"]["actual"]["root_value"]
        require(choose["u"] == (1 - q * q >= 0.5465531748064272), "first-prefix")
        alloc = {k: ((10, 3) if pick else (3, 10)) for k, pick in choose.items()}
        alloc.update(spread=(6, 7), swap=(7, 6))
        pack = {}
        for k, (a, b) in alloc.items():
            c = Counter(n=1)
            for i, h in zip(pair, [a, b], strict=True):
                rec = batch[i][1]["end"][str(h)]
                c.update(cost(rec))
                c.update(score=values[i][rec["actual"]["chosen_idx"]])
            active[k].update(c)
            pack[k] = c
        same = (
            len({(c["sims"], c["calls"], c["rows"], c["slots"]) for c in pack.values()})
            == 1
            and pack["first"]["sims"] == 208
        )
        if same:
            for k, rec in pack.items():
                fixed[k].update(rec)
        u = pack["u"]["score"]
        diff["u_fair"].append(
            u - (pack["first"]["score"] + pack["second"]["score"]) / 2
        )
        diff["u_middle"].append(
            u - (pack["spread"]["score"] + pack["swap"]["score"]) / 2
        )
        diff["reentry_u"].append(pack["reentry"]["score"] - u)
        edge += int(choose["u"] != choose["reentry"])
    return dict(
        n=len(batch),
        active=len(eligible),
        pairs=len(eligible) // 2,
        odd=len(eligible) % 2,
        auto=sum(x[1]["end"]["3"]["actual"]["sims_total"] == 16 for x in batch),
        non48=len(batch) - len(eligible),
        disagree=edge,
        all=active,
        fixed=fixed,
        full=full,
        contrasts={k: pair_stat(z) for k, z in diff.items()},
    )


def queue(batch, values, model, k, phase, raw):
    arms = {}
    for mode in m.WALL:
        c = Counter()
        prior = 0
        rows = batch if phase == 0 else batch[::-1]
        path = raw / f"{model}-{k}.{phase}.{mode}.trace"
        tags = list(map(json.loads, path.read_text().splitlines()))[2:]
        check = s.WallPair("native" if mode == "pace" else mode)
        for j, ((x, _, w, _, _), tag) in enumerate(zip(rows, tags, strict=True)):
            (r,) = [v for v in w if v["mode"] == mode and v["phase"] == phase]
            z = r["response"]
            wait, service, delay, ok = account(
                r["start"], j * m.PERIOD, r["stop"], prior, m.PERIOD, m.D
            )
            require(
                r["ok"] == bool(ok)
                and r["rtt_ns"] <= service
                and z["budget_us"] == (4000 if mode == "pace" else 8000)
                and tag["ok"]
                and tag["move_seq"] == j + 3,
                "clock mismatch",
            )
            check.verify(tag["wall_pair"], r["seed"], z["sims_total"])
            prior = r["stop"]
            y = values[x["i"]][z["chosen_idx"]]
            c.update(
                n=1,
                on_time=ok,
                score=y,
                deadline_score=y * ok,
                queue_ns=wait,
                elapsed_ns=service,
                delay_ns=delay,
                sims=z["sims_total"],
                calls=len(r["work"]["requests"]),
                rows=r["work"]["real_rows"],
                slots=r["work"]["slots"],
                engine_miss=int(z["request_deadline_miss"]),
                no_ticket=int(tag["wall_pair"] is None),
                rtt_in_time=int(r["rtt_ns"] <= m.D),
            )
        c.update(drain_ns=max(0, prior - ((m.N - 1) * m.PERIOD + m.D)), tickets=check.i)
        arms[mode] = c
    return arms


def route(batch, values, path):
    out = {k: Counter() for k in ("native", "all", "preserve")}
    seen = set()
    for r in map(json.loads, path.read_text().splitlines()):
        i, mode = r["i"], r["mode"]
        x, root, w, z, act = batch[i]
        choice = None if mode == "native" else decide(z["bounds"], mode == "preserve")
        require((i, mode) not in seen and mode in out and i == x["i"], "key")
        seen.add((i, mode))
        ref = root["end"]["10"]
        a = choice if choice is not None else ref["actual"]["chosen_idx"]
        amounts = cost(ref) if choice is None else Counter()
        require(
            r["action"] == a
            and r["nodes"] == (0 if mode == "native" else z["nodes"])
            and all(r[k] == amounts[k] for k in ("rows", "calls", "slots")),
            "cost",
        )
        lost = int(max(v[2] for v in z["bounds"]) == -1)
        score = values[i][a]
        out[mode].update(
            n=1,
            skips=int(choice is not None),
            score=score,
            lost=lost,
            lost_score=lost * score,
            lost_rows=lost * r["rows"],
            elapsed_ns=r["elapsed"],
            proof_ns=r["proof_ns"],
            nodes=r["nodes"],
            **{key: r[key] for key in ("rows", "calls", "slots")},
        )
    require(len(seen) == 3 * m.N, "routing")
    return out


def combine(group):
    acc = {}
    for block in group:
        for key, val in block.items():
            if isinstance(val, dict):
                acc.setdefault(key, Counter()).update(val)
            else:
                acc[key] = acc.get(key, 0) + val
    return acc


def sensitivity(route):
    """Keep the full-panel preservation policy distinct from subgroup filtering."""
    n, a, p = (route[k] for k in ("native", "all", "preserve"))
    require(n["lost_rows"] == p["lost_rows"] and a["lost_rows"] == 0, "lost subset")

    def outside(x, key):
        return x[key] - x["lost_" + key]

    require(
        all(x["n"] == n["n"] and x["lost"] == n["lost"] for x in (a, p))
        and all(outside(a, k) == outside(p, k) for k in ("rows", "score"))
        and p["lost_score"] == n["lost_score"],
        "strata",
    )
    base = outside(n, "rows")
    return dict(
        n=n["n"] - n["lost"],
        native_rows=base,
        paid_rows=a["rows"],
        saved_on_subset=(base - a["rows"]) / base if base else None,
        saved_with_preservation=(n["rows"] - p["rows"]) / n["rows"]
        if n["rows"]
        else None,
        score_gain=outside(a, "score") - outside(n, "score"),
    )


def total(items):
    out = {}
    for p in ("all", "fixed", "full", "contrasts"):
        out[p] = combine(v["pairs"][p] for v in items)
    out["route"] = combine(v["route"] for v in items)
    out["subset"] = sensitivity(out["route"])
    for phase in (0, 1):
        out[f"phase{phase}"] = combine(v["wall"][phase] for v in items)
    out["coverage"] = {
        k: sum(v["pairs"][k] for v in items)
        for k in ("active", "pairs", "odd", "auto", "non48", "disagree")
    }
    return out


def audit():
    from .dev_learning import PlanesEncoder

    panel = m.load()
    keys = ["roots", "wall", "follow", "routed"]
    sigs = {k: digest(f.manifest(k)) for k in keys}
    data = {k: json.loads(f.manifest(k).read_text()) for k in keys}
    require(
        len({v["device"] for v in data.values()}) == 1
        and all(
            v["source"] == digest(Path(src.__file__))
            for v, src in [(data["roots"], s), (data["wall"], s), (data["follow"], f)]
        ),
        "mix",
    )
    require(
        data["routed"]["source"] == digest(Path(__file__).with_name("future_route.py")),
        "route source",
    )
    prefix = "cpu" if s.HOST else "run"
    wall = m.ROOT / "wall" / ("cpu" if s.HOST else "measured")
    for file, sha in data["wall"]["files"].items():
        require(digest(wall / file) == sha, "trace")
    out = dict(
        **DEV,
        inputs=sigs,
        source=digest(Path(__file__)),
        device=data["follow"]["device"],
        results={},
    )
    with closing(PlanesEncoder(s.d.BIN)) as enc:
        for model in m.MODELS:
            lanes = {}
            for k in m.LANES:
                batch = list(f.batch(panel, model, k))
                y = read_scores(
                    enc, model, k, batch, m.ROOT / "follow" / prefix, data["follow"]
                )
                routefile = m.ROOT / "route" / prefix / f"{model}-{k}.jsonl"
                require(
                    digest(routefile) == data["routed"]["logs"][routefile.name],
                    "route file",
                )
                lanes[k] = dict(
                    pairs=paired(batch, y),
                    wall=[queue(batch, y, model, k, phase, wall) for phase in (0, 1)],
                    route=route(batch, y, routefile),
                )
                print(model, k, flush=True)
            out["results"][model] = dict(
                lanes=lanes,
                total=total(list(lanes.values())),
                outside=total(
                    [z for k, z in lanes.items() if not k.startswith("othello")]
                ),
            )
    return out


if __name__ == "__main__":
    report = audit()
    (m.ROOT / "score" / ("CPU_SCORE.json" if s.HOST else "SCORE.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
