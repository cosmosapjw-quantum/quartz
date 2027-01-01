"""Recompute all Rust pair decisions, exact losses, distinct clocks and charged work."""

from collections import Counter
import json
from pathlib import Path
import struct
from statistics import mean
import sys
from . import online_wall as a
from .dev_replay import digest, require, DEV
from .paid_memgpu_audit import meter
from .jan_latency import stats

THRESHOLD = 0.5465531748064272
LIMIT = 8000000


def accept(mode, q, seed):
    if mode in ("U", "Uwall"):
        return 1.0 - q * q >= THRESHOLD
    if mode == "first":
        return True
    require(mode in ("coin", "coinwall"), "policy")
    mask = (1 << 64) - 1
    z = (seed + 0x9E3779B97F4A7C15) & mask
    for shift, mul in [(30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)]:
        z = ((z ^ (z >> shift)) * mul) & mask
    return bool((z ^ (z >> 31)) & 1)


class Pair:
    def __init__(self, mode):
        require(mode in a.MODES, "mode")
        self.mode = mode
        self.i = self.bought = 0
        self.first = False

    def verify(self, tag, seed, n):
        require(n > 0, "search")
        if tag is None:
            require(self.mode == "native" or n <= 48, "absent decision")
            return None
        sid, i, q, buy, dt = tag
        q = struct.unpack("f", struct.pack("f", q))[0]
        require(
            self.mode != "native"
            and sid == seed
            and i == self.i
            and -1 <= q <= 1
            and dt >= 0,
            "ticket",
        )
        expected = not self.first if i % 2 else accept(self.mode, q, seed)
        require(
            buy is expected
            and n >= 48
            and (buy or n == 48)
            and (self.mode.endswith("wall") or n <= 160),
            "arm",
        )
        if i % 2 == 0:
            self.first = buy
        self.i += 1
        self.bought += int(buy)
        if self.i % 2 == 0:
            require(self.i == 2 * self.bought, "pair")
        return q


def unpack(row, event, req, case, pair, cp, obs):
    r = row["response"]
    a.d.verify(req, r, cp, obs)
    w = row["work"]
    meter(w)
    require(
        event["ok"]
        and event["eligible_for_release"] is False
        and event["eligible_for_confirmation"] is False,
        "write",
    )
    stamps = [
        event["read_ns"],
        *event["format_ns"],
        event["start_write_ns"],
        event["after_write_ns"],
        event["after_flush_ns"],
    ]
    require(
        stamps == sorted(stamps)
        and r["budget_us"] == 8000
        and r["budget_reserve_us"] == 1250
        and r["budget_scope"] == "request"
        and row["seed"] == req["seed"],
        "clocks",
    )
    total = stamps[-1] - stamps[0]
    require(
        stamps[-3] - stamps[0] <= row["rtt_ns"]
        and r["request_deadline_miss"] == (r["request_wall_ms"] > 8),
        "endpoints",
    )
    sims = r["sims_total"]
    tag = event["wall_pair"]
    q = pair.verify(tag, row["seed"], sims)
    funded = bool(tag and tag[3])
    values = dict(zip(case["legal"], case["values"], strict=True))
    loss = max(values.values()) - values[r["chosen_idx"]]
    miss = row["rtt_ns"] > LIMIT
    return dict(
        q=q,
        actual=r,
        root=w["root"],
        rtt=row["rtt_ns"],
        server=total,
        counts=dict(
            n=1,
            sims=sims,
            calls=len(w["requests"]),
            rows=w["real_rows"],
            slots=w["slots"],
            automatic=int(tag is None),
            eligible=int(tag is not None),
            bought=int(funded),
            realized=int(funded and sims > 48),
            below160=int(funded and sims < 160),
            regret=loss,
            worst=2 if miss else loss,
            search_miss=int(r["deadline_miss"]),
            server_miss=int(r["request_deadline_miss"]),
            flush_miss=int(total > LIMIT),
            flush_stamp_after_rtt=int(total > row["rtt_ns"]),
            rtt_miss=int(miss),
            late=r["late_dropped"],
            expired=row["skips"],
        ),
    )


def summary(rows):
    cnt = Counter()
    for r in rows:
        cnt.update(r["counts"])
    cnt["rtt_ns"] = stats([r["rtt"] for r in rows])
    cnt["flush_ns"] = stats([r["server"] for r in rows])
    return dict(cnt)


def lane(dest, m, li, k, phase, meta, cp, obs, cases):
    tag = f"{m}-{k}-{a.ORDERS[phase]}"
    log = dest / (tag + ".jsonl")
    require(digest(log) == meta["log"] and obs == meta["observer"], "ledger")
    traces = {}
    pairs = {s: Pair(s) for s in a.MODES}
    for mode, h in meta["traces"].items():
        trace = dest / (tag + "-" + mode + ".jsonl")
        require(digest(trace) == h, "trace pin")
        raw = list(map(json.loads, trace.read_text().splitlines()))
        require(
            [t["move_seq"] for t in raw] == list(range(1, 257 + a.WARM))
            and all(t["wall_pair"] is None for t in raw[: a.WARM]),
            "warm-up",
        )
        traces[mode] = raw[a.WARM :]
    grouped = {s: [] for s in a.MODES}
    with log.open() as f:
        for ix in range(256):
            i = ix if phase == 0 else 255 - ix
            case = cases[i]
            req = a.query(k, i, case["moves"])
            for slot, mode in enumerate(a.order(ix, phase)):
                row = json.loads(next(f))
                require(
                    (row["i"], row["mode"], row["slot"], row["role"])
                    == (i, mode, slot, (a.MODES.index(mode) + phase + li) % 2),
                    "order",
                )
                grouped[mode].append(
                    unpack(row, traces[mode][ix], req, case, pairs[mode], cp, obs)
                )
            require(len({x[-1]["root"] for x in grouped.values()}) == 1, "GPU inputs")
        require(not f.read(), "extra rows")
    return grouped


def compare(rows, control, mode):
    stats = Counter()
    for x, y in zip(rows[control], rows[mode], strict=True):
        g = x["counts"]["regret"] - y["counts"]["regret"]
        same_support = (x["q"] is None) == (y["q"] is None)
        common = same_support and x["q"] == y["q"] and x["q"] is not None
        stats.update(
            same_q=int(common),
            same_q_gain=g if common else 0,
            same_q_delta_sims=(y["counts"]["sims"] - x["counts"]["sims"])
            if common
            else 0,
            same_q_buy_difference=(y["counts"]["bought"] - x["counts"]["bought"])
            if common
            else 0,
            same_q_grant_changed=int(
                common and x["counts"]["bought"] != y["counts"]["bought"]
            ),
            better=int(g > 0),
            worse=int(g < 0),
            gain=g,
            eligibility_mismatch=int(not same_support),
            score_mismatch=int(same_support and x["q"] != y["q"]),
        )
    return dict(stats)


PRIOR = "12b806a7072f17f689783865bcfb3e791bc55196f2387dba9067b6b463270ac5"


def decomposition(items):
    # Conditional on U's actually admitted pairs. This is a virtual endpoint
    # diagnostic. It neither imputes nor overwrites any live outcome.
    out = Counter()
    for f, s in zip(items[::2], items[1::2]):
        require(f[0] + s[0] == 1, "pair funding")
        for label in ["all", "aligned"]:
            if label == "aligned" and not (f[3] and s[3]):
                continue
            g1, g2 = f[1] - f[2], s[1] - s[2]
            used = g1 if f[0] else g2
            q = out.setdefault(label, Counter())
            q.update(
                pairs=1,
                fair=(f[1] + s[1] + f[2] + s[2]) / 2,
                directional=f[1] + s[1] - used,
                oracle=f[1] + s[1] - max(g1, g2),
                gain=used - (g1 + g2) / 2,
                nonzero=int(g1 != g2),
                first=int(f[0]),
            )
    return out


def replay(data, k, m, phase, cases, prior):
    src = a.c.ROOT / "replica/records" / (m + "-" + k + ".jsonl")
    require(digest(src) == prior["models"][m]["lanes"][k]["raw"], "reference")
    refs = list(map(json.loads, src.read_text().splitlines()))
    x = []
    for ix, r in enumerate(data["U"]):
        if r["q"] is None:
            continue
        i = ix if phase == 0 else 255 - ix
        case = cases[i]
        ref = refs[i]
        require(
            ref["i"] == i and ref["seed"] == a.query(k, i, case["moves"])["seed"],
            "reference index",
        )
        vals = dict(zip(case["legal"], case["values"], strict=True))
        u, v = (ref[which]["actual"] for which in ("short", "long"))
        funded = r["counts"]["bought"]
        pred = v if funded else u
        aligned = (
            u["sims_total"] == 48
            and v["sims_total"] == 160
            and u["root_value"] == r["q"]
            and all(r["actual"][field] == val for field, val in pred.items())
        )
        x.append(
            (
                funded,
                max(vals.values()) - vals[u["chosen_idx"]],
                max(vals.values()) - vals[v["chosen_idx"]],
                aligned,
            )
        )
    return decomposition(x)


def envelope(totals):
    """Post-hoc, measured total RTT in ms. No hand-tuned price."""
    u, z, n = (totals[k] for k in ("U", "Uwall", "native"))
    ta, tb, tc = (x["rtt_ns"]["total"] / 1e6 for x in (u, z, n))
    if not ta < tb < tc:
        return {"ordered": False}
    alpha = (tb - ta) / (tc - ta)
    mix = u["regret"] * (1 - alpha) + n["regret"] * alpha
    low = (z["regret"] - n["regret"]) / (tc - tb)
    high = (u["regret"] - z["regret"]) / (tb - ta)
    return dict(
        ordered=True,
        mix_native=alpha,
        mix_regret=mix,
        linear_gain=mix - z["regret"],
        low=low,
        high=high,
        strict_window=high > max(low, 0),
    )


def audit(dest):
    manifest = dest / "manifest.json"
    meta = json.loads(manifest.read_text())
    require(
        mean(a.c.uncertainty(x["short"]) for x in a.c.calibration()) == THRESHOLD,
        "calibration",
    )
    inv = a.d.load_assets()
    cases = a.panel()
    report = a.p.PROTOCOL.with_name("PRODUCT.json")
    require(digest(report) == PRIOR, "source")
    prior = json.loads(report.read_text())["meta"]
    require(prior["panel"] == a.p.PIN, "panel reference")
    require(
        meta["binary"] == (a.ROOT / "build.sha").read_text().split()[0]
        and meta["panel"] == a.p.PIN
        and meta["source"] == digest(Path(a.__file__))
        and meta["patch"] == digest(a.PATCH)
        and meta["protocol"] == digest(a.ROOT / "protocol.txt") == a.CHECK,
        "bindings",
    )
    rec = dict(
        **DEV,
        source=digest(Path(__file__)),
        raw=digest(manifest),
        post_hoc_prior=PRIOR,
        threshold=THRESHOLD,
        origin={k: v for k, v in meta.items() if k != "models"},
        results={},
    )
    for m in a.c.MODELS:
        cp = meta["models"][m]["checkpoint"]
        require(cp == inv["models"][a.d.MODELS[m]], "checkpoint")
        require(prior["models"][m]["checkpoint"] == cp, "checkpoint reference")
        orders = {}
        for phase, name in enumerate(a.ORDERS):
            pooled = {s: [] for s in a.MODES}
            lanes = {}
            decomp = {}
            for li, k in enumerate(a.c.LANES):
                obs = inv["observers"][
                    "obs_lofgo_no_" + a.d.GAMES[k] + "_plastic_ctm.bin"
                ]
                data = lane(
                    dest,
                    m,
                    li,
                    k,
                    phase,
                    meta["models"][m]["records"][f"{m}-{k}-{name}"],
                    cp,
                    obs,
                    cases[k],
                )
                lanes[k] = {s: summary(v) for s, v in data.items()}
                decomp[k] = replay(data, k, m, phase, cases[k], prior)
                for mode, rows in data.items():
                    pooled[mode].extend(rows)
            totals = {s: summary(rows) for s, rows in pooled.items()}
            for s, x in totals.items():
                x["singletons"] = sum(y[s]["eligible"] % 2 for y in lanes.values())
            comp = {
                s: compare(pooled, t, s)
                for s, t in (("U", "coin"), ("Uwall", "coinwall"))
            }
            orders[name] = dict(
                totals=totals,
                lanes=lanes,
                paired=comp,
                post_hoc=decomp,
                post_hoc_price=envelope(totals),
            )
        rec["results"][m] = orders
    return rec


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
