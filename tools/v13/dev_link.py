"""Development-only IPC trace. CPU controls and previous CUDA requests remain separate."""

from functools import cache
import json
import os
import select
import tempfile
from collections import defaultdict
from contextlib import closing
from time import monotonic_ns as tick

from . import dev_replay as d
from .dev_crossover import BASE, DATA, summary
from .dev_latency import decompose, stats
from .dev_veto import loss_witness

OUT = d.OUT / "fusion/link"
B = 8_000_000


class Clocked(d.PersistentServerV13):
    """Time the same one-line protocol. Never replace the operational client."""

    def _write_all_deadline(self, data, end):
        fd = self.proc.stdin.fileno()
        d.require(
            not self._buf and len(data) <= os.fpathconf(fd, "PC_PIPE_BUF"),
            "single write only",
        )
        a = tick()
        _, ready, _ = select.select([], [fd], [], max(0.0001, (end - a) / 1e9))
        b = tick()
        d.require(ready, "sender timeout")
        c = tick()
        sent = os.write(fd, data)
        self.sender = [a, b, c, tick()]
        d.require(sent == len(data), "short write")

    def _readline_deadline(self, end):
        fd = self.proc.stdout.fileno()
        self.reads = []
        while True:
            i = self._buf.find(b"\n")
            if i >= 0:
                d.require(i + 1 == len(self._buf), "pipelining")
                line = bytes(self._buf[:i])
                del self._buf[: i + 1]
                return line
            a = tick()
            ready, _, _ = select.select([fd], [], [], max(0.0001, (end - a) / 1e9))
            b = tick()
            d.require(ready and b <= end, "reader timeout")
            c = tick()
            chunk = os.read(fd, 65536)
            self.reads.append([a, b, c, tick(), len(chunk)])
            d.require(chunk, "empty read")
            self._buf.extend(chunk)


def split(row, event):
    """Exact timeline partition. Overlapping sender completion can have negative residual."""
    decompose(row, event)
    a, b, c, sent = row["sender"]
    reads = row["reads"]
    d.require(
        reads
        and sum(x[4] for x in reads) == row["bytes"]
        and all(x[4] > 0 for x in reads),
        "reads",
    )
    t0, t1 = row["t_send_mono_ns"], row["t_recv_mono_ns"]
    times = [t0, a, b, c, sent, *[t for x in reads for t in x[:4]], t1]
    d.require(
        all(type(t) is int for t in times) and times == sorted(times), "client clock"
    )
    server, start = event["read_ns"], event["start_write_ns"]
    entry, wake, read, done, _ = reads[0]
    d.require(c <= server and start <= wake, "cross-process clocks")
    z = dict(
        prepare=a - t0,
        sender_poll=b - a,
        sender_dispatch=c - b,
        sender_write=sent - c,
        sender_tail=server - sent,
        server_until_write=start - server,
        reader_late_entry=max(0, entry - start),
        wait_return=wake - max(start, entry),
        reader_dispatch=read - wake,
        first_read=done - read,
        copy_line=t1 - done,
    )
    d.require(sum(z.values()) == row["rtt_ns"], "RTT split")
    return z


def bound(rows):
    """Zero the net suffix holding all earlier commands fixed. Optimistic ceiling only."""
    net = [sum(r["parts"][k] for k in ("write", "flush", "client_tail")) for r in rows]
    residual = [r["rtt_ns"] - v for r, v in zip(rows, net)]
    d.require(all(0 <= v <= r["rtt_ns"] for r, v in zip(rows, net)), "net suffix")
    late = sum(r["rtt_ns"] > B for r in rows)
    floor = sum(x > B for x in residual)
    return dict(
        n=len(rows),
        late=late,
        irreducible_for_suffix=floor,
        potentially_avoidable=late - floor,
        rtt_ns=stats([r["rtt_ns"] for r in rows]),
        residual_ns=stats(residual),
        suffix_ns=stats(net),
    )


def read_jsonl(path):
    with path.open() as f:
        return list(map(json.loads, f))


def key(r):
    return r["model"], r["lane"], r["arm"], r["j"], d.fingerprint(r["request"])


def cpu(rows, out):
    distinct = {key(r): r for r in rows}
    paths = [out / f"server_{k}.jsonl" for k in (0, 1)]
    cases = []
    opts = dict(CUDA_VISIBLE_DEVICES="", QUARTZ173_PROD="1", Q170_CACHE_FAST="1")
    with (
        closing(
            d.PersistentServerV13(
                d.BUILT, env=dict(opts, QUARTZ_DEV_LATENCY_LOG=str(paths[0]))
            )
        ) as c0,
        closing(
            Clocked(d.BUILT, env=dict(opts, QUARTZ_DEV_LATENCY_LOG=str(paths[1])))
        ) as c1,
    ):
        for i, r in enumerate(distinct.values()):
            req = dict(r["request"], require_evaluator=False)
            for k in (i % 2, 1 - i % 2):
                s = (c0, c1)[k]
                d.require(
                    s.send(dict(cmd="configure_prod", clear_cache=True))["response"][
                        "configured"
                    ],
                    "reset",
                )
                rec = s.send(req, keep_wire=True)
                z = rec["response"]
                d.require(
                    z.get("evaluator_kind") == "none_seeded_rollout"
                    and not z["evaluator_loaded"]
                    and z["clock"] == "wall"
                    and z["gpu_blocks"] == 0
                    and z["budget_us"] == 8000
                    and z["budget_scope"] == "request",
                    "CPU control",
                )
                row = dict(
                    **d.DEV,
                    lane=r["lane"],
                    index=i,
                    condition=k,
                    move_seq=i + 1,
                    request=req,
                    bytes=len(rec["response_wire"].encode()) + 1,
                    **{
                        t: rec[t]
                        for t in (
                            "t_send_mono_ns",
                            "t_recv_mono_ns",
                            "rtt_ns",
                            "response",
                        )
                    },
                )
                if k:
                    row.update(sender=s.sender, reads=s.reads)
                cases.append(row)
    logs = [read_jsonl(p) for p in paths]
    d.require(all(len(a) == len(distinct) == 144 for a in logs), "coverage")
    for row in cases:
        k = row["condition"]
        event = logs[k][row["index"]]
        row["parts"] = decompose(row, event)
        if k:
            row["segments"] = split(row, event)
    with (out / "cpu.jsonl").open("x") as f:
        for r in cases:
            f.write(d.encode(r) + "\n")
    x, y = ([r for r in cases if r["condition"] == k] for k in (0, 1))
    d.require([r["request"] for r in x] == [r["request"] for r in y], "assignment")
    return dict(
        unmodified=bound(x),
        clocked=bound(y),
        same_state_count=d.audit_positions(cases),
        paired_clocked_minus_control_ns=stats(
            [b["rtt_ns"] - a["rtt_ns"] for a, b in zip(x, y)]
        ),
        client_segments_ns={
            k: stats([r["segments"][k] for r in y]) for k in y[0]["segments"]
        },
        multi_read=sum(len(r["reads"]) > 1 for r in y),
        negative_sender_tail=sum(r["segments"]["sender_tail"] < 0 for r in y),
        negative_flush_tail=sum(r["parts"]["client_tail"] < 0 for r in y),
    )


def witnesses(rows, out):
    from .l02_architectures import PlanesEncoder

    check, cache = {}, {}
    with (
        closing(PlanesEncoder(d.BIN)) as enc,
        closing(
            d.PersistentServerV13(d.BIN, env={"QUARTZ_V12_RULES_PROBE": "1"})
        ) as rules,
    ):
        for r in rows:
            a, lane, moves = (
                r["response"]["chosen_idx"],
                r["lane"],
                r["request"]["moves"],
            )
            idx = d.fingerprint([lane, moves, a])
            if idx in check:
                continue
            hist = list(moves)
            if lane == "chess":
                hist = []
                for j, uci in enumerate(moves):
                    t = tuple(moves[:j])
                    if t not in cache:
                        z = rules.send(
                            dict(
                                cmd="move",
                                game="chess",
                                moves=list(t),
                                diagnostic_legal_only=True,
                            )
                        )
                        cache[t] = {m[1]: i for i, m in z["response"]["actions"]}
                    hist.append(cache[t][uci])
            root = enc.read(lane, hist)
            d.require(a in root["legal"], "choice")
            p = root["player"]
            w = loss_witness(lambda h: enc.read(lane, h), hist, p, a)
            check[idx] = dict(
                lane=lane,
                indices=hist,
                action=a,
                player=p,
                danger=bool(w["replies"]) or w["terminal"] == -p,
                **w,
            )
    (out / "evidence.json").write_text(d.encode(check))
    return dict(
        distinct_choices=len(check),
        opponent_replies=sum(v["checked"] for v in check.values()),
        danger=sum(v["danger"] for v in check.values()),
    )


LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def over(board):
    return any(board[a] == board[b] == board[c] != 0 for a, b, c in LINES)


def play(board, i):
    d.require(
        type(i) is int and 0 <= i < 9 and board[i] == 0 and not over(board),
        "illegal TTT prefix",
    )
    return tuple(1 if j == i else x for j, x in enumerate(board))


@cache
def value(board):
    # State is relative to the mover. A terminal line belongs to its opponent.
    if over(board):
        return -1
    return max(
        (
            -value(tuple(-x for x in play(board, i)))
            for i, v in enumerate(board)
            if not v
        ),
        default=0,
    )


def ttt_regret(history, a):
    board = (0,) * 9
    for i in history:
        board = tuple(-x for x in play(board, i))
    return value(board) + value(tuple(-x for x in play(board, a)))


def controller_pairs(rows):
    # ABBA and BAAB reverse slots across controllers. Match occurrence number per role.
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        req = dict(r["request"])
        d.require(req.pop("controller_mode") == r["arm"], "arm")
        k = (
            r["model"],
            r["lane"],
            r["j"],
            r["server"],
            r["traced"],
            r["version"],
            r["pass_id"],
            d.fingerprint(req),
        )
        groups[k][r["arm"]].append(r)
    pairs = []
    for g in groups.values():
        d.require(
            len(g[d.A]) == len(g[d.B]) == 2 and len(g) == 2, "controller coverage"
        )
        for q, f in zip(g[d.A], g[d.B]):
            d.require(abs(q["slot"] - f["slot"]) == 1, "slot order")
            pairs.append((q, f))
    return pairs


def costs(pairs):
    def score(ps):
        ttt = [(q, f) for q, f in ps if q["lane"] == "tictactoe"]

        def side(j):
            a = [
                ttt_regret(p[j]["request"]["moves"], p[j]["response"]["chosen_idx"])
                for p in ttt
            ]
            return dict(
                n=len(a),
                total_regret=sum(a),
                suboptimal=sum(v > 0 for v in a),
                mean_regret=sum(a) / len(a) if a else None,
            )

        return dict(
            n=len(ps),
            openings=len({(a["lane"], tuple(a["request"]["moves"])) for a, b in ps}),
            action_changed=sum(
                a["response"]["chosen_idx"] != b["response"]["chosen_idx"]
                for a, b in ps
            ),
            left_only_late=sum(a["rtt_ns"] > B >= b["rtt_ns"] for a, b in ps),
            right_only_late=sum(b["rtt_ns"] > B >= a["rtt_ns"] for a, b in ps),
            both_late=sum(a["rtt_ns"] > B and b["rtt_ns"] > B for a, b in ps),
            ttt_left=side(0),
            ttt_right=side(1),
            delta_right_minus_left_ns=stats([b["rtt_ns"] - a["rtt_ns"] for a, b in ps])
            if ps
            else None,
        )

    same = [
        (a, b)
        for a, b in pairs
        if all(
            a["response"][k] == b["response"][k]
            for k in ("sims_total", "blocks", "gpu_blocks")
        )
    ]
    return dict(
        all=score(pairs),
        work_proxy_matched=score(same),
        by_lane={
            lane: score([(a, b) for a, b in same if a["lane"] == lane])
            for lane in d.GAMES
        },
    )


def compare(rows):
    groups = defaultdict(dict)
    for r in rows:
        g = groups[key(r) + (r["server"], r["traced"], r["slot"])]
        d.require(r["version"] not in g, "duplicate arm")
        g[r["version"]] = r
    pairs = []
    for g in groups.values():
        d.require(set(g) == {"before", "after"}, "missing pair")
        a, b = g["before"], g["after"]
        d.require(
            a["pass_id"] % 2 == b["pass_id"] % 2
            and abs(a["pass_id"] - b["pass_id"]) == 2,
            "pass",
        )
        pairs.append((a, b))

    return costs(pairs)


def main():
    d.require(
        os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and not os.getenv("QUARTZ_V12_BLOCK_LOG"),
        "CPU only",
    )
    pin = json.loads((DATA / "crossover.json").read_text())
    raw = BASE / "crossover/tmpbn5sm7_t/joined.jsonl"
    ref = BASE / "tactical/gpu/pairs.jsonl"
    d.require(
        d.digest(raw) == pin["joined"]
        and d.digest(ref) == pin["reference"]
        and d.digest(d.BUILT) == pin["binaries"][1]
        and d.digest(d.BIN) == d.BINARY,
        "inputs",
    )
    rows = read_jsonl(raw)
    hist = summary(rows, [r for r in read_jsonl(ref) if r["clock"] == "wall"])
    d.require(all(v == pin[k] for k, v in hist.items()), "original metrics")
    traced = [r for r in rows if r["traced"]]
    d.require(
        all(sum(r["parts"].values()) == r["rtt_ns"] for r in traced), "signed costs"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    out = d.Path(tempfile.mkdtemp(dir=OUT))
    print(out, flush=True)
    report = dict(
        **d.DEV,
        joined=pin["joined"],
        binary=pin["binaries"][1],
        rules=d.BINARY,
        source=d.digest(d.Path(__file__)),
        before_after=compare(rows),
        quartz_fixed=costs(controller_pairs(rows)),
        historical=bound(traced),
    )
    report["cpu"] = cpu(rows, out)
    report["rules_probe"] = witnesses(rows, out)
    report["files"] = {p.name: d.digest(p) for p in out.iterdir()}
    (out / "link.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["rules_probe"])


if __name__ == "__main__":
    main()
