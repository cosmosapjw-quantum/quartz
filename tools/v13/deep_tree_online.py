"""P1-E2. A single live root sees no other state before spending its suffix."""

from collections import deque, Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import socket
import tempfile
import time

import numpy as np
from . import deep_tree as t
from . import fusion_value as v
from . import dev_replay as d
from .dev_equal import Meter

AREA = t.AREA / "p1e2"
CONTROL = t.AREA / "p1e/tmpsdrtyps5"


def opportunity(samples, horizon):
    x = np.asarray(samples, dtype=float)
    d.require(
        x.ndim == 1 and len(x) > 0 and np.isfinite(x).all() and horizon > 0,
        "invalid calibration",
    )
    cut = np.zeros((horizon + 1, horizon + 1))
    prev = np.zeros(1)
    for n in range(1, horizon + 1):
        new = np.zeros(n + 1)
        new[n] = n * x.mean()
        cut[n, 1:n] = np.diff(prev)
        if n >= 2:
            new[1:n] = np.maximum(prev[1:, None], prev[:-1, None] + x).mean(1)
        prev = new
    return cut


def buy(n, b, score, cut):
    d.require(
        0 <= b <= n and 1 <= n < len(cut) and np.isfinite(score),
        "infeasible suffix allocation",
    )
    if b == 0 or b == n:
        return b == n
    c = cut[n, b]
    return bool(score > c or (score == c and 2 * b >= n))


def score(row, goal, bank, nn):
    x = v.features(row)
    p = nn[v.index(x)]
    if goal == "first":
        s = 0.0
    elif goal == "margin":
        a, b = sorted(
            [q for _, q in row["short"]["visit_probs"]] + [0.0], reverse=True
        )[:2]
        s = b - a
    else:
        s = bank.quote(x, p)[goal]
    return s, p if goal.startswith("neural") else bank.forecast(x)


class Policy:
    def __init__(self, goal, cal, nn):
        d.require(goal in v.KEYS and len(cal) == 84, "wrong panel")
        self.goal = goal
        self.bank = v.Gain()
        for r in cal:
            self.bank.release(v.features(r), v.changed(r), v.delta(r))
        self.nn = nn
        self.cut = opportunity([score(r, goal, self.bank, nn)[0] for r in cal], 84)
        self.waiting = deque()
        self.i = 0
        self.b = 42

    def decide(self, row):
        d.require("long" not in row and self.i < 84, "one live prefix only")
        while self.waiting and self.waiting[0][0] <= self.i:
            _, p, y = self.waiting.popleft()
            self.bank.update(p, y)
        s, p = score(row, self.goal, self.bank, self.nn)
        n = 84 - self.i
        return dict(
            i=self.i,
            b=self.b,
            score=s,
            q=p.tolist(),
            buy=buy(n, self.b, s, self.cut),
            forced=self.b in (0, n),
            cutoff=None if self.b in (0, n) else float(self.cut[n, self.b]),
            observed=self.bank.n,
        )

    def publish(self, w, row, a):
        d.require(w["i"] == self.i and w["b"] == self.b, "out of order")
        if w["buy"]:
            self.waiting.append(
                (
                    2 * (self.i // 2 + 2),
                    np.asarray(w["q"]),
                    row["short"]["chosen_idx"] != a["chosen_idx"],
                )
            )
            self.b -= 1
        else:
            d.require(t.same(a, row["short"]), "unfunded suffix")
        self.i += 1


def bind_serial(listener, path):
    listener.bind(path)
    listener.listen(1)
    listener.settimeout(6)


def visit(sess, listener, pool, row, policy, trace, tag):
    sess._reset_game(sess.rc_srv)
    req = d.request(t.LANE, row["moves"], d.A, row["seed"], True, "virtual")
    future = pool.submit(t.measure, sess.rc_srv, sess.rc_gs, req)
    with listener.accept()[0] as channel:
        channel.settimeout(4)
        with channel.makefile("rb") as f:
            prefix = json.loads(f.readline(8192))
            t.verify_prefix(prefix, row)
            current = dict(row, short=prefix)
            start = time.perf_counter_ns()
            w = policy.decide(current)
            elapsed = time.perf_counter_ns() - start
            t.log(trace, dict(tag=tag, prefix=prefix, ticket=w, decide_ns=elapsed))
            channel.sendall(b"1" if w["buy"] else b"0")
    got = future.result()
    z = got["response"]
    d.require(
        z["observer_sha256"] == sess.obs_sha
        and z["evaluator_sha256"] == sess.ckpt_sha
        and z["controller_mode"] == d.A
        and z["clock"] == "virtual"
        and z["chosen_idx"] in row["legal"],
        "wrong endpoint",
    )
    d.require(
        z["blocks"] == (10 if w["buy"] else 2)
        and z["gpu_blocks"] > 0
        and z["sims_total"] == 16 * z["blocks"],
        "budget drift",
    )
    actual = dict(work=got["work"], rtt_ns=got["rtt_ns"], **{k: z[k] for k in t.FIELDS})
    policy.publish(w, current, actual)
    t.log(trace, dict(tag=tag, actual=actual))


def audit(path, cal, test, nn):
    src = json.loads((CONTROL / "tree.json").read_text())
    ref = CONTROL / "frozen.jsonl"
    d.require(d.digest(ref) == src["frozen"], "reference drift")
    control = iter(map(json.loads, ref.read_text().splitlines()))
    raw = iter(map(json.loads, path.read_text().splitlines()))
    out = []
    work = {m: Counter() for m in v.KEYS}
    for k in range(8):
        policy = {m: Policy(m, cal, nn) for m in v.KEYS}
        total = {m: 0 for m in v.KEYS}
        picked = {m: [] for m in v.KEYS}
        forced = {m: [] for m in v.KEYS}
        changes = []
        short_sum = 0
        for i in range(84):
            if i % 2 == 0:
                pair = next(control)
                d.require(
                    pair["tag"] == [k, i // 2]
                    and pair["rows"] == t.cases(test, k, i // 2),
                    "lookup",
                )
            row = pair["rows"][i % 2]
            pre = pair["short"][i % 2]
            long = pair["long"][i % 2]
            r0 = v.ttt_regret(row["moves"], pre["chosen_idx"])
            short_sum += r0
            changes.append(r0 - v.ttt_regret(row["moves"], long["chosen_idx"]))
            for m in t.order(k, i):
                x, y = next(raw), next(raw)
                d.require(
                    x["tag"] == y["tag"] == [k, i, m]
                    and t.same(x["prefix"], pre)
                    and "actual" not in x,
                    "prefix alignment",
                )
                c = policy[m]
                u = dict(row, short=x["prefix"])
                w = c.decide(u)
                d.require(w == x["ticket"], "ticket drift")
                a = y["actual"]
                target = long if w["buy"] else pre
                d.require(
                    t.same(a, target) and a["work"] == target["work"], "endpoint drift"
                )
                total[m] += v.ttt_regret(row["moves"], a["chosen_idx"])
                picked[m].append(int(w["buy"]))
                if w["forced"]:
                    forced[m].append(i)
                work[m].update(
                    real_rows=a["work"]["real_rows"],
                    slots=a["work"]["slots"],
                    uniform_rows=a["work"]["uniform_rows"],
                    calls=len(a["work"]["requests"]),
                    sims=a["sims_total"],
                )
                c.publish(w, u, a)
        total["oracle"] = short_sum - sum(sorted(changes, reverse=True)[:42])
        total["all_short"] = short_sum
        total["all_long"] = short_sum - sum(changes)
        d.require(
            picked["first"] == [1, 0] * 42
            and all(sum(seq) == 42 for seq in picked.values()),
            "quota",
        )
        d.require(
            total["first"] == src["results"][k]["regret"]["first"], "baseline drift"
        )
        out.append(dict(k=k, regret=total, picks=picked, forced=forced))
    d.require(
        next(raw, None) is None
        and next(control, None) is None
        and all(w["sims"] == 64512 and w["uniform_rows"] == 0 for w in work.values()),
        "incorrect totals",
    )
    return dict(
        results=out,
        work=work,
        totals={m: sum(a["regret"][m] for a in out) for m in out[0]["regret"]},
        forced={m: sum(len(a["forced"][m]) for a in out) for m in v.KEYS},
        reference=src["frozen"],
    )


def main():
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    source = t.check_patch()
    model = d.MODELS["Gen2-174"]
    obs = "obs_lofgo_no_tictactoe_plastic_ctm.bin"
    inv = d.load_assets()
    nn, head = v.lookup()
    x = v.streams(v.INPUT)[t.LANE]
    cal, test = x[::2], x[1::2]
    d.require(
        len(cal) == len(test) == 84
        and len({v.canonical(r["moves"]) for r in x}) == 168,
        "orbit overlap",
    )
    out = Path(tempfile.mkdtemp(dir=AREA))
    print(out, flush=True)
    shared = load_checkpoint_file(d.ASSETS / "models" / model)
    path = out / "serial.jsonl"
    start = time.perf_counter_ns()
    with tempfile.TemporaryDirectory() as td, socket.socket(socket.AF_UNIX) as listener:
        sock = str(Path(td) / "serial")
        bind_serial(listener, sock)
        with (
            closing(
                PairedArenaSession(
                    lane=t.LANE,
                    rc_bin=t.BIN,
                    ref_bin=t.BIN,
                    ref_protocol="v13",
                    ckpt_path=d.ASSETS / "models" / model,
                    obs_path=d.ASSETS / "observers" / obs,
                    shared_model=shared,
                    warmup_requests=0,
                    rc_env={"QUARTZ_TREE_PROBE": sock},
                )
            ) as sess,
            ThreadPoolExecutor(1) as pool,
            path.open("x") as f,
        ):
            d.require(
                sess.obs_sha == inv["observers"][obs]
                and sess.ckpt_sha == inv["models"][model],
                "drift",
            )
            sess.rc_gs.worker = Meter(sess.rc_gs.worker)
            for k in range(8):
                policies = {m: Policy(m, cal, nn) for m in v.KEYS}
                for i in range(84):
                    row = t.cases(test, k, i // 2)[i % 2]
                    for m in t.order(k, i):
                        visit(sess, listener, pool, row, policies[m], f, [k, i, m])
                print("serial", k, flush=True)
    elapsed = time.perf_counter_ns() - start
    report = dict(
        **d.DEV,
        base=t.BASE,
        source=d.digest(Path(__file__)),
        probe=d.digest(Path(t.__file__)),
        patch=d.digest(t.PATCH),
        kernel=source,
        binary=d.digest(t.BIN),
        observer=inv["observers"][obs],
        checkpoint=inv["models"][model],
        relation_model=head,
        input=v.RAW,
        device=torch.cuda.get_device_name(),
        serial=d.digest(path),
        elapsed_ns=elapsed,
        requests=4032,
        calibration=[r["i"] for r in cal],
        evaluation=[r["i"] for r in test],
        **audit(path, cal, test, nn),
    )
    (out / "online.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["totals"], report["work"], report["forced"])


if __name__ == "__main__":
    main()
