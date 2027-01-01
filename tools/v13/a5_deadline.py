"""Measure a serial CUDA stream. Recycle only idle captured graphs after a timeout."""

from contextlib import ExitStack, closing
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import os
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic_ns as clock, sleep
from unittest.mock import patch

from . import a4_fault as fault, alpha_runtime as rt

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "docs/research/quartz-alpha4-20270101/rows.json"
PIN = "f1f75deead2010d4519c2ebd70ce9f412f1908bd350e44923dce1a0dfd9b20d3"
ARMS = ("plain", "reload", "reuse")
LATE = (5, 15)
GAMES = ("chess", "hex5")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def panel(game):
    if game == "chess":
        line = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3 c6b8 d2d4".split()
        return [(line[:i], None) for i in range(20)]
    require(game == "hex5", "unsupported panel")
    data = [
        x
        for x in json.loads(ROWS.read_bytes())
        if x["lane"] == game and x["role"] == "eval"
    ][:10]
    require(len(data) == 10, "panel changed")
    return [(data[0]["moves"][:i], None) for i in range(10)] + [
        (x["moves"], x["bounds"]) for x in data
    ]


def regret(action, bounds, legal):
    if bounds is None:
        return None
    q = {
        i: lo
        for i, lo, hi in bounds
        if type(i) is type(lo) is type(hi) is int and lo == hi and lo in (-1, 0, 1)
    }
    require(
        len(q) == len(bounds) and set(q) == set(legal) and action in q,
        "uncertified decision",
    )
    return max(q.values()) - q[action]


def audit_frames(records, sizes):
    ids = [(x["conn_epoch"], x["call_seq"]) for x in records]
    require(len(ids) == len(set(ids)), "duplicate frame")
    require(
        all(
            x["phase"] in ("worker_batch_item", "worker_expired_skip") for x in records
        ),
        "phase",
    )
    require(all(type(n) is int and n >= 0 for n in sizes), "invalid physical rows")
    require(
        [x["n_rows"] for x in records if x["phase"] == "worker_batch_item"] == sizes,
        "physical ledger",
    )
    return sum(sizes)


def recycle(arm, reason, alive, retired):
    require(not alive and retired, "session not quiescent")
    return arm == "reuse" and reason in ("timeout", "late")


class Session:
    """Single owner. The only reusable object is the fully synchronized evaluator."""

    def __init__(self, root, game, arm):
        require(arm in ARMS, "arm")
        self.game = game
        self.arm = arm
        self.binary, self.bid = rt.check_file(root, "bin/mcts_demo")
        self.path, self.mid = rt.check_file(root, "weights/TR.pt")
        require(self.mid == PIN, "weight pin")
        self.obs, self.oid = rt.check_file(root, "weights/" + rt.FAMILY[game] + ".bin")
        self.worker = None
        self.generations = []
        self.stack = ExitStack()
        self.client = None

    def open(self):
        import torch
        from .worker_v13 import SocketGpuServerV13, DEFAULT_BATCH_TIERS_173
        from .a3_worker import Captured

        require(self.client is None, "session active")
        start = clock()
        cached = self.worker is not None
        if not cached:
            with torch.inference_mode():
                self.worker = Captured(
                    rt.network(self.path, True),
                    self.game,
                    rt.probe(self.binary, self.game),
                    batch_tiers=DEFAULT_BATCH_TIERS_173,
                )
        trace = []

        class Meter(SocketGpuServerV13):
            def _trace(self, x):
                trace.append(x)

        sock = Path(self.stack.enter_context(TemporaryDirectory())) / "s"
        self.server = self.stack.enter_context(
            closing(Meter(self.worker, str(sock), int(self.mid[:16], 16), self.mid))
        )
        self.client = self.stack.enter_context(
            closing(rt.PersistentServerV13(self.binary, env=rt.ENV))
        )
        cfg = self.client.send(
            dict(
                cmd="configure_prod",
                lane=self.game,
                gpu_spec="bin_io_fast_unix:" + str(sock),
                observer_path=str(self.obs),
                evaluator_path=str(self.path),
                require_evaluator=True,
                clear_cache=True,
            )
        )["response"]
        require(
            cfg.get("configured")
            and cfg["evaluator_sha256"] == self.mid
            and cfg["observer_sha256"] == self.oid,
            "configuration",
        )
        warm = rt.request(self.game, [], False, "off", 8533999, False)
        warm.update(require_evaluator=True, virtual_clock_blocks=1)
        check = self.client.send(warm)["response"]
        require(
            check.get("evaluator_loaded") and check["evaluator_sha256"] == self.mid,
            "warm",
        )
        self.generations.append(
            dict(
                pid=self.client.proc.pid,
                cached=cached,
                setup_ns=clock() - start,
                trace=trace,
                warm_frames=len(trace),
                witness=sha256(
                    json.dumps(
                        [
                            check["chosen_idx"],
                            check["visit_probs"],
                            check["root_value"],
                            check["gpu_blocks"],
                        ],
                        allow_nan=False,
                    ).encode()
                ).hexdigest(),
            )
        )

    def retire(self, reason):
        import torch

        start = clock()
        last = self.generations[-1]
        client, self.client = self.client, None
        srv, self.server = self.server, None
        worker, self.worker = self.worker, None
        self.stack.close()
        keep = recycle(
            self.arm, reason, srv._thread.is_alive(), client.proc.poll() is not None
        )
        torch.cuda.synchronize()
        last["physical"] = audit_frames(last["trace"], srv.batch_sizes)
        if keep:
            self.worker = worker
        last["reason"] = reason
        last["closed_ns"] = clock() - start

    def move(self, probe, moves, seed, delay=False):
        if self.client is None:
            self.open()
        q = rt.request(self.game, moves, True, "off", seed, False)
        require(
            self.client.send(dict(cmd="configure_prod", clear_cache=True))[
                "response"
            ].get("configured"),
            "clear",
        )

        def inject(c, wire, cutoff):
            c._write_all_deadline(wire, cutoff)
            sleep(0.012)
            raise TimeoutError("late delivery")

        with ExitStack() as scope:
            if delay:
                require(self.arm != "plain", "no injection on plain")
                scope.enter_context(patch.object(fault, "_exchange", inject))
            start = clock()
            legal = None if self.arm == "plain" else probe.read(self.game, moves)
            split = clock()
            if legal is None:
                r = self.client.send(q)["response"]
                out = dict(
                    action=r["chosen_idx"],
                    response=r,
                    fallback=False,
                    reason=None,
                    restart=False,
                    submitted=True,
                )
            else:
                out = fault.guarded(
                    self.client, q, legal, started_ns=start, expected_evaluator=self.mid
                )
            end = clock()
        r = out["response"]
        if r is not None:
            require(
                r.get("evaluator_loaded")
                and r.get("evaluator_sha256") == self.mid
                and r.get("observer_sha256") == self.oid,
                "stale response",
            )
        require(
            not delay or (out["restart"] and r is None and out["reason"] == "timeout"),
            "fault not isolated",
        )
        return dict(
            pid=self.client.proc.pid,
            generation=len(self.generations),
            start=start,
            returned=end,
            probe_ns=split - start,
            ns=end - start,
            action=out["action"],
            response=r is not None,
            logical=r["gpu_blocks"] if r else None,
            reason=out["reason"],
            restart=out["restart"],
            submitted=out["submitted"],
            delay=delay,
            seed=seed,
        )


def run(root, game, arm, i):
    cases = panel(game)
    srv = Session(root, game, arm)
    rows = []
    with srv.stack, fault.LegalProbe(srv.binary) as p:
        legal = [p.read(game, m) for m, _ in cases]
        start = clock()
        for j, (moves, bounds) in enumerate(cases):
            row = srv.move(
                p, moves, 8500000 + 100 * i + j, arm != "plain" and j in LATE
            )
            row["gap"] = row["returned"] - (rows[-1]["returned"] if rows else start)
            rows.append(row)
            if row["restart"]:
                srv.retire(row["reason"])
        if srv.client is not None:
            srv.retire("end")
    for row, (_, bounds), actions in zip(rows, cases, legal, strict=True):
        require(row["action"] in actions, "illegal")
        row["regret"] = regret(row["action"], bounds, actions)
    return dict(
        game=game,
        arm=arm,
        rep=i,
        rows=rows,
        sessions=srv.generations,
        binary=srv.bid,
        weights=srv.mid,
        observer=srv.oid,
        elapsed_ns=clock() - start,
    )


def validate(s):
    rows = s["rows"]
    generation = 1
    require(len(rows) == 20, "panel size")
    sessions = s["sessions"]
    require(
        s["arm"] in ARMS and s["rep"] in (0, 1) and s["weights"] == PIN,
        "wrong weights or arm",
    )
    require(len(set(g["pid"] for g in sessions)) == len(sessions), "old process")
    for k, g in enumerate(sessions):
        require(
            g["cached"]
            == (k > 0 and recycle(s["arm"], sessions[k - 1]["reason"], False, True)),
            "cache policy",
        )
        require(
            g["warm_frames"] > 0 and len(g["trace"]) >= g["warm_frames"], "no warmup"
        )
        require(
            audit_frames(
                g["trace"],
                [x["n_rows"] for x in g["trace"] if x["phase"] == "worker_batch_item"],
            )
            == g["physical"],
            "counter",
        )
        require(g["witness"] == sessions[0]["witness"], "warm replay divergence")
    for j, r in enumerate(rows):
        g = s["sessions"][generation - 1]
        require(g["pid"] == r["pid"] and r["generation"] == generation, "generation")
        require(
            r["seed"] == 8500000 + 100 * s["rep"] + j
            and r["delay"] == (s["arm"] != "plain" and j in LATE),
            "schedule",
        )
        require(
            r["response"] == (r["reason"] is None)
            and (not r["restart"] or not r["response"]),
            "poisoned",
        )
        if j:
            require(
                r["returned"] - rows[j - 1]["returned"] == r["gap"]
                and r["gap"] >= r["ns"],
                "recovery interval",
            )
        require(
            r["ns"] == r["returned"] - r["start"] and 0 <= r["probe_ns"] <= r["ns"],
            "client clock",
        )
        require(
            not r["delay"]
            or (r["restart"] and r["reason"] == "timeout" and r["submitted"]),
            "fault",
        )
        if r["restart"]:
            require(g["reason"] == r["reason"], "restart mismatch")
            generation += 1
    require(
        generation - int(rows[-1]["restart"]) == len(s["sessions"]), "extra generation"
    )


def summary(runs):
    for s in runs:
        validate(s)

    def stat(xs):
        return dict(
            n=len(xs),
            median_ms=median(xs) / 1e6,
            p99_ms=sorted(xs)[ceil(len(xs) * 0.99) - 1] / 1e6,
            over=sum(x > 8000000 for x in xs),
        )

    group = [r for s in runs for r in s["rows"]]
    gens = [g for s in runs for g in s["sessions"]]
    reg = [r["regret"] for r in group if r["regret"] is not None]
    faults = [s["rows"][j + 1] for s in runs for j in LATE]
    normal = [r for r in group if not r["delay"]]
    common = [r for s in runs for i, r in enumerate(s["rows"]) if i not in LATE]
    require(len({g["witness"] for g in gens}) == 1, "stream replay mismatch")
    return dict(
        client=stat([r["ns"] for r in normal]),
        common=stat([r["ns"] for r in common]),
        common_exact_total=sum(r["regret"] for r in common if r["regret"] is not None)
        if reg
        else None,
        common_exact_n=sum(r["regret"] is not None for r in common),
        common_accepted=sum(r["response"] for r in common),
        witness=gens[0]["witness"],
        probe=stat([r["probe_ns"] for r in normal]),
        search_response=stat([r["ns"] - r["probe_ns"] for r in normal]),
        fallback=sum(not r["response"] for r in normal),
        forced=len(group) - len(normal),
        all_replies=stat([r["gap"] for s in runs for r in s["rows"][1:]]),
        first=stat([s["rows"][0]["gap"] for s in runs]),
        after=stat([r["gap"] for r in faults]),
        after_accepted=sum(r["response"] for r in faults),
        closed=stat([g["closed_ns"] for g in gens]),
        setups=len(gens),
        reused=sum(g["cached"] for g in gens),
        physical_with_warm=sum(g["physical"] for g in gens),
        physical=sum(
            sum(x.get("n_rows", 0) for x in g["trace"][g["warm_frames"] :])
            for g in gens
        ),
        exact_n=len(reg),
        regret_total=sum(reg) if reg else None,
        elapsed_ms=sum(s["elapsed_ns"] for s in runs) / 1e6,
    )


def main():
    import argparse
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.28)
    a.out.mkdir()
    runs = []
    for i in range(2):
        for game in GAMES:
            for arm in ARMS if not i else ARMS[::-1]:
                print(i, game, arm, flush=True)
                s = run(a.root, game, arm, i)
                (a.out / f"{game}-{arm}-{i}.json").write_text(
                    json.dumps(s, indent=2) + "\n"
                )
                runs.append(s)
    for game in GAMES:
        require(
            len(
                {g["witness"] for s in runs if s["game"] == game for g in s["sessions"]}
            )
            == 1,
            "stream warm replay mismatch",
        )
    report = dict(
        cpus=sorted(os.sched_getaffinity(0)),
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        panel=sha256(ROWS.read_bytes()).hexdigest(),
        GPU=torch.cuda.get_device_name(),
        weights=PIN,
        binary=runs[0]["binary"],
        results={
            g: {
                a: summary([s for s in runs if s["game"] == g and s["arm"] == a])
                for a in ARMS
            }
            for g in GAMES
        },
        raw={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(a.out.glob("*.json"))
        },
    )
    (a.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
