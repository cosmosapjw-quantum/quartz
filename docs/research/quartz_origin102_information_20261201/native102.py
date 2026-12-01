"""Origin102 opt-in information actions on one resident root and evaluator cache."""
import time
from unittest.mock import patch

from paths102 import RUN
from native101 import NativeResident
import bridge91


NATIVE = RUN / "mcts_native102"


def request102(history, seed, max_visits):
    return dict(cmd="research_gomoku7_origin76", history=list(history), cap=16,
                quartz=True, cache=True, allocation=3, history_encoding=True,
                prefix87=True, geom89_seed=seed, compact90=True,
                information102={"max_visits": max_visits})


def check_batch(previous, current, requested):
    batch = current["last_batch"]
    assert batch["actions"] == requested and len(set(requested)) == 2
    assert batch["k_before"] == previous["k"] and batch["k_after"] == current["k"]
    assert current["k"] == previous["k"] + 2 and len(batch["visits"]) == 2
    assert all(previous[key] == current[key] for key in ("safe", "geometry", "bounds"))
    bounds = {a: (l, u) for a, l, u, *_ in current["bounds"]}
    before = {e[0]: e[1:] for e in previous["edges"]}
    after = {e[0]: e[1:] for e in current["edges"]}
    assert before.keys() == after.keys()
    assert all(before[a] == after[a] for a in before.keys() - set(requested))
    logical, physical = previous["logical"], previous["physical"]
    assert current["paths"][:-2] == previous["paths"] and current["steps"][:-2] == previous["steps"]
    for a, v, path, step in zip(requested, batch["visits"], current["paths"][-2:], current["steps"][-2:]):
        assert a == v["action"] == path[0] and path == v["path"]
        assert a in current["safe"] and bounds[a][0] < bounds[a][1]
        n, w, p = before[a]
        value = v["root_return"]
        assert -1 <= value <= 1 and v["before"] == [n, w]
        assert v["after"] == [n + 1, w + value] and after[a] == [*v["after"], p]
        assert v["logical"] == 1 - v["terminal"]
        assert 0 <= v["physical"] <= v["logical"] and v["cache_hits"] == v["logical"] - v["physical"]
        logical += v["logical"]
        physical += v["physical"]
        assert step == [a, value, v["terminal"], logical, physical]
    assert batch["logical"] == logical - previous["logical"] and logical == current["logical"]
    assert batch["physical"] == physical - previous["physical"] and physical == current["physical"]
    assert batch["cache_hits"] == batch["logical"] - batch["physical"]


class Native102(NativeResident):
    def __init__(self, ev, bin=None):
        # The inherited subprocess launcher opens its stderr under bridge91.T.
        # Keep the launch-time destination within the current run.
        with patch.object(bridge91, "T", RUN / "native"), patch.object(bridge91.native58, "T", RUN / "native"):
            super().__init__(ev, bin=bin or NATIVE)

    def information(self, h, seed, controller, max_visits=2):
        if seed not in (41, 101, 211) or type(max_visits) is not int or max_visits not in (2, 4):
            raise ValueError("invalid checkpoint or information102 budget")
        wall_start = time.perf_counter_ns()
        cpu_start = time.process_time_ns() + time.clock_gettime_ns(self.clock)
        rows_start, wire_in, wire_out = self.ev.rows, self.wire_in, self.wire_out
        q = request102(h, seed, max_visits)
        self.send(q)
        snapshots, trace = [], []
        calls = 0
        while True:
            r = self.read()
            if r.get("type") == "k47_eval":
                calls += 1
                assert r["id"] == calls
                self.evaluate(r, h)
            elif r.get("type") == "information102_mid":
                assert r["history"] == h and r["physical"] == calls == self.ev.rows - rows_start
                assert r["k"] == 2 * len(snapshots) <= r["max_visits"] == max_visits
                assert len(r["steps"]) == len(r["paths"]) == sum(e[1] for e in r["edges"]) == r["k"]
                if snapshots:
                    check_batch(snapshots[-1], r, trace[-1]["actions"])
                else:
                    assert r["last_batch"] is None and r["logical"] == r["physical"] == 1
                snapshots.append(r)
                try:
                    choice = controller(r)
                    if set(choice) not in ({"move"}, {"actions"}):
                        raise ValueError("information102 requires move or actions")
                    self.send(dict(cmd="information102_choice", **choice))
                except Exception:
                    # Release the in-flight request so another call on this process can proceed.
                    self.send({"cmd": "information102_abort"})
                    assert "error" in self.read()
                    raise
                trace.append(dict(k=r["k"], **choice))
            else:
                break
        if "error" in r:
            raise ValueError(r["error"])
        assert r["compact90"] and r["history"] == h and 0 <= r["move"] < 49 and r["move"] not in h
        cache = r["cache_receipt"]
        seen, hits = set(), []
        for i, (a, b, side, recent) in enumerate(cache["keys"]):
            key = a, b, side, tuple(recent)
            if key in seen:
                hits.append(i)
            seen.add(key)
        assert len(seen) == calls == self.ev.rows - rows_start == cache["physical"] == r["physical_nn"]
        assert hits == cache["hit_indices"] and len(hits) == cache["hits"]
        assert len(cache["keys"]) == cache["logical"] == calls + len(hits)
        batches = [s["last_batch"] for s in snapshots[1:]]
        if snapshots:
            last = snapshots[-1]
            assert r["information102"] == dict(max_visits=max_visits, chosen=r["move"], batches=batches)
            assert r["cap"] == r["visits"] == last["k"] and r["move"] == trace[-1]["move"]
            assert r["move"] in last["safe"] and cache["logical"] == last["logical"]
        else:
            assert calls == 0 and r["kind"] in ("CERTIFICATE", "PARTIAL47")
        r.update(actual_nn=calls, cpu_ns=time.process_time_ns()+time.clock_gettime_ns(self.clock)-cpu_start,
                 wall_ns=time.perf_counter_ns()-wall_start, wire_bytes=self.wire_in-wire_in,
                 request_bytes=self.wire_out-wire_out, request102=q, snapshots102=snapshots,
                 batches102=batches, controllertrace102=trace)
        return r
