"""Integrated native frozen Origin100 readout with explicit reference fallback."""
from paths101 import *
import live95 as old
import neural100
import time

ARMS = ("PAID_PRIOR", "PC_ADD", "PC_JOINT")
NATIVE = RUN / "mcts_native101"

class NativeResident(old.SequentialResident):
    def __init__(self, ev, bin=None):
        super().__init__(ev, bin=bin or NATIVE)
        self._reference_models101 = read(P100 / "NN_MODELS100.json")
        self._compiled101 = {}
        self._models_object101 = None

    def paid(self, h, seed, arm, ctx, models=None, audit=False,
             full_variance=False, reference=False):
        assert arm in ARMS and seed in (41, 101, 211)
        if models is not None and models is not self._models_object101:
            assert models == self._reference_models101, "native101 requires frozen Origin100 models"
            self._models_object101 = models
        t = time.perf_counter_ns()
        c = time.process_time_ns()
        clk = time.clock_gettime_ns(self.clock)
        n = self.ev.rows
        wi, wo = self.wire_in, self.wire_out
        q = dict(cmd="research_gomoku7_origin76", history=h.copy(), cap=16,
                 quartz=True, cache=True, allocation=3, history_encoding=True,
                 prefix87=True, geom89_seed=seed, compact90=True,
                 readout101_id=ARMS.index(arm), readout101_audit=bool(audit),
                 readout101_full_variance=bool(full_variance),
                 readout101_reference=bool(reference))
        self.send(q)
        calls = 0
        fallback = []
        while True:
            r = self.read()
            if r.get("type") == "k47_eval":
                calls += 1
                assert r["id"] == calls
                self.evaluate(r, h)
            elif r.get("type") == "readout101_mid":
                assert r["history"] == h and r["physical"] == calls == self.ev.rows - n
                if r["basego"] is None:
                    go, base = old.base_decision(r, seed, ctx)
                else:
                    go, base = r["basego"], r["base"]
                base = int(base)
                if go:
                    move = base
                    detail = {"reason": "baseline_continue", "extra_calls": 0}
                else:
                    if arm not in self._compiled101:
                        self._compiled101[arm] = neural100.compile_model(self._reference_models101[arm])
                    move, detail = neural100.select(
                        self._compiled101[arm], r, r["initial"], seed, base, True
                    )
                assert base in r["safe"] and move in r["safe"] and (r["k"] != 4 or not go)
                fallback.append(dict(k=r["k"], base=base, go=bool(go),
                                     move=int(move), reason=r["reason"], detail=detail))
                self.send(dict(cmd="readout101_choice", base=base, go=bool(go), move=int(move)))
            else:
                break
        assert "error" not in r, r
        assert r.get("compact90") is True and "partial" not in r and "allocation65" not in r
        rec = r["cache_receipt"]
        keys = [(a, b, p, tuple(m)) for a, b, p, m in rec["keys"]]
        seen, hits = set(), []
        for j, key in enumerate(keys):
            if key in seen:
                hits.append(j)
            seen.add(key)
        assert len(seen) == calls == self.ev.rows - n == rec["physical"] == r["physical_nn"]
        assert hits == rec["hit_indices"] and len(keys) == rec["logical"]
        assert r["history"] == h and r["move"] not in h
        if "readout101" in r:
            z = r["readout101"]
            tt = z["trace"]
            assert z["id"] == ARMS.index(arm) and tt
            assert [d["k"] for d in tt] == list((0, 1, 2, 4)[:len(tt)])
            assert all(d["go"] for d in tt[:-1]) and not tt[-1]["go"]
            assert r["move"] == tt[-1]["move"] == r["prefix87"]["chosen"]
            assert r["cap"] == r["visits"] == tt[-1]["k"]
            assert len(r["prefix87"]["paths"]) == r["cap"]
            assert [{k: d[k] for k in ("k", "base", "go", "move")}
                    for d in tt if not d["native"]] == [
                {k: d[k] for k in ("k", "base", "go", "move")} for d in fallback
            ]
            assert all(d["move"] == d["base"] for d in tt if d["go"])
            assert all(d["detail"].get("extra_calls", 0) == 0
                       for d in tt if isinstance(d["detail"], dict))
            if audit:
                assert len(r["prefix87"]["trace"]) == len(tt)
                assert all(d["move"] in s["safe"] for d, s in zip(tt, r["prefix87"]["trace"]))
        else:
            assert calls == 0 and not fallback and r["kind"] in ("CERTIFICATE", "PARTIAL47")
        r.update(actual_nn=calls, cpu_ns=time.process_time_ns() - c +
                 time.clock_gettime_ns(self.clock) - clk,
                 wall_ns=time.perf_counter_ns() - t,
                 wire_bytes=self.wire_in - wi, request_bytes=self.wire_out - wo,
                 fallback101=fallback, request101=q)
        return r

def nn_move(s, h, arm, seed, ctx, m, models):
    if arm not in ARMS:
        return old.nn_move(s, h, arm, seed, ctx, m)
    n = s.ev.rows
    r = s.paid(h, seed, arm, ctx, models=models)
    assert s.ev.rows - n == r["actual_nn"]
    return dict(move=int(r["move"]), calls=r["actual_nn"], visits=r.get("visits", 0),
                cap=r["cap"], route=r["kind"], arm=arm, history=h.copy(),
                cpu_ns=r["cpu_ns"], wall_ns=r["wall_ns"],
                trace=r.get("readout101", {}).get("trace", []), receipt=r,
                request=r["request101"])
