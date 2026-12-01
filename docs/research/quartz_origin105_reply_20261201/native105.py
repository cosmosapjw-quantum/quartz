"""Actual parent stop callback, separate from legacy readout."""
from paths105 import *
import native101,live95 as old,neural100,bridge91,time
from unittest.mock import patch
ARMS=native101.ARMS
P100=D.parent/"quartz_origin100_divergent_20261201"
BIN=RUN/"mcts_native105"
class Native105(native101.NativeResident):
    def __init__(self,ev,bin=None):
        (RUN/"native").mkdir(exist_ok=True)
        with patch.object(bridge91,"T",RUN/"native"),patch.object(bridge91.native58,"T",RUN/"native"):
            super().__init__(ev,bin=bin or BIN)
    def send(self, obj):
        if getattr(self, "_capture105", None) is not None and obj.get("cmd")=="k47_eval_reply":
            self._capture105.append(obj.copy())
        return super().send(obj)
    def anchored(self, h, seed, ctx, controller):
        self._capture105=[]
        arm="PAID_PRIOR"; models=None; audit=True; full_variance=False; reference=False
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
                 readout101_reference=bool(reference),anchor103=True,reply105=True)
        self.send(q)
        calls = 0
        fallback = []
        initial = observed = choice = final = None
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
            elif r.get("type") == "anchor103_mid":
                assert initial is None and r["k"]==0 and r["physical"]==calls==1 and r["history"]==h
                initial=r; b,rival=r["pair"]
                assert b!=rival and all(a in r["safe"] for a in r["pair"])
                choice=controller.initial(r)
                assert set(choice)==({"buy"} if choice["buy"] else {"buy","move"})
                assert choice["buy"] or choice["move"] in r["pair"]
                self.send(dict(cmd="anchor103_choice",**choice))
            elif r.get("type") == "anchor103_observed":
                assert initial is not None and observed is None and choice["buy"]
                observed=r
                assert r["pair"]==initial["pair"] and r["history"]==h and r["physical"]==calls
                assert [v["action"] for v in r["visits"]]==r["pair"]
                assert all(v["before"]==[0,0.] and v["after"]==[1,v["root_return"]] and -1<=v["root_return"]<=1
                           and v["path"]==[v["action"]] for v in r["visits"])
                assert len(r["replies105"])==2
                assert calls==1+sum(v["physical"] for v in r["visits"]+r["replies105"])<=5
                final=controller.observe(r)
                assert final in r["pair"]
                self.send(dict(cmd="anchor103_readout",move=final))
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
            assert r["move"] == r["prefix87"]["chosen"]
            if initial is None:
                assert "anchor103" not in r and r["move"]==tt[-1]["move"] and r["cap"]==r["visits"]==tt[-1]["k"]
            else:
                z103=r["anchor103"]
                assert tt[-1]["k"]==0 and tt[-1]["move"]==z103["parent"]==initial["pair"][0]
                assert z103["pair"]==initial["pair"] and z103["chosen"]==r["move"]
                assert z103["physical_before"]==1 and z103["physical_after"]==calls
                assert z103["bought"]==choice["buy"]
                if choice["buy"]:
                    assert r["visits"]==r["cap"]==2+sum(v["status"]=="observed" for v in observed["replies105"]) and r["move"]==final
                    assert z103["visits"]==observed["visits"] and z103["replies105"]==observed["replies105"]
                else:
                    assert r["visits"]==r["cap"]==0 and calls==1 and observed is None
                    assert r["move"]==choice["move"] and z103["visits"]==[]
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
                 fallback101=fallback, request101=q, initial103=initial, observed103=observed, choice103=choice, model103=getattr(controller,"trace",None),evaluations105=self._capture105)
        self._capture105=None
        return r
