"""C06 fixed-root verification of the resident protocol with the three frozen NNs."""
import gzip
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

from paths102 import D, P101, ROOT, RUN, read, sha, write
from native102 import NATIVE, Native102, request102
import live95 as old
import native101
import torch


OUT = RUN / "native"
ACTIVE = [6, 24, 20, 27]    # preserved Origin101 active fixture
UNSAFE = [8, 40, 30, 37, 0]  # preserved Origin101 active fixture with unsafe legal moves
PROOF = [0, 7, 1, 8, 2, 15]  # black wins immediately at 3


class Tracer(Native102):
    """Keep wire values for an oracle independent of the Rust step/edge receipts."""
    def __init__(self, ev, bin=None):
        self.evals = []
        super().__init__(ev, bin)

    def send(self, q):
        if q.get("cmd") == "k47_eval_reply":
            self.evals[-1]["reply_value"] = q["value"]
        super().send(q)

    def evaluate(self, r, h):
        self.evals.append({k:r[k] for k in ("id", "a", "b", "p", "recent_moves")})
        super().evaluate(r, h)


def eligible(s):
    bounds = {a:(l,u) for a,l,u,*_ in s["bounds"]}
    return [a for a, n, w, p in sorted(s["edges"], key=lambda e:(-e[3],e[0]))
            if a in s["safe"] and bounds[a][0] < bounds[a][1]]


def fixed_controller(cap):
    pair = []
    def callback(s):
        if not pair:
            pair.extend(eligible(s)[:2])
            assert len(pair) == 2
        return {"actions":pair.copy()} if s["k"] < cap else {"move":pair[0]}
    return callback


def checked_oracle(r, wire):
    assert len(wire) == r["actual_nn"] and wire[0]["recent_moves"] == []
    bypath = {tuple(v["recent_moves"]):v for v in wire}
    errors = []
    for b in r["batches102"]:
        for v in b["visits"]:
            path = v["path"]
            assert len(path) == 1 + b["k_before"] // 2  # revisit probes extend the resident child
            assert v["physical"] == v["logical"] == 1 and not v["terminal"]
            leaf = bypath[tuple(path)]
            assert leaf["p"] == (-1)**(len(r["history"]) + len(path))
            expected = (-1)**len(path) * leaf["reply_value"]
            # Rust's JSON-to-f64 conversion is part of the wire boundary.
            # Track binary64 parsing error separately from exact stored edge arithmetic.
            err = abs(expected - v["root_return"])
            assert err <= 2 * math.ulp(expected), (expected, v)
            errors.append(err)
    return errors


def invalid_request(s, name, q):
    start = s.ev.rows
    s.send(q)
    r = s.read()
    assert "error" in r and "type" not in r and s.ev.rows == start, (name, r)
    return dict(name=name, request=q, error=r["error"], calls=0)


def invalid_choice(s, history, name, choose, at=0):
    start = s.ev.rows
    q = request102(history, 41, 2)
    s.send(q)
    choice = None
    while True:
        r = s.read()
        if r.get("type") == "k47_eval":
            assert choice is None, (name, "invalid batch mutated a root edge before rejection")
            s.evaluate(r, history)
        elif r.get("type") == "information102_mid":
            if r["k"] < at:
                s.send(dict(cmd="information102_choice", actions=eligible(r)[:2]))
            else:
                assert r["k"] == at and choice is None
                choice = choose(r)
                before = s.ev.rows
                s.send(dict(cmd="information102_choice", **choice))
        else:
            assert "error" in r and choice is not None and s.ev.rows == before, (name,r,choice)
            return dict(name=name, history=history, bad_choice=choice, k=at, error=r["error"],
                        calls_before_rejection=before-start, calls_after_invalid_choice=0)


def invalid_cases(s):
    q = request102(ACTIVE, 41, 2)
    seq = dict(teacher=False, retention=False, buy=[[0.0]*20]*3, retain=[[0.0]*20]*3)
    variants = [
        ("cap0", {"information102":{"max_visits":0}}), ("cap1", {"information102":{"max_visits":1}}),
        ("cap3", {"information102":{"max_visits":3}}), ("cap6", {"information102":{"max_visits":6}}),
        ("missing_budget", {"information102":{}}), ("null", {"information102":None}),
        ("unknown", {"information102":{"max_visits":2,"other":0}}),
        ("teacher91", {"teacher91":True}), ("seq92", {"seq92":seq}), ("seq93", {"seq93_id":0}),
        ("options96", {"options96_id":0}), ("readout101", {"readout101_id":0}),
        ("readout_flag", {"readout101_reference":True}), ("compact", {"compact90":False}),
        ("cache", {"cache":False}), ("quartz", {"quartz":False}), ("allocation", {"allocation":2}),
        ("prefix", {"prefix87":False}), ("encoding", {"history_encoding":False}),
        ("endpoint", {"cmd":"research_gomoku7_origin75"}),
    ]
    rows = [invalid_request(s, label, dict(q, **delta)) for label,delta in variants]
    cases = [
        ("duplicate", ACTIVE, lambda x: {"actions":[eligible(x)[0]]*2}, 0),
        ("illegal_second", ACTIVE, lambda x: {"actions":[eligible(x)[0],ACTIVE[0]]}, 0),
        ("unsafe_second", UNSAFE, lambda x: {"actions":[eligible(x)[0],next(e[0] for e in x["edges"] if e[0] not in x["safe"])]}, 0),
        ("unsafe_stop", UNSAFE, lambda x: {"move":next(e[0] for e in x["edges"] if e[0] not in x["safe"])}, 0),
        ("overspend", ACTIVE, lambda x: {"actions":eligible(x)[:2]}, 2),
        ("one_action", ACTIVE, lambda x: {"actions":eligible(x)[:1]}, 0),
        ("three_actions", ACTIVE, lambda x: {"actions":eligible(x)[:3]}, 0),
        ("both", ACTIVE, lambda x: {"actions":eligible(x)[:2],"move":x["incumbent"]}, 0),
    ]
    rows.extend(invalid_choice(s, history, label, callback, at) for label,history,callback,at in cases)
    return rows


def main():
    start = time.monotonic()
    assert sys.flags.optimize == 0
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    ctx = old.nn_setup()
    models = read(P101/"PLAN101.json")["models"]
    results, invalid, sample_errors = [], [], []
    raw = OUT/"TRACERS102.jsonl.gz"
    assert not raw.exists() and not (D/"NATIVE_VERIFY102.json").exists()
    with gzip.open(raw.with_suffix(".partial"), "wt", compresslevel=3) as f:
        for seed in (41,101,211):
            model = models[str(seed)]
            assert sha(model["path"]) == model["sha256"]
            # One immutable checkpoint model per sequential pair of server processes.
            ev = old.load_eval(seed)
            with Tracer(ev) as s, Native102(ev,bin=native101.NATIVE) as baseline:
                if seed == 41:
                    invalid = invalid_cases(s)
                proof = s.information(PROOF,seed,lambda _: (_ for _ in ()).throw(AssertionError("proof callback")))
                assert proof["actual_nn"] == proof["visits"] == 0 and proof["move"] == 3
                f.write(json.dumps({"seed":seed,"case":"proof","receipt":proof})+"\n")
                first = []
                for count in (0,2,4):
                    s.evals.clear()
                    r = s.information(ACTIVE,seed,fixed_controller(count),max_visits=4 if count==4 else 2)
                    assert r["visits"] == count and r["actual_nn"] == count+1
                    assert [x["k"] for x in r["snapshots102"]] == list(range(0,count+1,2))
                    errors = checked_oracle(r,s.evals)
                    sample_errors.extend(errors)
                    if count==2:
                        first = r["batches102"][0]
                    if count==4:
                        assert r["batches102"][0] == first
                        assert r["batches102"][1]["actions"] == first["actions"]
                    f.write(json.dumps(dict(seed=seed, case=f"k{count}", receipt=r, wire=s.evals))+"\n")
                    results.append(dict(seed=seed, case=f"k{count}", calls=r["actual_nn"],
                                        visits=r["visits"], max_abs_wire_error=max(errors,default=0)))
                for arm in ("PAID_PRIOR","B32"):
                    def old_query(client):
                        if arm == "B32":
                            return client.search(ACTIVE,False)
                        return client.paid(ACTIVE,seed,arm,ctx,audit=True)
                    a,b = old_query(baseline),old_query(s)
                    keys = ("history","move","cap","visits","kind","votes","cache_receipt",
                            "actual_nn","terminal_leaves","prefix87","readout101","geom89")
                    assert all(a.get(k)==b.get(k) for k in keys), (seed,arm)
                    if arm=="PAID_PRIOR":
                        k0 = b["prefix87"]["trace"][0]
                        assert all(k0[k]==r["snapshots102"][0][k] for k in
                                   ("history","safe","edges","geometry","bounds","incumbent","logical","physical"))
                    results.append(dict(seed=seed,case=arm,move=b["move"],calls=b["actual_nn"]))
                    f.write(json.dumps(dict(seed=seed,case=arm,reference=a,current=b))+"\n")
                f.flush()
    raw.with_suffix(".partial").rename(raw)
    write(OUT/"INVALID102.json", invalid)
    red = read(OUT/"RED_UNSUPPORTED102.json")
    assert red["evals"]==0 and red["sha256"]==sha(native101.NATIVE)
    result = dict(status="implementation-verified", rows=results, proof_cases=3,
                  invalid_configurations=20, invalid_callbacks=len(invalid)-20,
                  binary_sha256=sha(NATIVE), old_binary_sha256=red["sha256"],
                  models=models, direct_root_returns_checked=len(sample_errors),
                  max_abs_wire_error=max(sample_errors), same_pair_first_batch_matches=3,
                  python=sys.version, executable=sys.executable, platform=platform.platform(),
                  torch=str(torch.__version__), threads=[torch.get_num_threads(),torch.get_num_interop_threads()],
                  elapsed_seconds=time.monotonic()-start, cwd=os.getcwd(),
                  raw=str(raw), raw_sha256=sha(raw), red_sha256=sha(OUT/"RED_UNSUPPORTED102.json"),
                  invalid_sha256=sha(OUT/"INVALID102.json"), files={str(p.relative_to(ROOT)):sha(p)
                  for p in [D/"native102.py",Path(__file__).resolve(),ROOT/"src/mcts_server/info102.rs",
                            ROOT/"src/mcts_server/k47_nn.rs"]},
                  scope="Fixed historical/constructed roots; implementation evidence only.")
    write(D/"NATIVE_VERIFY102.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
