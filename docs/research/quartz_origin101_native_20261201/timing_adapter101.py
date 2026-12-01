"""Postfreeze receipt-shape normalization for the fixed Origin101 timing experiment.

No frozen source or timing estimand is modified. The reference timing/call/decision
values are already measured before this adapter fills the missing compact path view.
"""
from paths101 import *
import timing101 as timing
import shutil

def install():
    frozen=read(D/"ARENA_FREEZE101.json")["files"]
    for name in ["timing101.py","TIMING_PLAN101.json"]:
        assert sha(D/name)==frozen[str(D/name)]
    original=timing.reference.nn_move
    def normalized_reference(*args,**kwargs):
        z=original(*args,**kwargs)
        p=z["receipt"].get("prefix87")
        if p is not None and "paths" not in p:
            snapshots=p["trace"]
            assert snapshots
            paths=snapshots[-1]["paths"]
            assert len(paths)==z["visits"]
            p["paths"]=paths
        return z
    timing.reference.nn_move=normalized_reference

def provenance():
    return dict(adapter_file=str(Path(__file__)),adapter_sha256=sha(Path(__file__)),
        frozen_source_sha256=sha(D/"timing101.py"),
        frozen_plan_sha256=sha(D/"TIMING_PLAN101.json"),
        change="Normalize full callback paths from prefix87.trace[-1].paths when compact prefix87.paths is absent.",
        measurement_scope="Normalization runs after original reference CPU/wall values were measured; no timing values, decisions, calls or cache are altered.",
        selection_scope="Same112contexts/3heads/4modes/2repetitions; no new games or selected timing cases.")

def selftest():
    import live95 as old, native101
    _,m,_=old.load();models=read(P100/"NN_MODELS100.json")
    proof=read(D/"PLAN101.json")["nn"][16]["opening"]
    tests=[]
    with native101.NativeResident(old.load_eval(41)) as s:
        ctx=old.nn_setup()
        for h,visits in [([6,24,20,27],1),(proof,0)]:
            rr=[dict(mode=mode,**timing.one(s,h,"PAID_PRIOR",41,ctx,m,models,mode))
                for mode in timing.MODES]
            assert all(r["signature"]==rr[0]["signature"] for r in rr)
            assert rr[0]["signature"]["visits"]==visits
            assert len(rr[0]["signature"]["paths"])==visits
            tests.append(dict(history=h,rows=rr))
    target=RUN/"timing101";target.mkdir(exist_ok=True)
    shutil.copy2(D/"timing101.py",target/"frozen_timing101.py")
    write(target/"ADAPTER_TEST101.json",dict(status="passed",provenance=provenance(),tests=tests,
        physical_calls=sum(r["signature"]["calls"] for x in tests for r in x["rows"])))
    write(D/"TIMING_EXECUTION_ADAPTER101.json",dict(status="selftest-passed",**provenance(),
        test_file=str(target/"ADAPTER_TEST101.json"),test_sha256=sha(target/"ADAPTER_TEST101.json"),
        original_source_copy_sha256=sha(target/"frozen_timing101.py")))
    print("TIMING_ADAPTER101_SELFTEST",[(x["rows"][0]["signature"]["cap"],
        x["rows"][0]["signature"]["paths"]) for x in tests],flush=True)

def run():
    assert read(D/"TIMING_EXECUTION_ADAPTER101.json")["adapter_sha256"]==sha(Path(__file__))
    timing.run()
    # Bind the exact execution adapter into the result and its zero-strength cost ledger.
    result=read(D/"TIMING101.json")
    result["execution_adapter"]=provenance()
    write(D/"TIMING101.json",result)
    wp=D/"MATHHARNESS101.json";s=read(wp)
    s["measured_cost101"]["evidence"]=sha(D/"TIMING101.json")
    s["measured_cost101"]["execution_adapter"]=sha(Path(__file__))
    write(wp,s)
    print("TIMING_ADAPTER101_COMPLETE",sha(D/"TIMING101.json"),flush=True)

if __name__=="__main__":
    install()
    if sys.argv[1]=="selftest":selftest()
    else:
        assert sys.argv[1]=="run"
        run()
