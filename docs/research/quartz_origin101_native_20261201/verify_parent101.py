"""Concrete pre-freeze tests of weight semantics and serial timing adapter."""
from paths101 import *
import weights101 as w, timing101 as t, copy, math, gzip, time
import live95 as old, native101
def run():
    s=read(D/"MATHHARNESS101.json");original=copy.deepcopy(s)
    nnarms=t.native101.ARMS
    aa={"lanes":{}}
    for lane,arms in [("NN",["COMPACT_GEOM",*nnarms]),("RAPFI",["D100","H50","D50","BROAD4"])]:
        a={"arms":{}}
        for k,arm in enumerate(arms):
            a["arms"][arm]={"per_family":[{"family":str(i),"net":k*.02+i*.001,"Y":0.} for i in range(16)]}
        aa["lanes"][lane]=a
    credits=w.main_update(s,aa,"synthetic-main")
    for tok in ["PAID_ALL","PREDCODING","INTERACTION"]:
        assert math.isclose(credits[tok]["mean"],.02)
        assert math.isclose(s["masses"][tok]/original["masses"][tok],math.exp(w.step(.02,16)))
    assert math.isclose(credits["GUARD_REUSE"]["mean"],-.02)
    for tok in set(original["masses"])-set(credits):
        assert s["masses"][tok]==original["masses"][tok]
    multi={"lanes":{}}
    for lane in original["multigame100_proposal"]["lanes"]:
        multi["lanes"][lane]={"arms":{"D100":{"families":[{"family":str(i)} for i in range(8)]}},"contrasts":{}}
        for arm in ["H50","D50","BROAD4"]:
            bd={"H50":[.1,.2],"D50":[-.3,-.1],"BROAD4":[-.2,.1]}[arm]
            multi["lanes"][lane]["contrasts"][arm+"-D100"]={"families":[{"utility_delta_bounds":bd} for i in range(8)]}
    out=w.multi_update(s,multi,"synthetic-multi")
    for q in out.values():
        assert q["signals"]["D100"]["mean"]==0
        assert q["signals"]["H50"]["mean"]==.1
        assert q["signals"]["D50"]["mean"]==-.1
        assert q["signals"]["BROAD4"]["mean"]==0
    b=w.bank(s["masses"])
    assert len(b)==13 and sum(b.values())==16384 and all(v>0 for v in b.values())
    assert read(D/"MATHHARNESS101.json")==original
    _,m,_=old.load();models=read(P100/"NN_MODELS100.json")
    with gzip.open(RUN/"theory101/NN_CONTEXTS101.jsonl.gz","rt") as f:q=json.loads(next(f))
    seed=int(q["seed"]);h=q["s"]["history"];rows=[]
    with native101.NativeResident(old.load_eval(seed)) as srv:
        ctx=old.nn_setup()
        for mode in t.MODES:
            r=t.one(srv,h,"PAID_PRIOR",seed,ctx,m,models,mode);rows.append(dict(mode=mode,**r))
    assert all(r["signature"]==rows[0]["signature"] for r in rows)
    records=[]
    for arm in t.native101.ARMS:
        for family in ["a","b","c"]:
            for mode in t.MODES:
                v=2_000_000 if mode=="PYTHON" else 1_000_000
                records.append(dict(arm=arm,stratum="synthetic",family=family,mode=mode,
                    cpu_ns=v,wall_ns=v,wire_in=100,signature={"calls":1},
                    fallbacks=0,quadratics=1,screened=0,auxiliary_quadratics=0))
    ss=t.stats(records,dict(arms=list(t.native101.ARMS),seed=101,bootstrap_draws=128))
    for x in ss.values():
        y=x["contrasts"]["NATIVE_LAZY-PYTHON"]
        assert y["ratio_of_family_means"]==.5 and y["probability_lower_cpu"]==1.
    result=dict(status="passed",weight_cases="16family paired signals; conservative censorbounds; no filemutation; bank13sum16384",
        timing_adapter_queries=4,timing_physical_calls=sum(r["signature"]["calls"] for r in rows),
        timing_parity_mismatches=0,timing_statistics="known constant paired ratio .5 reproduced",
        code={p:sha(D/p) for p in ["weights101.py","timing101.py","verify_parent101.py"]},
        timing_receipts=rows)
    write(RUN/"PARENT_TEST101.json",result)
    write(D/"PARENT_TEST101.json",dict(file=str(RUN/"PARENT_TEST101.json"),sha256=sha(RUN/"PARENT_TEST101.json"),
        status="passed",timing_adapter_queries=4,timing_physical_calls=result["timing_physical_calls"]))
    print("PARENT_TEST101_PASS",result["timing_physical_calls"],flush=True)
if __name__=="__main__":run()
