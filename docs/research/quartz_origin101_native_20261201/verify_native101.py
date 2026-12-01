"""Origin101 same-state native parity; historical fixtures add no strength data."""
from paths101 import *
import native101 as native
import neural100
import live95 as old
import collections as C
import gzip, subprocess, time, math

ROOTS = P100.parent.parent.parent
OLD_RUN = ROOT.parent / "quartz_origin100_divergent_run_20261201"
OUT = RUN / "native101"

def normal(r):
    return {k:r.get(k) for k in ("history","move","actual_nn","cap","visits","cache_receipt","kind","physical_nn","terminal_leaves")}

def compare(a,b,where):
    assert normal(a)==normal(b),(where,normal(a),normal(b))
    ap=a.get("prefix87",{}).get("paths")
    bp=b.get("prefix87",{}).get("paths")
    if ap is None:
        tr=a.get("prefix87",{}).get("trace",[])
        ap=tr[-1]["paths"] if tr else None
    assert ap==bp,(where,"paths",ap,bp)

def cases():
    occurrence=[]
    contexts=set()
    files={}
    for path in sorted((OLD_RUN/"evidence").glob("NN100_*.jsonl.gz")):
        files[str(path)]=sha(path)
        for line in gzip.open(path,"rt"):
            g=json.loads(line)
            for r in g["rows"]:
                if r["arm"] not in native.ARMS:continue
                key=(g["seed"],tuple(r["history"]))
                contexts.add(key)
                occurrence.append((key,r["arm"],r))
    assert len(occurrence)==683 and len(contexts)==253
    active=sum(bool(r["receipt"].get("prefix87",{}).get("trace")) for _,_,r in occurrence)
    assert active==211
    return occurrence,contexts,files

def invalid_api():
    b=RUN/"mcts_native101"
    q=dict(cmd="research_gomoku7_origin76",history=[0,8,25,40],cap=16,quartz=True,cache=True,
           allocation=3,history_encoding=True,prefix87=True,geom89_seed=101,compact90=True)
    variants=[dict(q,readout101_id=3),dict(q,readout101_audit=True),
              dict(q,readout101_id=0,compact90=False),
              dict(q,readout101_id=0,teacher91=True),
              dict(q,readout101_id=0,options96_id=0)]
    rows=[]
    for request in variants:
        proc=subprocess.run([str(b),"--server"],input=json.dumps(request)+"\n"+json.dumps({"cmd":"quit"})+"\n",
                            capture_output=True,text=True,timeout=10)
        got=[json.loads(x) for x in proc.stdout.splitlines() if x.startswith("{")]
        assert proc.returncode==0 and len(got)==1 and "error" in got[0],(request,proc.stdout,proc.stderr)
        rows.append(dict(request=request,response=got[0],exit=proc.returncode))
    write(OUT/"INVALID101.json",rows)
    return len(rows)

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    raw=OUT/"PARITY101.jsonl.gz";summary=D/"NATIVE_VERIFY101.json"
    assert not raw.exists() and not summary.exists()
    occurrence,contexts,inputs=cases()
    plan,_,_=old.load();models=read(P100/"NN_MODELS100.json")
    assert sha(P100/"NN_MODELS100.json")==read(D/"PROJECTION101.json")["source_sha256"]
    ct=C.Counter();oldmap={};err=0.;finalmap={}
    counts=C.Counter();screen=C.Counter();max_score_delta=0.
    with gzip.open(raw.with_suffix(raw.suffix+".partial"),"wt",compresslevel=3) as f:
        for seed in (41,101,211):
            ev_old=old.load_eval(seed);ev_new=old.load_eval(seed);ctx=old.nn_setup()
            with old.SequentialResident(ev_old,bin=old.NATIVE) as ref, native.NativeResident(ev_new) as s:
                forced=False
                for _,history in sorted(x for x in contexts if x[0]==seed):
                    h=list(history)
                    for arm in native.ARMS:
                        ctl=neural100.Controller(models[arm],seed,ctx,old.base_decision)
                        a,decisions=ref.early(h,ctl)
                        z=s.paid(h,seed,arm,ctx,models=models)
                        audit=s.paid(h,seed,arm,ctx,models=models,audit=True)
                        compare(a,z,(seed,h,arm,"reference"))
                        compare(z,audit,(seed,h,arm,"audit"))
                        atr=a.get("prefix87",{}).get("trace",[])
                        assert atr==audit.get("prefix87",{}).get("trace",[]),(seed,h,arm,"fullsnap")
                        if atr:
                            tt=z["readout101"]["trace"]
                            assert [(x["k"],x["base"],x["go"]) for x in tt]==[(x["k"],x["base"],x["go"]) for x in ctl.trace]
                            assert all(x["move"] in sn["safe"] for x,sn in zip(tt,atr))
                            full=s.paid(h,seed,arm,ctx,models=models,full_variance=True)
                            compare(z,full,(seed,h,arm,"full_variance"))
                            ct["full_variance_queries"]+=1
                            ct["physical_calls"]+=full["actual_nn"]
                            if not forced:
                                forced_z=s.paid(h,seed,arm,ctx,models=models,reference=True)
                                compare(a,forced_z,(seed,h,arm,"forced_reference"))
                                assert forced_z["fallback101"]
                                ct["forced_reference_queries"]+=1
                                ct["physical_calls"]+=forced_z["actual_nn"]
                            last=tt[-1]
                            if last["native"]:
                                detail=last["detail"]
                                for k in ("quadratics","screened","auxiliary_quadratics","candidate_count"):
                                    screen[arm+":"+k]+=detail[k]
                                if "score" in ctl.trace[-1]:
                                    max_score_delta=max(max_score_delta,abs(detail["score"]-ctl.trace[-1]["score"]))
                            for x in tt:
                                counts[arm+(":native" if x["native"] else ":fallback")]+=1
                            ct["active_policy_contexts"]+=1
                        else:
                            assert "readout101" not in z and z["actual_nn"]==0
                            ct["proof_bypass_policy_contexts"]+=1
                        ct["reference_queries"]+=1;ct["compact_queries"]+=1;ct["audit_queries"]+=1
                        ct["physical_calls"]+=a["actual_nn"]+z["actual_nn"]+audit["actual_nn"]
                        key=(seed,history,arm);finalmap[key]=z
                        rec=dict(seed=seed,history=h,arm=arm,reference=a,reference_controller=ctl.trace,
                                 compact=z,audit=audit)
                        f.write(json.dumps(rec,separators=(",",":"),allow_nan=False)+"\n")
                    if atr:forced=True
                    f.flush()
                assert ev_old.rows==ref.checked and ev_new.rows==s.checked
            print("NATIVE101_SEED",seed,dict(ct),flush=True)
    raw.with_suffix(raw.suffix+".partial").rename(raw)
    for key,arm,row in occurrence:
        z=finalmap[(key[0],key[1],arm)]
        compare(row["receipt"],z,(key,arm,"historical"))
        assert row["move"]==z["move"] and row["calls"]==z["actual_nn"]
        ct["historical_occurrences_covered"]+=1
    ct["invalid_requests"]=invalid_api()
    # This counterexample is why native code never substitutes scaled rounding.
    x=6.5e-12
    assert round(x,12)!=round(x*1e12)/1e12
    result=dict(status="implementation-verified",counts=dict(ct),stage_counts=dict(counts),
                scorer_counts=dict(screen),max_native_vs_python_selected_score_error=max_score_delta,
                unique_contexts=len(contexts),historical_active_occurrences=211,historical_proof_bypass_occurrences=472,
                raw_sha256=sha(raw),input_files=inputs,reference_binary=str(old.NATIVE),
                reference_binary_sha256=sha(old.NATIVE),native_binary_sha256=sha(RUN/"mcts_native101"),
                module_sha256=sha(D/"native101.py"),verification_source_sha256=sha(Path(__file__)),
                source_projection_sha256=sha(D/"PROJECTED101.json"),seconds=time.monotonic()-start,
                checks=["all683historical candidate actor occurrences mapped to live native queries",
                        "all253uniquecontexts x3frozenheads compared with live Python reference and native audited path",
                        "full audit prefix snapshots exactly preserved",
                        "same GEOM continuation/base, finalreadout, physical/cache/visit/path identity",
                        "fullvariance and forcedreference same decisions/calls","invalid request rejection",
                        "Python round12 counterexample retained"],
                limits=["Historical replay is implementation evidence only; no new game/weight credit.",
                        "1e-10 fallback margin is workload checked, not a universal feature/libm roundoff enclosure.",
                        "Live parity includes all253historical uniquecontexts and threeheads; not all possible game states."])
    write(summary,result);write(OUT/"NATIVE_VERIFY101.json",result)
    print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
