"""Synthetic-prior protocol coverage of native GEOM/reference fallbacks."""
from paths101 import *
import neural100, native101 as n, live95 as old
import subprocess, collections as C, gzip

def trial(binary, mode, arm, native, models, ctx):
    p=subprocess.Popen([str(binary),"--server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    def send(q):
        p.stdin.write(json.dumps(q,allow_nan=False)+"\n");p.stdin.flush()
    q=dict(cmd="research_gomoku7_origin76",history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True)
    if native:q.update(geom89_seed=101,compact90=True,readout101_id=n.ARMS.index(arm),readout101_audit=True)
    send(q);calls=0;events=[];ctl=neural100.Controller(models[arm],101,ctx,old.base_decision)
    compiled=neural100.compile_model(models[arm])
    while True:
        line=p.stdout.readline();assert line,("EOF",p.poll())
        r=json.loads(line)
        if r.get("type")=="k47_eval":
            calls+=1;sz=len(r["legal"])
            pri=[1/sz]*sz if mode=="uniform" else [1.]+[0.]*(sz-1)
            send(dict(cmd="k47_eval_reply",id=r["id"],a=r["a"],b=r["b"],p=r["p"],prior=pri,value=.1))
        elif r.get("type")=="prefix87_mid":
            go,a=ctl(r);send(dict(cmd="prefix87_choice",go=bool(go),move=int(a)))
        elif r.get("type")=="readout101_mid":
            go,base=old.base_decision(r,101,ctx) if r["basego"] is None else (r["basego"],r["base"])
            a=base if go else neural100.select(compiled,r,r["initial"],101,base)
            events.append(dict(reason=r["reason"],k=r["k"],base=int(base),move=int(a),go=bool(go)))
            send(dict(cmd="readout101_choice",base=int(base),move=int(a),go=bool(go)))
        else:break
    send(dict(cmd="quit"));code=p.wait(timeout=10);stderr=p.stderr.read()
    assert code==0 and "error" not in r,(r,stderr)
    return dict(receipt=r,callbacks=events,synthetic_calls=calls,stderr=stderr,exit=code)

def main():
    models=read(P100/"NN_MODELS100.json");ctx=old.nn_setup();ct=C.Counter();rows=[]
    for mode in ("uniform","sparse"):
        for arm in n.ARMS:
            a=trial(old.NATIVE,mode,arm,False,models,ctx)
            z=trial(n.NATIVE,mode,arm,True,models,ctx)
            for key in ("history","move","cap","visits","physical_nn","cache_receipt","kind","prefix87"):
                if key=="prefix87":
                    assert a["receipt"][key]["trace"]==z["receipt"][key]["trace"]
                    assert a["receipt"][key]["chosen"]==z["receipt"][key]["chosen"]
                else:assert a["receipt"].get(key)==z["receipt"].get(key),(mode,arm,key)
            assert a["synthetic_calls"]==z["synthetic_calls"]
            ct.update(x["reason"] for x in z["callbacks"])
            rows.append(dict(mode=mode,arm=arm,reference=a,native=z))
    assert ct["GEOM_REFERENCE"]>0,ct
    out=RUN/"native101/BOUNDARY101.jsonl.gz"
    with gzip.open(out,"wt") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"))+"\n")
    summary=dict(status="implementation-verified",synthetic_queries=12,counts=dict(ct),
                 raw_sha256=sha(out),source_sha256=sha(Path(__file__)),
                 scope="Synthetic evaluator protocol/fallback parity; zero games and zero physical neural network calls.")
    write(D/"BOUNDARY101.json",summary);print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
