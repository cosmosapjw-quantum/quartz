"""Opt-in isolation for the unchanged Rapfi requests and first-query proof route."""
from paths102 import *
import gzip
import rapfi102 as r
def main():
    old=ROOT.parent/"quartz_origin101_native_run_20261201/mcts_native101"
    jobs=read(P101/"PLAN101.json")["rapfi"]
    proof=next(x for x in json.load(gzip.open(RUN/"rapfi/preflight.json.gz")) if x["calls"]==0 and x["arm"]=="SEQ100")
    j=next(v for v in jobs if proof["history"][:6]==v["opening"])
    evidence=[]
    with r.Server(r.BIN) as new,r.Server(old) as prev:
        z=r.move(new,proof["history"],j,"SEQ100")
        assert z["calls"]==z["visits"]==0
        for bad in ("bad",3,True,{}):
            q=dict(proof["request"],resident100=dict(delta=1.,guard=True,completion102=bad))
            result=new.request(q);assert "error" in result
            evidence.append(dict(invalid=bad,message=result["error"]))
        for arm in ("B128","D100","H50"):
            for j in jobs[:2]:
                a=r.move(new,j["opening"],j,arm);b=r.move(prev,j["opening"],j,arm)
                for k in ("move","calls","visits","route","request"):assert a[k]==b[k]
                for k in ("result","resident100","NN_calls","physical_nn","original_move","best"):
                    assert a["receipt"].get(k)==b["receipt"].get(k)
                evidence.append(dict(arm=arm,root=j["id"],move=a["move"],calls=a["calls"]))
    write(D/"EXTERNAL_COMPAT102.json",dict(status="PASS",legacy_sha256=sha(old),new_sha256=sha(r.BIN),first_query_proof=z["route"],
          first_query_calls=z["calls"],first_query_visits=z["visits"],checks=evidence))
    print("EXTERNAL_COMPAT102",len(evidence),z["route"],flush=True)
if __name__=="__main__":main()
