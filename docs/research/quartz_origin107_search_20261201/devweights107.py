from paths107 import *
from weights100 import proposal
from collections import Counter
def main():
    w=read(D/"MATHHARNESS107.json");assert w["history"][-1]["stage"]=="107:C05"
    a=read(D/"DISCOVERY_AUDIT107.json");m=read(D/"MUTATIONS107.json")
    assert not a["gate_pass"]
    eid="107:development:"+sha(D/"DISCOVERY_LOCK107.json")
    assert eid not in {r["id"] for r in w["evidence"]}
    def key(p):return str(p["cap"])+":"+p["gate"]
    cnt=Counter(key(p) for p in m["draws"] if "cap" in p)
    prior={"STOP":1.,**{key(p):float(max(1,cnt[key(p)])) for p in a["phenotypes"]}}
    sig={"STOP":dict(mean=0.,families=32,source="fixed parent")}
    for p in a["phenotypes"]:
        k=key(p);sig[k]=dict(mean=p["net_vs_parent"],families=32,eligible_purchases=p["buy"],scope="Development forced-action actual labels; cost charged; not online strength")
    w["search107_proposal"]=proposal(prior,sig,eid)
    w["search107_proposal"]["scope"]="Development candidate-search mutation priority only; not independent game strength or global operator credit."
    w["evidence"].append(dict(id=eid,credits={},before=w["masses"].copy(),after=w["masses"].copy(),scope="Development proposal update only. New forced continuation labels, no fresh online NN strength."))
    w["origin107_updates"].append(eid)
    write(D/"MATHHARNESS107.json",w)
    write(D/"DEV_WEIGHT107.json",dict(id=eid,search=w["search107_proposal"],global_bank_unchanged=w["bank"],gate="all paid candidate sources fail; no NN fresh paid arm; held-out eight families unused"))
    print("DEV_WEIGHT107",w["search107_proposal"]["probabilities"],flush=True)
if __name__=="__main__":main()
