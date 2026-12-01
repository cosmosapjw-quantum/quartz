"""Deterministic dev and fresh opening plans, no payoff-conditioned selection."""
from paths106 import *
from data106 import load
import fit_neural100 as fit,live95 as old
import random,gzip,collections
def main():
    oldrows,matched=load();fs={r["family"] for r in oldrows};bs=set();sources={}
    dev,prov=fit.data();fs.update(read(ORIG/"docs/research/quartz_origin100_divergent_20261201/TRAIN_FAMILIES100.json")["families"])
    def add(h):
        if isinstance(h,list) and len(h)>=4 and all(type(x) is int and 0<=x<49 for x in h) and len(set(h))==len(h):
            fs.add(fit.canonical(h));bs.add(tuple(old.family(h)))
    for q in dev:add(q["history"])
    for r in oldrows:add(r["h"])
    for f in sorted(ORIG.glob("docs/research/quartz_*/PLAN*.json"))+sorted(ORIG.glob("docs/research/quartz_*/NN_PLAN*.json")):
        z=read(f)
        if not isinstance(z,dict):continue
        jobs=z.get("jobs",[]);jobs=[j for v in jobs.values() if isinstance(v,list) for j in v] if isinstance(jobs,dict) else jobs
        n=len(fs),len(bs)
        for j in (jobs if isinstance(jobs,list) else [])+z.get("nn",[]):
            if isinstance(j,dict):add(j.get("opening",j.get("history",j.get("h",[]))))
        if n!=(len(fs),len(bs)):sources[str(f)]=sha(f)
    for l in ["NN_LOCK103.json"]:
        for f in read(P103/l)["files"]:
            assert sha(f["file"])==f["sha256"];sources[f["file"]]=f["sha256"]
            for g in map(json.loads,gzip.open(f["file"],"rt")):
                add(g["job"]["opening"])
                for r in g["rows"]:add(r["history"])
    prior=len(fs);rng=random.Random(2026120110601);jobs=[];reject=collections.Counter()
    for i in range(40):
        kind="DEV" if i<32 else "ARENA";length=(4,6,8,10)[i%4] if kind=="DEV" else (4 if i<36 else 10)
        while True:
            h=rng.sample(range(49),length)
            if any(old.outcome(h[:k]) is not None for k in range(1,len(h)+1)):reject["terminal"]+=1;continue
            f=fit.canonical(h);b=tuple(old.family(h))
            if f in fs or b in bs:reject["duplicate"]+=1;continue
            break
        fs.add(f);bs.add(b);jobs.append(dict(id=i if kind=="DEV" else i-32,history=h,opening=h,family=f,seed=(41,101,211)[i%3],stratum="early" if length<8 else "middle",split=kind,color_order=rng.sample([-1,1],2)))
    assert len({j["family"] for j in jobs})==40
    write(D/"NNPLAN106.json",dict(dev=jobs[:32],arena=jobs[32:],models=read(P103/"NN_PLAN103.json")["models"],prior_families=prior,sources=sources,rejects=dict(reject),scope="No payoff selection. Conservative history/board exclusions for known historical roots and plans; 32 dev and 8 distinct fresh families."))
    print("NNPLAN106",prior,dict(reject),flush=True)
if __name__=="__main__":main()
