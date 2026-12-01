from paths106 import *
import random,collections
def generate():
    state=read(D/"MATHHARNESS106.json");plan=read(P104/"NEXT_PLAN104.json");assert state["masses"]==plan["mutation_mass_inputs"]
    slots=plan["mutation_slots"];assert sum(slots.values())==64 and set(slots)==set(state["bank"])
    rng=random.Random(1062026);features=["CORE","FISH","PAID_ALL","INTERACTION"];risks=["MEAN","NET_LCB","DIAG_LCB","ENTROPIC"];bw=["SHORT","ALL"]
    cfg=lambda f,r,t,p:dict(feature=f,risk=r,T=.5 if t=="SHORT" else 2.,alpha=p)
    proposals=[];configs={}
    def choose(xs):return rng.choices(xs,weights=[state["masses"][a] for a in xs])[0]
    for gene,n in slots.items():
        for _ in range(n):
            if gene not in features+risks+bw+["HURDLE"]:
                proposals.append(dict(gene=gene,role="preserved for acquisition or external exact certificate",executed_free=False));continue
            f=gene if gene in features else choose(features);r=gene if gene in risks else choose(risks);t=gene if gene in bw else choose(bw)
            p=.1 if gene=="HURDLE" else .25
            x=cfg(f,r,t,p);k=json.dumps(x,sort_keys=True)
            configs[k]=x;proposals.append(dict(gene=gene,config=x,executed_free=True))
    # Explicit unmutated comparator, not sampled credit.
    x=cfg("CORE","MEAN","ALL",.25);configs[json.dumps(x,sort_keys=True)]=x
    configs={f"H{i:02d}":v for i,v in enumerate(configs.values())}
    out=dict(weight_sha=sha(D/"MATHHARNESS106.json"),slot_source=sha(P104/"NEXT_PLAN104.json"),slots=slots,proposals=proposals,configs=configs,scope="Actual weighted draws from inherited proposal mass; semantic motifs repurposed to hurdle feature/risk/bandwidth. Inactive genes not fabricated as executed free fits.")
    write(D/"MUTATIONS106.json",out);print("MUTATIONS106",len(configs),sum(p["executed_free"] for p in proposals),flush=True)
if __name__=="__main__":generate()
