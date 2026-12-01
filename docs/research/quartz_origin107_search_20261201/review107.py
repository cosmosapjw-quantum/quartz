"""Independent arithmetic and provenance review of frozen actual game receipts."""
from paths107 import *
import collections as C,gzip,statistics as st,subprocess,math

def raw(name):
    z=read(D/name);out=[]
    for f in z["files"]:
        assert sha(f["file"])==f["sha256"]
        out += [(f,g) for g in map(json.loads,gzip.open(f["file"],"rt"))]
    return z,out
def main():
    lock,rows=raw("DISCOVERY_LOCK107.json");ct=C.Counter();nom=C.defaultdict(C.Counter);fs=set();ex=C.defaultdict(C.Counter)
    for _,q in rows:
        j=q["job"];assert j["family"] not in fs;fs.add(j["family"])
        h=j["history"];ct.update(roots=1,root_calls=q["receipt"]["actual_nn"]);ex[j["stratum"]]["roots"]+=1
        if "nominees" not in q:
            ex[j["stratum"]]["bypass"]+=int(q["receipt"]["kind"] in ("CERTIFICATE","PARTIAL47"));continue
        ex[j["stratum"]]["eligible"]+=1;ct["eligible"]+=1
        base=q["base_candidates"];b=base[0];snap=q["snapshot"];safe=set(snap["safe"]);bd={a:u for a,l,u in snap["bounds"]};gs=q["continuations"]
        Y={};COST={};U={}
        for a,g in gs.items():
            a=int(a);hh=h+[a];own=0;ct["games"]+=1;actor=1-2*(len(h)%2);assert actor==g["actor"]
            for r in g["rows"]:
                assert r["history"]==hh and r["move"] not in hh and r["calls"]==r["receipt"]["physical_nn"]
                assert r["side"]==1-2*(len(hh)%2)
                hh.append(r["move"]);ct["continuation_calls"]+=r["calls"]
                if r["side"]==actor:own+=r["calls"]
            assert hh==g["history"] and own==g["own_calls"]
            Y[a]=actor*g["winner"];COST[a]=own;U[a]=Y[a]-.01*own
        m=max(U[a] for a in base)
        for cap,z in q["nominees"].items():
            a=z["move"];k=z["actual_nn"];assert z["history"]==h and a not in h and k==z["cache_receipt"]["physical"]<=int(cap)+1
            ct["nomination_calls"]+=k;n=nom[cap];n["count"]+=1;n["calls"]+=k
            if a not in safe or bd[a]<=-1:
                n["invalid"]+=1;a=b;g=0.
            elif a in base:n["duplicate"]+=1;g=0.
            else:
                n["novel"]+=1;g=max(U[a]-m,0.);n["payoff_improved"]+=int(Y[a]>max(Y[v] for v in base))
            n["gross"]+=g;n["follow"]+=U[a]-U[b]-.01*k;n["net"]+=g-.01*k
    assert dict(ct)==lock["counts"]
    aud=read(D/"DISCOVERY_AUDIT107.json")
    for cap,n in nom.items():
        x=aud["summary"][cap]
        for k in ("invalid","duplicate","novel","payoff_improved"):assert n[k]==x[k]
        for k,v in (("gross",n["gross"]),("net",n["net"]),("follow_net",n["follow"]),("calls",n["calls"])):assert math.isclose(v/n["count"],x[k],abs_tol=1e-12)
    z,rr=raw("MULTILOCK107.json");groups=C.defaultdict(dict);count=C.Counter();lane_savings={}
    for f,g in rr:
        lane=f["lane"];i=g["job"]["id"];key=i,g["arm"],g["color"];assert key not in groups[lane];groups[lane][key]=g
        count.update(games=1,moves=len(g["rows"]),calls=sum(v["receipt"]["calls"] for v in g["rows"]),terminal=int(g["terminal"]),censored=int(not g["terminal"]))
    assert count["games"]==70 and count["calls"]==26880
    early=0;paired=0
    for lane,gg in groups.items():
        saved=0;pairs=0
        for (i,a,c),f in gg.items():
            if a!="IFULL50":continue
            e=gg[i,"SEQ50",c];assert f["history"]==e["history"] and f["terminal"]==e["terminal"] and f["returns"]==e["returns"]
            for x,y in zip(f["rows"],e["rows"]):
                assert x["h"]==y["h"] and x["player"]==y["player"]
                u=x["receipt"];v=y["receipt"];assert u["move"]==v["move"]
                d=u["calls"]-v["calls"]
                if x["player"]==c:
                    assert 0<=d<=2;saved+=d;paired+=1
                    if v.get("resident100",{}).get("early"):
                        early+=1
                        assert u["resident100"]["step_calls"][:len(v["resident100"]["step_calls"])]==v["resident100"]["step_calls"]
                        assert d==sum(u["resident100"]["step_calls"][len(v["resident100"]["step_calls"]):])
                    else:assert d==0
                else:assert d==0
            pairs+=1
        assert pairs==4;lane_savings[lane]=saved
    assert sum(lane_savings.values())==33
    z,rr=raw("RAPFILOCK107.json");gg={(g["job"]["id"],g["arm"],g["color"]):g for _,g in rr};rap=C.Counter();parts=[]
    for _,g in rr:rap.update(games=1,moves=len(g["rows"]),calls=sum(x["calls"] for x in g["rows"]))
    assert rap["games"]==10 and rap["calls"]==12938
    for (i,a,c),f in gg.items():
        if a!="SEQ64":continue
        e=gg[i,"SKIP64",c];p=0;split=None
        for j,(x,y) in enumerate(zip(f["rows"],e["rows"])):
            assert x["history"]==y["history"] and x["side"]==y["side"]
            if x["side"]==c:p+=y["calls"]-x["calls"]
            if x["move"]!=y["move"]:
                split=j;break
        total=sum(x["calls"] for x in e["rows"] if x["side"]==c)-sum(x["calls"] for x in f["rows"] if x["side"]==c)
        same=f["history"]==e["history"]
        assert same==(split is None)
        if same:assert total==p
        parts.append(dict(family=i,color=c,same_history=same,first_divergence_row=split,common_prefix_delta_including_divergence=p,suffix_delta=total-p,total_delta=total,seq_moves=len(f["rows"]),skip_moves=len(e["rows"]),payoff_delta=c*(e["winner"]-f["winner"])))
    assert len(parts)==4 and sum(x["total_delta"] for x in parts)==199 and sum(x["same_history"] for x in parts)==1
    for f,h in read(D/"ARENA_FREEZE107.json")["files"].items():assert sha(f)==h
    for k,h in read(D/"SOURCE107.json")["original_blobs"].items():assert hashlib.sha256(subprocess.check_output(["git","show",k],cwd=ROOT)).hexdigest()==h
    w=read(D/"MATHHARNESS107.json");ids=w["origin107_updates"];assert len(ids)==3 and len(set(ids))==3 and all(sum(e["id"]==i for e in w["evidence"])==1 for i in ids)
    assert len(w["bank"])==15 and sum(w["bank"].values())==16384
    r=dict(development=dict(counts=dict(ct),strata=ex,nominees=nom),generic=dict(counts=dict(count),saved_by_lane=lane_savings,matched_own_rows=paired,early_rows=early),rapfi=dict(counts=dict(rap),pairs=parts,common_prefix_delta=sum(x["common_prefix_delta_including_divergence"] for x in parts),suffix_delta=sum(x["suffix_delta"] for x in parts),total_delta=199),freeze_files=338,shards=19,scope="Independent arithmetic on immutable receipts; full rule/terminal replay performed separately at C06/C07. No new games or independent native subagent review.")
    write(D/"REVIEW107.json",r);print(json.dumps(r),flush=True)
if __name__=="__main__":main()
