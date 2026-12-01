"""Separate raw recount and paired receipt comparison; no new evaluator queries."""
from paths106 import *
import gzip,math,statistics as st,subprocess,collections as C

def load(name):
    lock=read(D/name);rows=[]
    for x in lock["files"]:
        assert sha(x["file"])==x["sha256"]
        data=[json.loads(l) for l in gzip.open(x["file"],"rt")]
        rows.extend((x.get("lane","nn"),g) for g in data)
        if "roots" in x["counts"]:assert len(data)==x["counts"]["roots"]
        else:assert len(data)==x["counts"]["games"]
    return rows

def main():
    fr=read(D/"ARENA_FREEZE106.json")
    for p,h in fr["files"].items():assert sha(p)==h,p
    for p,h in read(D/"SOURCE106.json")["files"].items():assert sha(p)==h,p
    for k,h in read(D/"SOURCE106.json")["original_blobs"].items():
        b=subprocess.check_output(["git","show",k],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==h,k
    # Actual scoped change: research documents and drivers only, no production sources.
    paths=subprocess.check_output(["git","diff","--name-only",BASE,"HEAD"],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith(str(D.relative_to(ROOT))+"/") for p in paths)
    nn=load("NN_LOCK106.json");tac=load("TACTICAL_LOCK106.json");ext=load("RAPFILOCK106.json")+load("MULTILOCK106.json")
    assert len(nn)==168 and len(tac)==32 and len(ext)==80
    plan=read(D/"NNPLAN106.json")
    af={x["family"] for x in plan["arena"]};df={x["family"] for x in plan["dev"]}
    assert len(af)==8 and len(df)==32 and not af&df
    for name in ("FREE_MODEL106.json","TACTICAL_MODEL106.json"):
        assert not af&{r["family"] for r in read(D/name)["rows"]}
    nmap={(g["job"]["family"],g["seed"],g["arm"],g["color"]):g for _,g in nn};assert len(nmap)==168
    nn_pairs=0;nn_receipts=0
    for k,g in nmap.items():
        fam,seed,a,c=k
        if a not in ("HURDLE_R","HURDLE_T"):continue
        b=nmap[fam,seed,"PAID_PRIOR",c]
        assert g["history"]==b["history"] and g["winner"]==b["winner"] and len(g["rows"])==len(b["rows"])
        for x,y in zip(g["rows"],b["rows"]):
            assert x["history"]==y["history"] and x["move"]==y["move"] and x["calls"]==y["calls"]
            if "controller106" in x:
                assert x["controller106"]["parent"]==x["controller106"]["chosen"]==x["move"]
                nn_receipts+=1
        nn_pairs+=1
    assert nn_pairs==96
    # Separate tally of raw continuations and headroom, no model calls.
    tg=0;tc=0;roots=0;inc=[];pay=[]
    for _,g in tac:
        roots+=g["receipt"]["actual_nn"]
        if "continuations" not in g:continue
        c=g["continuations"];assert len(c)==3
        Y=[x["winner"]*x["actor"] for x in c];C0=[sum(r["calls"] for r in x["rows"] if r["side"]==x["actor"]) for x in c]
        assert C0==[x["own_calls"] for x in c]
        u=[y-.01*k for y,k in zip(Y,C0)]
        inc.append(max(u)-max(u[:2]));pay.append(max(Y)-max(Y[:2]));tg+=len(c);tc+=sum(r["calls"] for x in c for r in x["rows"])
    assert (tg,tc,roots,len(inc))==(39,1938,13,13) and math.isclose(st.mean(inc),.01/13) and sum(pay)==0
    emap={(lane,g["job"]["id"],g["arm"],g["color"]):g for lane,g in ext};assert len(emap)==80
    sums=C.Counter();pairs=0;early=0;prefix_checked=0;matches=C.Counter()
    for key,b in emap.items():
        lane,i,a,c=key
        if a!="IFULL50":continue
        g=emap[lane,i,"SEQ50",c];assert b["history"]==g["history"] and len(b["rows"])==len(g["rows"])
        assert b.get("winner")==g.get("winner") and b.get("returns")==g.get("returns")
        for x,y in zip(b["rows"],g["rows"]):
            r=x["receipt"];s=y["receipt"]
            xc=x["calls"] if lane=="rapfi" else r["calls"]
            yc=y["calls"] if lane=="rapfi" else s["calls"]
            move="best" if lane=="rapfi" else "move";assert r[move]==s[move]
            d=xc-yc;assert 0<=d<=2
            own=x["arm"]=="IFULL50";assert (y["arm"]=="SEQ50")==own
            if not own:assert d==0
            f=r.get("resident100");e=s.get("resident100")
            assert (f is None)==(e is None)
            if own and f is not None and not f.get("inactive"):
                for field in ("incumbent","rival","old","bounds","skipped","mid_stats","mid_intervals","certified_action","chosen"):
                    assert f[field]==e[field],(lane,i,field)
                n=e["forced_visits"];assert e["order"]==f["order"][:n] and e["step_calls"]==f["step_calls"][:n]
                assert d==sum(f["step_calls"][n:])
                if e["early"]:early+=1
                else:assert e["new"]==f["new"] and e["values"]==f["values"]
                prefix_checked+=1
            elif own:assert f==e and d==0
            sums[lane]+=d
        pairs+=1;matches[lane]+=1
    assert pairs==32 and sum(sums.values())==77 and all(v==4 for v in matches.values())
    audit={"rapfi":read(D/"RAPFIAUDIT106.json"),**read(D/"MULTIAUDIT106.json")["lanes"]}
    for lane in sums:assert sums[lane]==audit[lane]["saved_calls"]
    n=sum(r["calls"] for _,g in nn for r in g["rows"])
    e=sum(r["calls"] if l=="rapfi" else r["receipt"]["calls"] for l,g in ext for r in g["rows"])
    moves=sum(len(g["rows"]) for _,g in nn+ext)
    assert (n,e,moves)==(5604,63226,2238)
    w=read(D/"MATHHARNESS106.json");ids=read(D/"WEIGHT_UPDATE106.json")["ids"]
    seen=[x["id"] for x in w["evidence"]]
    assert all(seen.count(k)==1 for k in ids.values()) and set(ids.values())==set(w["origin106_updates"])
    assert sum(w["bank"].values())==16384 and len(w["bank"])==15
    out=dict(scope="Separate same-context raw recount; not native subagent or external reproducibility.",freeze_files=len(fr["files"]),locked_shards=22,nn_pairs=nn_pairs,nn_own_receipts=nn_receipts,dev_games=tg,dev_calls=tc+roots,external_pairs=pairs,early_own_moves=early,prefix_checked=prefix_checked,external_saved=dict(sums),fresh_games=len(nn)+len(ext),fresh_moves=moves,fresh_calls=n+e,unique_new_evidence=len(ids),production_diff=False)
    write(D/"REVIEW106.json",out);print("REVIEW",out,flush=True)
if __name__=="__main__":main()
