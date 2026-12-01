from paths107 import *
import runtime107 as rt,runtime106 as prior,live95 as old,anchor103 as parent
import gzip,collections as C,multiprocessing as mp,time,statistics as st
from concurrent.futures import ProcessPoolExecutor
def collect(seed):
 p=read(D/"NNPLAN107.json");jobs=[j for j in p["dev"] if j["seed"]==seed];_,m,_=old.load();ctx=old.nn_setup()
 path=RUN/f"DISCOVERY107_{seed}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists();ct=C.Counter()
 with rt.Native(old.load_eval(seed)) as s,gzip.open(tmp,"wt",compresslevel=3) as out:
  for j in jobs:
   h=j["history"];rec=s.paid(h,seed,"PAID_PRIOR",ctx,audit=True);e=prior.eligible(rec)
   q=dict(job=j,receipt=rec);ct.update(roots=1,root_calls=rec["actual_nn"])
   if e:
    snap,cs=e;nom={k:s.nominate(h,k) for k in p["caps"]};actions=list(cs)
    for r in nom.values():
     if rt.admissible(snap,r["move"]) and r["move"] not in actions:actions.append(r["move"])
    gs={a:parent.continuation(s,h,seed,ctx,m,a) for a in actions}
    q.update(snapshot=snap,base_candidates=cs,nominees=nom,continuations=gs)
    ct.update(eligible=1,nomination_calls=sum(r["actual_nn"] for r in nom.values()),games=len(gs),continuation_calls=sum(row["calls"] for g in gs.values() for row in g["rows"]))
   out.write(json.dumps(q,separators=(",",":"),allow_nan=False)+"\n");out.flush()
  assert s.ev.rows==s.checked==ct["root_calls"]+ct["nomination_calls"]+ct["continuation_calls"]
 tmp.rename(path);print("DEV107",seed,dict(ct),flush=True);return dict(seed=seed,file=str(path),sha256=sha(path),counts=dict(ct))
def run():
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as ex:files=list(ex.map(collect,(41,101,211)))
 ct=C.Counter()
 for f in files:ct.update(f["counts"])
 assert ct["roots"]==32 and sum(ct[k] for k in ("root_calls","nomination_calls","continuation_calls"))<=314048
 write(D/"DISCOVERY_LOCK107.json",dict(files=files,counts=dict(ct),plan=sha(D/"NNPLAN107.json"),source=sha(__file__),binary=sha(rt.BIN)))
 print("DEV107_DONE",dict(ct),flush=True)
def audit():
 import audit_main100 as oracle
 lock=read(D/"DISCOVERY_LOCK107.json");plan=read(D/"NNPLAN107.json");ct=C.Counter();data=[];allrows=[]
 for f in lock["files"]:
  assert sha(f["file"])==f["sha256"];lc=C.Counter()
  for q in map(json.loads,gzip.open(f["file"],"rt")):
   j=q["job"];assert j==plan["dev"][j["id"]];h=j["history"];rec=q["receipt"];e=prior.eligible(rec)
   lc.update(roots=1,root_calls=rec["actual_nn"]);x=dict(family=j["family"],stratum=j["stratum"],seed=j["seed"],history=h,eligible=bool(e),route=rec["kind"],caps={})
   if not e:assert "nominees" not in q;allrows.append(x);continue
   snap,cs=e;assert snap==q["snapshot"] and cs==q["base_candidates"]
   gs=q["continuations"];nom=q["nominees"];expected=set(cs)
   for k,r in nom.items():
    assert r["cap"]==int(k) and r["history"]==h and r["actual_nn"]==r["cache_receipt"]["physical"]
    if rt.admissible(snap,r["move"]):expected.add(r["move"])
   assert expected=={int(a) for a in gs}
   ys={};costs={};u={}
   for a,g in gs.items():
    a=int(a);board,hh,w=oracle.replay(h+[a],7,4);actor=1-2*(len(h)%2);assert actor==g["actor"]
    for row in g["rows"]:
     side=1-2*(len(hh)%2);assert w is None and row["history"]==hh and row["side"]==side and row["arm"]==("PAID_PRIOR" if side==actor else "B32")
     assert row["calls"]==row["receipt"]["physical_nn"];w=oracle.play_one(board,hh,row["move"],7,4)
    assert hh==g["history"] and w==g["winner"] and w is not None
    own=sum(row["calls"] for row in g["rows"] if row["side"]==actor);assert own==g["own_calls"]
    ys[a]=actor*w;costs[a]=own;u[a]=ys[a]-.01*own
   b=cs[0];ma=max(u[a] for a in cs);ya=max(ys[a] for a in cs)
   x.update(base=cs,Y=ys,C=costs,U=u,free_headroom=ma-u[b],gates={k:rt.gate(snap,cs,k) for k in ("all","uncertain","entropy","geometry","disagree")})
   for k,r in nom.items():
    a=r["move"];valid=rt.admissible(snap,a);selected=a if valid else b;novel=valid and a not in cs
    charge=.01*r["actual_nn"];gross=max(0.,u[a]-ma) if novel else 0.
    x["caps"][k]=dict(move=a,valid=valid,novel=novel,duplicate=valid and not novel,calls=r["actual_nn"],gross=gross,net=gross-charge,payoff_improved=int(novel and ys[a]>ya),follow_payoff=ys[selected]-ys[b],follow_net=u[selected]-u[b]-charge,oracle_vs_parent=ma-u[b]+gross-charge)
   lc.update(eligible=1,nomination_calls=sum(r["actual_nn"] for r in nom.values()),games=len(gs),continuation_calls=sum(row["calls"] for g in gs.values() for row in g["rows"]))
   data.append(x);allrows.append(x)
  assert dict(lc)==f["counts"];ct.update(lc)
 assert len(allrows)==32 and len({r["family"] for r in allrows})==32 and dict(ct)==lock["counts"]
 summary={};ph=[]
 for k in map(str,plan["caps"]):
  vs=[x["caps"][k] for x in data];z={a:st.mean(v[a] for v in vs) if vs else 0. for a in ("gross","net","follow_net","follow_payoff","oracle_vs_parent","calls")}
  z.update(eligible=len(vs),novel=sum(v["novel"] for v in vs),duplicate=sum(v["duplicate"] for v in vs),invalid=sum(not v["valid"] for v in vs),payoff_improved=sum(v["payoff_improved"] for v in vs),positive_net=sum(v["net"]>0 for v in vs),unconditional_net=sum(v["net"] for v in vs)/32,unconditional_gross=sum(v["gross"] for v in vs)/32)
  z["gate_pass"]=z["net"]>=.02 and z["payoff_improved"]>=2;summary[k]=z
 for p in read(D/"MUTATIONS107.json")["phenotypes"]:
  k=str(p["cap"]);v=[x["caps"][k] for x in data if x["gates"][p["gate"]]]
  ph.append(dict(p,buy=len(v),net_vs_parent=sum(z["follow_net"] for z in v)/32,oracle_increment_net=sum(z["net"] for z in v)/32,payoff_improved=sum(z["payoff_improved"] for z in v),total_calls=sum(z["calls"] for z in v)))
 strata={k:dict(roots=sum(x["stratum"]==k for x in allrows),eligible=sum(x["stratum"]==k for x in data),proof_bypass=sum(x["stratum"]==k and x["route"] in ("CERTIFICATE","PARTIAL47") for x in allrows)) for k in ("representative","hard")}
 write(D/"DISCOVERY_AUDIT107.json",dict(counts=dict(ct),strata=strata,summary=summary,phenotypes=ph,rows=allrows,gate_pass=any(z["gate_pass"] for z in summary.values()),scope="Forced continuations, not online policy gains; actual acquisition calls including duplicated roots. Development only."))
 print("DEV_AUDIT107",summary,"strata",strata,"best",sorted(ph,key=lambda r:r["net_vs_parent"],reverse=True)[:3],flush=True)
if __name__=="__main__":{"run":run,"audit":audit}[sys.argv[1]]()
