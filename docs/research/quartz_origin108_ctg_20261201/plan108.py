from paths108 import *
import random,collections
def generic():
 import multi103 as m
 old=read(P107/"MULTIPLAN107.json");older=read(P106/"MULTIPLAN106.json")
 plans=[read(p) for p in m.plan_sources()]+[read(P103/"MULTIPLAN103.json"),older,old]
 rng=random.Random(2026120110802);lanes={}
 for lane in ("go9","hex7_mohex"):
  k=m.gamekey(lane);game=m.br.pyspiel.load_game(old["games"][k]);used=set()
  for p in plans:
   for ll in (lane,"hex7_rollout") if lane=="hex7_mohex" else (lane,):
    if ll in p["lanes"]:
     for j in p["lanes"][ll]["jobs"]:used.add(m.canonical(k,m.br.replay(game,j["h"],j.get("fen"))))
  used.update(old["canonical_exclusion"][k]["prior_canonical_keys"]);prior=len(used)
  lengths=[24,40,56,72,32,48,64,80,32,48,64,80] if lane=="go9" else [10,18,26,34,14,22,30,38,14,22,30,38]
  jobs=[]
  for i,L in enumerate(lengths):
   while True:
    h=m.historical.random_history(game,rng,L,False);s=m.br.replay(game,h,None);fam=m.canonical(k,s)
    if not s.is_terminal() and fam not in used:break
   used.add(fam);jobs.append(dict(id=i,lane=lane,h=h,fen=None,seed=rng.randrange(2**63),family=fam,split="DEV" if i<8 else "ARENA",stratum="representative" if i<4 else "conditional" if i<8 else "arena",delta=old["lanes"][lane]["jobs"][0]["delta"]))
  assert len({j["family"] for j in jobs})==12
  lanes[lane]=dict(jobs=jobs,horizon=old["lanes"][lane]["horizon"],prior_families=prior)
 write(D/"MULTIPLAN108.json",dict(lanes=lanes,games=old["games"],assets=old["assets"],exclusion_sources=old["exclusion_sources"],scope="Fresh opening board family exclusion; 8 dev +4 arena per lane."))
 print("generic",[(l,len(z["jobs"]),z["prior_families"]) for l,z in lanes.items()],flush=True)
def rapfi():
 import rapfi103 as r
 p=read(P103/"RAPFIPLAN103.json");a=read(P106/"RAPFIPLAN106.json");b=read(P107/"RAPFIPLAN107.json");e=r.E
 used=set(p["prior_keys"])|{j["family"] for z in (p,a,b) for j in z["jobs"]};prior=len(used)
 rng=random.Random(2026120110803);jobs=[]
 for i in range(12):
  while True:
   x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*k+c for k in range(y-2,y+3) for c in range(x-2,x+3)],6);f=e.family(h)
   if f not in used and e.replay(h,"freestyle")[2] is None:break
  used.add(f);jobs.append(dict(id=i,lane="rapfi",opening=h,family=f,seed=rng.randrange(2**63),color_order=rng.sample([-1,1],2),split="DEV" if i<8 else "ARENA",stratum="representative" if i<4 else "conditional" if i<8 else "arena",delta=b["jobs"][0]["delta"]))
 write(D/"RAPFIPLAN108.json",dict(jobs=jobs,assets=p["assets"],bridge=p["bridge"],bridge_sha256=p["bridge_sha256"],prior_families=prior,scope="8 dev +4 arena, fresh opening family; same Rapfi."))
 print("rapfi",prior,len(jobs),flush=True)
if __name__=="__main__":globals()[sys.argv[1]]()
