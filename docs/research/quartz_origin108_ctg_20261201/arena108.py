"""Independent family shards on the same frozen evaluator and policy."""
from paths108 import *
import experiment108 as e,runtime108_fixed as rt
import collections as C,gzip,random,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
e.rt=rt
PY="/home/cosmosapjw/quantum/research/quartz_kinetic33_env_20261126/bin/python"
MG="/home/cosmosapjw/quantum/research/quartz_multigame_assets_20261130/venv/bin/python"
def worker(lane,i):
    e.lockcheck("ARENA_FREEZE108.json");ap=read(D/"ARENA_PLAN108.json");assert i in ap["lanes"][lane]
    j=rt.plan(lane)[i];models=read(D/"MODELS108.json");p=RUN/f"ARENA108_{lane}_{i}.jsonl.gz";tmp=Path(str(p)+".partial")
    assert not p.exists() and not tmp.exists();ct=C.Counter()
    with rt.Session(lane,f"arena/{lane}_{i}") as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        actor=s.status(s.opening(j),j)[0];other=-actor if lane=="rapfi" else 1-actor
        tasks=[("BASE",actor)]+[(a,c) for a in ("SEQ","SKIP","CTG") for c in (actor,other)]
        random.Random(j["seed"]+108).shuffle(tasks)
        for arm,c in tasks:
            g=e.arenaone(s,j,c,arm,models);f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
            ct.update(games=1,moves=len(g["rows"]),calls=g["own"]+g["opponent"],terminal=int(g["terminal"]),censored=int(not g["terminal"]))
            print("GAME",lane,i,arm,c,g["Y"],g["own"],flush=True)
    tmp.rename(p);write(RUN/f"ARENASHARD108_{lane}_{i}.json",dict(lane=lane,id=i,file=str(p),sha256=sha(p),counts=dict(ct),freeze=sha(D/"ARENA_FREEZE108.json")))
    print("FAMILY_DONE",lane,i,dict(ct),flush=True)
def launch():
    e.lockcheck("ARENA_FREEZE108.json")
    ap=read(D/"ARENA_PLAN108.json");tasks=[(lane,i) for lane in ("go9","rapfi","hex7_mohex") for i in ap["lanes"][lane]]
    def job(t):
        lane,i=t;p=RUN/f"ARENA108_{lane}_{i}.log"
        with p.open("w") as f:
            subprocess.run(["nice","-n","5",PY if lane=="rapfi" else MG,"-u",str(D/"arena108.py"),"worker",lane,str(i)],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
        return t
    with ThreadPoolExecutor(max_workers=4) as ex:
        fs={ex.submit(job,t):t for t in tasks}
        for f in as_completed(fs):print("COMPLETE",f.result(),flush=True)
    for lane,ids in ap["lanes"].items():
        files=[read(RUN/f"ARENASHARD108_{lane}_{i}.json") for i in ids];ct=C.Counter()
        for f in files:assert sha(f["file"])==f["sha256"];ct.update(f["counts"])
        write(D/f"ARENALOCK108_{lane}.json",dict(lane=lane,files=files,counts=dict(ct),freeze=sha(D/"ARENA_FREEZE108.json")))
    print("ARENA_DONE",len(tasks),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="worker":worker(sys.argv[2],int(sys.argv[3]))
    else:launch()
