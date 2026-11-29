from pathlib import Path
import hashlib,json,gzip,random,collections as C
D=Path(__file__).resolve().parent; ROOT=D.parents[2]; T=ROOT.parent/'quartz_origin76_evolve_run_20261129';P=D.parent/'quartz_origin75_typed_20261129';P58=D.parent/'quartz_kinetic58_stop_20261128'
B=Path.home()/'Dropbox/personal_projects/quartz_origin76_evolve_backups'
SEEDS=(101,102,103,105,41,42,43);EXTRA=(211,222,233);NOVEL=(311,322,333);TRANSFER=(411,422,433);ALL=SEEDS+EXTRA+NOVEL+TRANSFER
PANELS={'DEV':(101,41,211),'CAL':(101,41,211),'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}
ARMS=('C0','U8','UM','BO','AD')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def raw(p):
 with gzip.open(p,'rt') as f:yield from map(json.loads,f)
def family(h):
 z=[]
 for t in range(8):
  out=[]
  for a in h:
   r,c=divmod(a,7)
   if t>=4:c=6-c
   for _ in range(t%4):r,c=c,6-r
   out.append(7*r+c)
  z.append(tuple(sorted(out[::2])+sorted(out[1::2])))
 return min(z)
def main():
 p=read(P/'PLAN.json');prior=set();locks=[]
 for f in sorted(D.parent.glob('quartz_*/PLAN.json')):
  if f.parent==D:continue
  j=read(f).get('jobs',[]);h=[x['opening'] for x in j if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(j,list) else []
  if h:prior.update(map(family,h));locks.append(dict(path=str(f.relative_to(ROOT)),sha256=sha(f),count=len(h)))
 n=len(prior);rng=random.Random(2026112976);jobs=[]
 for panel,N in [('DEV',2),('CAL',4),('MAIN',8),('ARCHIVE',4),('NOVEL',4),('TRANSFER',4)]:
  for g in ('central','whole'):
   cells=[7*r+c for r in range(1,6) for c in range(1,6)] if g=='central' else list(range(49))
   for _ in range(N):
    while True:
     op=rng.sample(cells,4);f=family(op)
     if f not in prior:break
    prior.add(f);jobs.append(dict(id=len(jobs),opening=op,family=f,geometry=g,panel=panel,color_order=rng.sample([1,-1],2)))
 assert len(jobs)==52 and len(prior)==n+52
 models=p['models']
 for ss in ALL:
  m=models[str(ss)];assert sha(m['path'])==m['sha256']
  if ss in EXTRA+NOVEL+TRANSFER:assert sha(m['backup'])==m['sha256']
 old=read(P/'BINARY_LOCK.json');binary=ROOT.parent/'quartz_origin75_typed_run_20261129/mcts_demo';assert sha(binary)==old['binary_sha256']
 for f,digest in old['source_sha256'].items():assert sha(ROOT/f)==digest
 z=dict(jobs=jobs,models=models,parent_plan_sha256=sha(P/'PLAN.json'),prior_families=n,prior_locks=locks,old_binary=str(binary),old_binary_sha256=old['binary_sha256'],old_source_sha256=old['source_sha256'],parent_model_sha256=sha(P/'MODEL.json'),workers=6,bootstrap_reps=8000,bootstrap_seed=202611297600,seed=2026112976,time_equiv=[.9,1.1],score_lower=0.,cal_targets=[6,8,10],generation_sizes=[12,8,8])
 (D/'PLAN.json').write_text(json.dumps(z,sort_keys=True,indent=2)+'\n');print('prior',n,'locks',len(locks),'new families',len(jobs),C.Counter(j['panel'] for j in jobs))
if __name__=='__main__':main()
