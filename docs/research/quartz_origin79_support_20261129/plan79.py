from pathlib import Path
import sys,json,random,hashlib
D=Path(__file__).resolve().parent;ROOT=D.parents[2];P78=D.parent/'quartz_origin78_voc_20261129';P77=D.parent/'quartz_origin77_context_20261129';P76=D.parent/'quartz_origin76_evolve_20261129';P75=D.parent/'quartz_origin75_typed_20261129';T=ROOT.parent/'quartz_origin79_support_run_20261129'
sys.path.insert(0,str(P78));from plan78 import family,read,sha
from fit78 import rows
FULL=(1<<49)-1
LINES=tuple(sum(1<<(7*(r+d*dr)+c+d*dc) for d in range(4)) for r in range(7) for c in range(7) for dr,dc in ((0,1),(1,0),(1,1),(1,-1)) if 0<=r+3*dr<7 and 0<=c+3*dc<7)
BY=tuple(tuple(l for l in LINES if l>>i&1) for i in range(49))
def quiet(h,rng,n=41):
 a=[sum(1<<i for i in h[j::2]) for j in (0,1)];h=h[:]
 while len(h)<n:
  i=len(h)%2
  q=[m for m in range(49) if not ((a[0]|a[1])>>m&1) and not any((a[i]|1<<m)&l==l for l in BY[m])]
  if not q:return None
  m=rng.choice(q);h.append(m);a[i]|=1<<m
 return h
def main():
 p=read(P78/'PLAN78.json');ga=read(D/'GA79.json')
 xs=rows('TRAIN',P78);ids=[a for a in p['arms'] if a.startswith(('G','M78_','REVIVE_'))];assert len(ids)==34
 cases=[(s,g) for s in p['seeds'] for g in ('central','whole')];z=[]
 for a in ids:
  f=[]
  for s,g in cases:
   q=[r['arms'][a] for r in xs if r['seed']==s and r['job']['geometry']==g];assert q
   f.append(round(1e6*sum(x['gain']-.001*x['extra'] for x in q)/len(q)))
  z.append([a,p['arms'][a]['genes'],f])
 raw=json.dumps(z,separators=(',',':'));assert hashlib.sha256(raw.encode()).hexdigest()==ga['input_sha256']
 (D/'GA_INPUT79.json').write_text(raw)
 assert sha(T/'mcts_demo')==p['binary_sha256']
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 prior=set();locks={}
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json')):
  if file.parent==D:continue
  j=read(file).get('jobs',[]);hs=[x['opening'] for x in j if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(j,list) else []
  if hs:prior.update(map(family,hs));locks[str(file.relative_to(ROOT))]=sha(file)
 n=len(prior);rng=random.Random(202611297900);jobs=[]
 for split,N in [('TRAIN',12),('CAL',8),('TEST',12),('ARENA',16),('LATE',8)]:
  for geo in ('central','whole'):
   cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
   for _ in range(N//2):
    for attempt in range(20000):
     h=rng.sample(cells,4);f=family(h)
     if f in prior:continue
     late=quiet(h,rng) if split=='LATE' else None
     if split=='LATE' and late is None:continue
     break
    else:raise RuntimeError('late generator exhausted')
    prior.add(f);job=dict(id=len(jobs),opening=h,family=f,geometry=geo,split=split,color_order=rng.sample([1,-1],2))
    if late is not None:job['late']=late;job['attempts']=attempt+1
    jobs.append(job)
 assert len(prior)==n+56
 arms=dict(p['arms'])
 for c in ga['children']:arms[c['id']]=dict(genes=c['genes'],adaptive=True,mode='ORIGINAL',target=8)
 assert len(arms)==45
 refs=dict(p['refs']);refs.update({str(x.relative_to(ROOT)):sha(x) for x in [P78/'PLAN78.json',P78/'MODEL78.json',P78/'TRAIN_LOCK.json',P78/'collect78.py',P78/'policy78.py',D/'GA79.json',D/'GA_INPUT79.json']})
 out=dict(parent='ac28aa9991c13adc52c7cd8b96872a8badbbfb60',jobs=jobs,arms=arms,seeds=p['seeds'],models=p['models'],binary_sha256=p['binary_sha256'],prior_families=n,prior_locks=locks,refs=refs,workers=6,reference_caps=[96,384],deep_cap=1536,scan_plies=8,shrinkage=8,conditional_shrinkage=2,prices=[0,.0001,.0003,.001,.003,.01,.03],root_price=.5,bootstrap_seed=202611297901,bootstrap_reps=4000)
 (D/'PLAN79.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 print('prior families',n,'new',len(jobs),'arms',len(arms),'late attempts',[j['attempts'] for j in jobs if j['split']=='LATE'])
if __name__=='__main__':main()
