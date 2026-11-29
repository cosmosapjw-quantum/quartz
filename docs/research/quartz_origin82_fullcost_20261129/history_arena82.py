from paths82 import D,ROOT,T,read,sha,family
import random,sys,json,collections,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def plan():
 p=read(D/'PLAN82.json');prior=set()
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json')):
  for j in read(file).get('jobs',[]):
   if isinstance(j,dict) and isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening']):prior.add(family(j['opening']))
 n=len(prior);rng=random.Random(202611298208);jobs=[]
 for geo in ('central','whole'):
  cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
  for _ in range(4):
   while True:
    h=rng.sample(cells,4);f=family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,color_order=rng.sample([1,-1],2),order=rng.sample(['C0','U8'],2)))
 z=dict(jobs=jobs,prior=n,seeds=p['seeds'],models=p['models'],binary=sha(T/'mcts_history82'),source=sha(ROOT/'src/mcts_server/k47_nn.rs'),bridge=sha(D/'history_bridge82.py'),parent_plan=sha(D/'PLAN82.json'),scope='opt-in shared original Rust board-only root plus recent simulated suffix; C0 and U8 each vs same B32, distinct from earlier stateless encoder; not original P2')
 (D/'HISTORY_PLAN82.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('HISTORY_PLAN',len(jobs),z['binary'],flush=True)
def worker(seed):
 from history_bridge82 import Bridge,load_eval,inputs,outcome
 p=read(D/'PLAN82.json');z=read(D/'HISTORY_PLAN82.json');assert sha(T/'mcts_history82')==z['binary'] and sha(D/'history_bridge82.py')==z['bridge']
 ev=load_eval(seed);doc,ref,joint=inputs();path=T/f'HISTORY82_{seed}.jsonl.gz';ct=collections.Counter()
 with Bridge(ev,T/'mcts_history82') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in z['jobs']:
   for color in j['color_order']:
    ep={}
    for name in j['order']:
     h=j['opening'].copy();rr=[];e0=ev.rows
     while outcome(h) is None:
      side=1-2*(len(h)%2);tag='Q' if side==color else 'B'
      r=s.search82(h,name if tag=='Q' else 'B32',p['arms'],doc,ref,joint);r.update(role=tag,player=side)
      rr.append(r);h.append(r['move'])
     w=outcome(h);nn=sum(r['nn'] for r in rr);assert nn==ev.rows-e0
     ep[name]=dict(job=j,seed=seed,color=color,policy=name,history=h,winner=w,score2=1+color*w,rows=rr,nn=nn)
     ct['games']+=1;ct['moves']+=len(rr);ct['physical']+=nn;ct['logical']+=sum(r['logical'] for r in rr);ct['hits']+=sum(r['hits'] for r in rr)
    f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
  assert s.checked==ev.rows==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
  depths=dict(s.rows_checked)
 print('HISTORY',seed,dict(ct),'depths',depths,flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),depths=depths)
def run():
 p=read(D/'HISTORY_PLAN82.json')
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,p['seeds']))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==8*3*2*2 and ct['physical']==ct['feature_rows'] and ct['leaf_rows']>0
 (T/'HISTORY_LOCK82.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'HISTORY_PLAN82.json'),source=sha(D/'history_arena82.py')),indent=2,sort_keys=True)+'\n')
 print('HISTORY_ARENA',dict(ct),flush=True)
if __name__=='__main__':plan() if sys.argv[1]=='plan' else run()
