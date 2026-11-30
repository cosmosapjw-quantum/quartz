"""Same frozen history-aware evaluator and native incumbent. No fit, reused ADV94 panel."""
from bridge import *
from collections import Counter
from run import OUT as GENERIC
OUT=BASE/'quartz_multigame_native7_20261130'
PROOF=BIN.parent/'quartz_gomoku_proof_only'
P94=ROOT/'docs/research/quartz_origin94_frg_20261130'
sys.path.insert(0,str(P94))
from common94 import setup,search,load_eval,outcome
from bridge92 import SequentialResident
from paths94 import T
NATIVE=T/'mcts_frozen93'
ARMS=['B32','MATCH_GATE32','MATCH_POST32','SAFE_PRIOR0','SAFE_INC4','COMPACT_GEOM']
def plan():
 OUT.mkdir(exist_ok=False)
 p=json.loads((P94/'PLAN94.json').read_text());j=json.loads((ROOT/'docs/research/quartz_adversarial94_20261130/PLAN.json').read_text())['jobs']['NN']
 jobs=[dict(id=i,h=x['opening'],stratum=x['stratum']) for i,x in enumerate(j)]
 m=p['models']['101'];assert sha(m['path'])==m['sha256'];assert sha(NATIVE)==p['frozen_binary']
 write_json(OUT/'PLAN.json',dict(source=sha(Path(__file__)),proof_binary=sha(PROOF),native_binary=sha(NATIVE),checkpoint=m['sha256'],original_plan=sha(ROOT/'docs/research/quartz_adversarial94_20261130/PLAN.json'),jobs=jobs,arms=ARMS,game_ids=[0,16],seed=101,scope='reused ADV94 NN root panel; original history-aware frozen engine, exact K47 gate-only service plus baseline, wrapper timing includes extra IPC and any duplicate direct checks; diagnostic not fresh holdout'))
class Proof(Engine):
 def __init__(self):super().__init__(PROOF)
 def get(self,h):
  self.send(json.dumps(dict(h=h)));return json.loads(self.line())['proof']
def slim(r):
 return dict(move=int(r['played']),calls=r['actual_nn'],wall_ns=r['wall_ns'],cpu_ns=r['cpu_ns'],visits=r.get('visits',0),route=r['kind'])
def run(mode):
 p=json.loads((OUT/'PLAN.json').read_text());assert p['source']==sha(Path(__file__)) and p['proof_binary']==sha(PROOF) and p['native_binary']==sha(NATIVE)
 f=OUT/(mode+'.jsonl');assert not f.exists()
 ctx=setup();ev=load_eval(101);proof=Proof()
 def q(s,h,name):
  assert outcome(h) is None
  n=ev.rows;t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock);pc=cpu(proof.p)
  if name in ('MATCH_GATE32','MATCH_POST32'):
   z=proof.get(h);gate=z['cold']['receipt']['gate'];cert=z['cert'];a=gate if gate is not None else cert
   if a is not None:r=dict(played=a,actual_nn=0,kind='MATCH_GATE' if gate is not None else 'MATCH_PARTIAL',visits=0)
   else:
    r=search(s,h,'B32',101,ctx);old=r['played']
    if name=='MATCH_POST32':
     ub={x[0]:x[2] for x in z['bounds']}
     # Existing K47 replace: select most-visited not-proved-losing action; tie smallest id.
     if ub[old]==-1:
      safe=[(v[1],-v[0],v[0]) for v in r['votes'] if ub[v[0]]>-1]
      if safe:r['played']=max(safe)[2]
    r['pre_post']=old
   r['proof_receipt']=z
  elif name in ('SAFE_PRIOR0','SAFE_INC4'):
   def cb(x):
    if name=='SAFE_PRIOR0':return False,max((e for e in x['edges'] if e[0] in x['safe']),key=lambda e:(e[3],-e[0]))[0]
    return x['k']<4,x['incumbent']
   r,_=s.early(h,cb);r['played']=r['move']
  else:r=search(s,h,name,101,ctx)
  assert ev.rows-n==r['actual_nn'] and r['played'] not in h
  r['wall_ns']=time.perf_counter_ns()-t;r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk+cpu(proof.p)-pc
  return slim(r)|({'proof_receipt':r['proof_receipt']} if 'proof_receipt' in r else {})|({'pre_post':r['pre_post']} if 'pre_post' in r else {})
 try:
  with SequentialResident(ev,bin=NATIVE) as s,f.open('w') as out:
   if mode=='root':
    for j in p['jobs']:
     order=ARMS.copy();random.Random(95300+j['id']).shuffle(order);r={a:q(s,j['h'],a) for a in order}
     out.write(json.dumps(dict(job=j,arms=r),separators=(',',':'))+'\n');out.flush()
     print(j['id'],j['stratum'],[(a,r[a]['move'],r[a]['calls']) for a in ARMS],flush=True)
   elif mode=='game':
    for i in p['game_ids']:
     j=p['jobs'][i];pairs=[('B32',1)]+[(a,col) for a in ARMS[1:] for col in (-1,1)]
     random.Random(95301+i).shuffle(pairs)
     for a,col in pairs:
      h=j['h'].copy();rr=[]
      while outcome(h) is None:
       side=1-2*(len(h)%2);arm=a if side==col else 'B32';r=q(s,h,arm);rr.append(dict(arm=arm,side=side,h=h.copy(),**{k:v for k,v in r.items() if k!='proof_receipt'}));h.append(r['move'])
      z=dict(id=i,arm=a,color=col,history=h,winner=outcome(h),rows=rr);out.write(json.dumps(z,separators=(',',':'))+'\n');out.flush()
      print(i,a,col,z['winner'],len(rr),flush=True)
 finally:proof.close()
 write_json(OUT/(mode+'_LOCK.json'),dict(plan=sha(OUT/'PLAN.json'),raw=sha(f),rows=sum(1 for _ in f.open())))
if __name__=='__main__':
 if sys.argv[1]=='plan':plan()
 else:run(sys.argv[1])
