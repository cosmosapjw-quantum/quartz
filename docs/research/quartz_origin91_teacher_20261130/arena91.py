from paths91 import *
from common91 import setup,play,load_eval
from bridge91 import TeacherResident
from live91 import compare
import json,gzip,random,collections as C,multiprocessing as mp,sys
from concurrent.futures import ProcessPoolExecutor
def frozen(sp):
 ctx=setup();p=ctx['plan'];m=read(D/'CANDIDATES91.json')
 for k,f in [('plan','PLAN91.json'),('ga','GA91.json'),('fit','fit91.py'),('policy','policy91.py')]:assert m[k]==sha(D/f)
 for x in ('HIST','TRAIN'):assert m['locks'][x]==sha(T/f'{x}_LOCK.json')
 assert m['binary']==sha(T/'mcts_demo')
 if sp=='CAL':arms=m['cal_arms']
 else:
  z=read(D/'MODEL91.json');assert z['candidates']==sha(D/'CANDIDATES91.json') and z['cal_lock']==sha(T/'CAL_LOCK.json');arms=z['arena_arms']
 return ctx,m,arms
def parity(ep,seed,ctx):
 a,t,c=(ep[x] for x in ('FULL_G','NATIVE_T','COMPACT_T'))
 for k in ('history','payoff','score2','own_nn','nn'):assert a[k]==t[k]==c[k]
 for x,y,z in zip(a['rows'],t['rows'],c['rows']):
  assert x['played']==y['played']==z['played'] and x['cache_receipt']==y['cache_receipt']==z['cache_receipt']
  if x['arm']=='Q':compare(x,y,z,seed,ctx)
def worker(arg):
 sp,seed,i,js=arg;ctx,m,arms=frozen(sp);ev=load_eval(seed);ct=C.Counter();f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists()
 with TeacherResident(ev) as s,gzip.open(f,'wt',compresslevel=3) as out:
  for j in js:
   for c in j['color_order']:
    order=arms.copy();random.Random(2026113091200+seed*1000+j['id']*2+int(c==1)).shuffle(order);ep={}
    for a in order:
     g=play(s,ev,j['opening'],c,a,seed,ctx,m);g['job']=j;ep[a]=g;ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['nn']
    parity(ep,seed,ctx)
    out.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');out.flush();ct['episodes']+=1
  assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct))
def run(sp):
 ctx,m,arms=frozen(sp);p=ctx['plan'];js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i,js[i::2]) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*2*len(p['seeds']) and ct['games']==ct['episodes']*len(arms)
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN91.json'),candidates=sha(D/'CANDIDATES91.json'),model=sha(D/'MODEL91.json') if sp!='CAL' else None,binary=sha(T/'mcts_demo'),runner=sha(D/'arena91.py'),common=sha(D/'common91.py'),policy=sha(D/'policy91.py'),bridge=sha(D/'bridge91.py'),arms=arms)
 (T/f'{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
