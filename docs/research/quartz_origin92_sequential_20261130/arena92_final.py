from paths92 import *
from common92 import setup,play,load_eval
from bridge92 import SequentialResident
from live92 import compare
import json,gzip,random,collections as C,multiprocessing as mp,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def scalar_json(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)

def frozen(sp):
 ctx=setup();p=ctx['plan'];m=read(D/'CANDIDATES92.json')
 for k,f in [('plan','PLAN92.json'),('fit','fit92.py'),('policy','policy92.py')]:assert m[k]==sha(D/f)
 for x in ('RETAINED','HIST','TRAIN'):assert m['locks'][x]==sha(T/f'{x}_LOCK.json')
 assert m['binary']==sha(T/'mcts_frozen91')
 bi=read(D/'BINARY92.json');assert bi['binary']==sha(T/'mcts_native92')
 if sp=='CAL':arms=m['cal_arms']
 else:
  z=read(D/'MODEL92.json');a=read(D/'ARENA_SPEC92.json')
  assert z['candidates']==sha(D/'CANDIDATES92.json') and z['cal_lock']==sha(T/'CAL_LOCK.json') and a['model']==sha(D/'MODEL92.json') and a['runner']==sha(D/'arena92_final.py')
  assert a['selected']==z['selected'] and a['arms']==z['arena_arms']+['NATIVE_SELECTED','COMPACT_SELECTED']
  arms=a['arms']
 return ctx,m,arms
def parity(ep,m):
 a,b,c=(ep[x] for x in (m['native_arm'],'NATIVE_SEQ','COMPACT_SEQ'))
 assert all(a[k]==b[k]==c[k] for k in ('history','payoff','score2','own_nn','nn'))
 for x,y,z in zip(a['rows'],b['rows'],c['rows']):
  assert all(x[k]==y[k]==z[k] for k in ('played','cap','actual_nn','cache_receipt'))
  if x['arm']=='Q':compare(x,y,z)
def worker(arg):
 sp,seed,i,js=arg;ctx,m,arms=frozen(sp);ev=load_eval(seed);ct=C.Counter();f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists()
 with SequentialResident(ev) as s,gzip.open(f,'wt',compresslevel=3) as out:
  for j in js:
   for c in j['color_order']:
    order=arms.copy();random.Random(2026113092200+seed*1000+j['id']*2+int(c==1)).shuffle(order);ep={}
    for a in order:
     if a in ('NATIVE_SELECTED','COMPACT_SELECTED'):
      mm=dict(m,native_arm=read(D/'MODEL92.json')['selected']);name='NATIVE_SEQ' if a=='NATIVE_SELECTED' else 'COMPACT_SEQ'
      g=play(s,ev,j['opening'],c,name,seed,ctx,mm);g['policy']=a
     else:g=play(s,ev,j['opening'],c,a,seed,ctx,m)
     g['job']=j;ep[a]=g;ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['nn']
    parity(ep,m)
    selected=read(D/'MODEL92.json')['selected'];parity({selected:ep[selected],'NATIVE_SEQ':ep['NATIVE_SELECTED'],'COMPACT_SEQ':ep['COMPACT_SELECTED']},dict(m,native_arm=selected))
    out.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False,default=scalar_json)+'\n');out.flush();ct['episodes']+=1
  assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct))
def run(sp):
 ctx,m,arms=frozen(sp);p=ctx['plan'];js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i,js[i::2]) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*2*len(p['seeds']) and ct['games']==ct['episodes']*len(arms)
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN92.json'),candidates=sha(D/'CANDIDATES92.json'),model=sha(D/'MODEL92.json') if sp!='CAL' else None,binary=sha(T/'mcts_native92'),runner=sha(D/'arena92_final.py'),common=sha(D/'common92.py'),policy=sha(D/'policy92.py'),bridge=sha(D/'bridge92.py'),arms=arms)
 (T/f'{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':
 assert sys.argv[1]=='ARENA';run('ARENA')
