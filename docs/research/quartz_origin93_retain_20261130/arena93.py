from paths93 import *
from runtime93 import setup,play,load_eval,native_config
from bridge93 import RegistryResident
from audit91 import game
import json,gzip,random,collections as C,multiprocessing as mp,sys
from concurrent.futures import ProcessPoolExecutor
def frozen(sp):
 ctx=setup();p=ctx['plan'];m=read(D/'CANDIDATES93.json')
 for k,f in [('plan','PLAN93.json'),('fit','fit93.py'),('policy','policy93.py')]:assert m[k]==sha(D/f)
 for x in ('HIST','TRAIN'):assert m['locks'][x]==sha(T/f'{x}_LOCK.json')
 assert m['old']==sha(P92/'CANDIDATES92.json')
 bi=read(D/'BINARY93.json');assert bi['binary']==sha(T/'mcts_native93')
 if sp=='ARENA':
  z=read(D/'MODEL93.json');assert z['candidates']==sha(D/'CANDIDATES93.json') and z['cal_lock']==sha(T/'CAL_LOCK.json')
 m['old']=read(P92/'CANDIDATES92.json')
 return ctx,m
def parity(e):
 for name in ('SX1','SX2'):
  a,b,c=(e[k] for k in (name,'DYN_'+name,'REG_'+name))
  assert all(a[k]==b[k]==c[k] for k in ('history','payoff','score2','own_nn','nn'))
  for x,y,z in zip(a['rows'],b['rows'],c['rows']):
   assert all(x.get(k)==y.get(k)==z.get(k) for k in ('history','played','cap','actual_nn','cache_receipt'))
   if x['arm']=='Q':
    assert all(y.get(k)==z.get(k) for k in ('prefix87','geom89','seq92'))
    for d,e0 in zip(x.get('seq92_python',[]),y.get('seq92',{}).get('trace',[])):
     assert all(d[k]==e0[k] for k in ('k','base','prev','before','after','go','move'))
     assert all(abs(d[k]-e0[k])<1e-10 for k in ('gain','retain_gain','teacher_gain'))
def worker(arg):
 sp,seed,i,js=arg;ctx,m=frozen(sp);ev=load_eval(seed);ct=C.Counter();f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists()
 with RegistryResident(ev) as s,gzip.open(f,'wt',compresslevel=3) as out:
  for a in ('SX1','SX2'):s.model_ids[a]=s.register(native_config(m['old']['candidates'][a]))
  regs=s.registration.copy()
  for j in js:
   for color in j['color_order']:
    arms=m['arms'].copy();random.Random(2026113093200+seed*1000+j['id']*2+int(color==1)).shuffle(arms);ep={}
    for a in arms:
     g=play(s,ev,j['opening'],color,a,seed,ctx,m);g['job']=j;ep[a]=g;ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['nn']
    parity(ep);out.write(json.dumps(ep,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n');out.flush();ct['episodes']+=1
  assert ev.rows==s.checked==ct['physical']
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct),registration=regs)
def run(sp):
 ctx,m=frozen(sp);p=ctx['plan'];js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i,js[i::2]) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*6 and ct['games']==ct['episodes']*len(m['arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN93.json'),candidates=sha(D/'CANDIDATES93.json'),model=sha(D/'MODEL93.json') if sp=='ARENA' else None,binary=sha(T/'mcts_native93'),runner=sha(D/'arena93.py'),common=sha(D/'runtime93.py'),policy=sha(D/'policy93.py'),bridge=sha(D/'bridge93.py'),arms=m['arms'])
 (T/f'{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
