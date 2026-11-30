from paths94 import *
from common94 import setup,play,load_eval
from bridge92 import SequentialResident
import json,gzip,random,collections as C,multiprocessing as mp,sys
from concurrent.futures import ProcessPoolExecutor

def frozen(sp):
 ctx=setup();m=read(D/'CANDIDATES94.json');f=read(D/'FREEZE94.json')
 for path,h in f['files'].items():assert sha(ROOT/path)==h,path
 assert f['candidates']==sha(D/'CANDIDATES94.json')
 if sp=='ARENA':
  z=read(D/'MODEL94.json');assert z['candidates']==sha(D/'CANDIDATES94.json') and z['cal_lock']==sha(T/'CAL_LOCK.json')
 return ctx,m

def worker(arg):
 sp,seed,i,js=arg;ctx,m=frozen(sp);ev=load_eval(seed);ct=C.Counter();f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists()
 with SequentialResident(ev,bin=T/'mcts_frozen93') as s,gzip.open(f,'wt',compresslevel=3) as out:
  for j in js:
   for color in j['color_order']:
    arms=m['arms'].copy();random.Random(2026113094200+seed*1000+j['id']*2+int(color==1)).shuffle(arms);ep={}
    for a in arms:
     g=play(s,ev,j['opening'],color,a,seed,ctx,m);g['job']=j;ep[a]=g;ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['nn']
    out.write(json.dumps(ep,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n');out.flush();ct['episodes']+=1
  assert ev.rows==s.checked==ct['physical']
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct))

def run(sp):
 assert sp in ('CAL','ARENA');ctx,m=frozen(sp);p=ctx['plan'];js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i,js[i::2]) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*6 and ct['games']==ct['episodes']*len(m['arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN94.json'),candidates=sha(D/'CANDIDATES94.json'),model=sha(D/'MODEL94.json') if sp=='ARENA' else None,binary=sha(T/'mcts_frozen93'),runner=sha(D/'arena94.py'),common=sha(D/'common94.py'),policy=sha(D/'policy94.py'),arms=m['arms'])
 (T/f'{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
