"""Untouched family-panel, exact frozen evaluators, paired colors, randomized policy order."""
from paths90 import D,T,read,sha
from common90 import frozen_inputs,play,load_eval
from bridge90 import CompactResident
import json,gzip,random,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

def frozen():
 ctx=frozen_inputs();m=read(D/'MODEL90.json')
 for key,path in [('plan',D/'PLAN90.json'),('ga',D/'GA90.json'),('train_lock',T/'TRAIN_LOCK.json'),
  ('cal_lock',T/'CAL_LOCK.json'),('fit',D/'fit90.py'),('policy',D/'policy90.py')]:assert m[key]==sha(path)
 assert m['train_binary']==m['cal_binary']==sha(T/'mcts_demo')
 assert len(m['arena_arms'])==len(set(m['arena_arms']))
 return ctx,m

def compare_games(ep):
 a,b,c=(ep[n] for n in ('GEOM','NATIVE_GEOM','COMPACT_GEOM'))
 assert a['history']==b['history']==c['history']
 assert a['score2']==b['score2']==c['score2'] and a['own_nn']==b['own_nn']==c['own_nn']
 for x,y,z in zip(a['rows'],b['rows'],c['rows']):
  for k in ('history','played','kind','cap','actual_nn','cache_receipt'):
   assert x[k]==y[k]==z[k],(k,x['history'])
  if 'geom89' in y:
   assert y['geom89']==z['geom89']
   assert y['prefix87']['trace'][-1]['paths']==z['prefix87']['paths']

def worker(arg):
 seed,i,jobs=arg;ctx,m=frozen();ev=load_eval(seed);ct=C.Counter();path=T/f'ARENA_{seed}_{i}.jsonl.gz'
 assert not path.exists(),path
 with CompactResident(ev) as s,gzip.open(path,'wt',compresslevel=3) as out:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'].copy();random.Random(2026113090200+seed*1000+j['id']*2+int(color==1)).shuffle(order)
    ep={}
    for name in order:
     g=play(s,ev,j['opening'],color,name,seed,ctx,m);g.update(job=j,arm=name)
     ep[name]=g;ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['nn']
    compare_games(ep)
    out.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');out.flush();ct['episodes']+=1
  assert ev.rows==s.checked==ct['physical'];ct['checked_features']=s.checked;ct['leaf_features']=s.deep
 print('ARENA',seed,i,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct),seed=seed,shard=i)

def main():
 ctx,m=frozen();p=ctx['plan'];jobs=[j for j in p['jobs'] if j['split']=='ARENA']
 args=[(seed,i,jobs[i::2]) for seed in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for x in fs:ct.update(x['counts'])
 assert ct['episodes']==len(jobs)*2*len(p['seeds']) and ct['games']==ct['episodes']*len(m['arena_arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN90.json'),model=sha(D/'MODEL90.json'),binary=sha(T/'mcts_demo'),
  runner=sha(D/'arena90.py'),common=sha(D/'common90.py'),bridge=sha(D/'bridge90.py'),policy=sha(D/'policy90.py'))
 (T/'ARENA_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print('ARENA TOTAL',dict(ct),flush=True)
if __name__=='__main__':main()
