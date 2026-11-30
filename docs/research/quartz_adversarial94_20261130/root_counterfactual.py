"""Diagnose root recommendation separately from downstream Quartz policy.
For every discordant root move, force it and use the unchanged B/B continuation.
Reuse the already measured B/B trajectory on agreement; no fit, no outcome selection.
"""
from benchmark import *
def cf_worker(arg):
 lane,seed,shard,record=arg;p=validate_plan()
 path=T/record['file'];assert sha(path)==record['sha256']
 dest=T/('CF_'+path.name);assert not dest.exists()
 if lane=='NN':
  ctx=nn_setup();ev=load_eval(seed);s=SequentialResident(ev,bin=T94/'mcts_frozen93');root=lambda h,a:root_nn(s,h,a,seed,ctx)
  qnames=('COMPACT_GEOM',);b='B32';n,k=7,4
 else:
  rp=rf.setup();s=rf.Server(rp['binary']);qnames=('Q64','Q96','B96');b='B128';n,k=15,5
 ct=C.Counter()
 with s,gzip.open(path,'rt') as inp,gzip.open(dest,'wt',compresslevel=3) as out:
  for line in inp:
   ep=json.loads(line);j=ep['job'];h=j['opening'];side=1-2*(len(h)%2)
   if lane=='RAPFI':root=lambda h,a:root_r(s,h,a,j)
   base=ep['games'][b+':'+str(side)];a0=base['rows'][0]['move'];alts={};refs={}
   for q in qnames:
    z=ep['extra'][q] if q=='B96' else ep['games'][q+':'+str(side)]['rows'][0]
    a=z['move'];refs[q]=a
    if a==a0 or str(a) in alts:continue
    g=play(h+[a],j,side,b,b,root,n,k);alts[str(a)]=g
    ct['continuations']+=1;ct['calls']+=g['nn'];ct['rows']+=len(g['rows'])
   out.write(json.dumps(dict(job=j,seed=seed,base_move=a0,refs=refs,alts=alts),separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n');out.flush();ct['episodes']+=1
  if lane=='NN':assert ev.rows==s.checked==ct['calls']
 print('CF_DONE',lane,seed,shard,dict(ct),flush=True)
 return dict(file=dest.name,sha256=sha(dest),counts=dict(ct))
def main(lane):
 z=read(T/f'{lane}_LOCK.json');assert z['plan']==sha(D/'PLAN.json') and z['source']==sha(D/'benchmark.py')
 args=[(lane,int(x['file'].split('_')[1]),i,x) for i,x in enumerate(z['files'])]
 with ProcessPoolExecutor(max_workers=4 if lane=='NN' else 3,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(cf_worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 dump(T/f'CF_{lane}_LOCK.json',dict(source=sha(D/'root_counterfactual.py'),base_lock=sha(T/f'{lane}_LOCK.json'),files=fs,counts=dict(ct)))
 print('CF_COMPLETE',lane,dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
