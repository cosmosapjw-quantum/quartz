"""Recover missing *actual* safe-prior labels under the same frozen continuation."""
from paths95 import *
from data95 import *
from common94 import setup,load_eval,outcome
from common91 import cont as fixed_cont
from bridge92 import SequentialResident
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def work(seed):
 p=read(D/'PLAN95.json');assert sha(NATIVE)==p['nn_binary']
 miss=[r for r in read(RUN/'MISSING.json') if r['seed']==seed]
 ev=load_eval(seed);ctx=setup();out=[]
 with SequentialResident(ev,bin=NATIVE) as s:
  for r in miss:
   h=r['history'];a=r['move'];assert 1-2*(len(h)%2)==r['color'] and outcome(h) is None and a not in h
   n=ev.rows;g=fixed_cont(s,ev,h,a,'GEOM',seed,ctx);assert g['forced']==a and g['color']==r['color'] and g['mode']=='GEOM'
   assert ev.rows-n==g['nn'] and outcome(g['history'])==g['winner']
   out.append(dict(index=r['index'],seed=seed,move=a,label=[g['payoff'],g['own_nn']],game=g))
 assert sum(z['game']['nn'] for z in out)==ev.rows==s.checked
 f=RUN/f'fill_{seed}.jsonl.gz';write_lines(f,out);return dict(file=f.name,sha256=sha(f),rows=len(out),calls=ev.rows)
def main():
 l=read(D/'DATA_LOCK.json');assert sha(RUN/'MISSING.json')==l['missing'] and sha(RUN/'HISTORICAL.jsonl.gz')==l['historical']
 seeds=sorted({r['seed'] for r in read(RUN/'MISSING.json')})
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(work,seeds))
 assert sum(f['rows'] for f in fs)==l['missing_prior']
 dump(RUN/'FILL_LOCK.json',dict(files=fs,source=sha(Path(__file__)),data_lock=sha(D/'DATA_LOCK.json')))
 print('FILLED',fs,flush=True)
if __name__=='__main__':main()
