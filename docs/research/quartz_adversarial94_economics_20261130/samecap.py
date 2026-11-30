"""ADV94 secondary matched-cap control, fixed original challenge families.
No tuning, no engine changes. Own output directory, original worktree read-only."""
import sys, pathlib, json, gzip, random, collections, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
HERE=pathlib.Path(__file__).resolve().parent
SRC=pathlib.Path('/home/cosmosapjw/quantum/research/quartz_origin77_context_20261129/docs/research/quartz_adversarial94_20261130')
sys.path.insert(0,str(SRC))
from benchmark import validate_plan, sha, dump, rf, root_r, play
from analyze import auditgame
C=collections.Counter
def worker(a):
 i,js=a; p=validate_plan(); rp=rf.setup(); assert sha(rp['binary'])==p['rapfi_binary']
 path=HERE/f'samecap_{i}.jsonl.gz'; assert not path.exists()
 count=C()
 with rf.Server(rp['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   h=j['opening']; side=1-2*(len(h)%2); root=lambda h,a:root_r(s,h,a,j)
   arms=[('B96','B96',side),('Q96','B96',side),('Q96','B96',-side),('B96','B128',side),('B96','B128',-side)]
   random.Random(j['seed']+949601).shuffle(arms)
   games={}
   for q,b,c in arms:
    g=play(h,j,c,q,b,root,15,5);auditgame(g,h,'RAPFI',j,15,5)
    games[f'{q}:{b}:{c}']=g; count.update(games=1,rows=len(g['rows']),calls=g['nn'])
   f.write(json.dumps(dict(job=j,games=games),separators=(',',':'),allow_nan=False)+'\n');f.flush()
   count.update(families=1)
   if count['families']%4==0:print('progress',i,dict(count),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(count))
def main():
 p=validate_plan(); js=p['jobs']['RAPFI']
 assert len(js)==48 and len({j['family'] for j in js})==48
 dump(HERE/'SAMECAP_PLAN.json',dict(scope='secondary paired same-family diagnostic, Q96 vs B96, B96 vs B128, B96/B96 cost mirror; no promotion, no tuning', source=sha(pathlib.Path(__file__)), upstream_plan=sha(SRC/'PLAN.json'), upstream_runner=sha(SRC/'benchmark.py'), upstream_results=sha(SRC/'RESULTS.json'), binary=p['rapfi_binary'], families=[j['id'] for j in js], workers=3))
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as ex: fs=list(ex.map(worker,[(i,js[i::3]) for i in range(3)]))
 c=C()
 for f in fs:c.update(f['counts'])
 assert c['families']==48 and c['games']==240
 dump(HERE/'SAMECAP_LOCK.json',dict(plan=sha(HERE/'SAMECAP_PLAN.json'),files=fs,counts=dict(c)))
 print('COMPLETE',dict(c),flush=True)
if __name__=='__main__':main()
