"""Independent exact negamax on eight-empty quiet prefixes; no NN for truth labels."""
from plan79 import D,T,read,sha,LINES,BY,FULL
from collect79 import setup,inputs,Resident,load_eval,qsearch,pair,native58
from functools import lru_cache
import collections,json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def bitwin(x,m):return any(x&l==l for l in BY[m])
@lru_cache(maxsize=None)
def solve(a,b):
 empty=FULL^(a|b)
 if not empty:return 0
 best=-1
 while empty:
  bit=empty&-empty;empty^=bit;m=bit.bit_length()-1
  v=1 if bitwin(a|bit,m) else -solve(b,a|bit)
  best=max(best,v)
  if best==1:break
 return best
def exact(h):
 a=[0,0]
 for i,m in enumerate(h):
  assert 0<=m<49 and not (a[0]|a[1])>>m&1
  a[i%2]|=1<<m;assert not bitwin(a[i%2],m)
 assert len(h)==41;own,opp=a[len(h)%2],a[1-len(h)%2]
 solve.cache_clear()
 out={}
 for m in range(49):
  if not (own|opp)>>m&1:
   out[str(m)]=1 if bitwin(own|1<<m,m) else -solve(opp,own|1<<m)
 assert len(out)==8
 return out,solve.cache_info()._asdict()
def worker(seed):
 p=setup();native58.T=T;ev=load_eval(seed);doc,ref,joint=inputs();rr=[]
 with Resident(ev,bin=T/'mcts_demo') as s:
  for j in p['jobs']:
   if j['split']!='LATE':continue
   h=j['late'];truth,cache=exact(h);r,c,a=qsearch(s,h,p['arms'],'C0',doc,ref,joint);bb=s.search(h,False);m=bb['move']
   assert str(a) in truth and str(m) in truth
   refs={a0:pair(ev,h,int(a0),(-1,1),p['reference_caps']) for a0 in truth}
   row=dict(job=j,seed=seed,truth=truth,cache=cache,C0=dict(move=a,result=r,decision=c),B32=bb,reference=refs)
   rr.append(row)
 assert ev.rows==sum(z['C0']['result']['actual_nn']+z['B32']['actual_nn']+sum(x['calls'] for q in z['reference'].values() for x in q.values()) for z in rr)
 print('LATE',seed,len(rr),'NN',ev.rows,flush=True)
 return rr
def main():
 p=setup()
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as e:rr=[r for group in e.map(worker,p['seeds']) for r in group]
 assert len(rr)==24
 stats=collections.Counter();err=collections.defaultdict(list);raw=[]
 for r in rr:
  truth=r['truth'];best=max(truth.values());stats['C0_optimal']+=truth[str(r['C0']['move'])]==best;stats['B32_optimal']+=truth[str(r['B32']['move'])]==best
  stats['C0_bypass']+=r['C0']['decision'] is None
  stats['native_nn']+=r['C0']['result']['actual_nn']+r['B32']['actual_nn']
  for a,q in r['reference'].items():
   for mode,v in q.items():
    stats['reference_nn']+=v['calls'];stats[mode+'_'+v['source']]+=1
    for i,cap in enumerate(p['reference_caps']):
     for k,x in v['values'][i].items():
      err[(mode,cap,k,'all')].append(abs(x-truth[a]))
      if v['source']=='child_search':err[(mode,cap,k,'search_only')].append(abs(x-truth[a]))
 stats['root_seed_cases']=len(rr);stats['unique_boards']=len({r['job']['id'] for r in rr});stats['action_labels']=sum(len(r['truth']) for r in rr)
 out=dict(counts=dict(stats),errors={'/'.join(map(str,k)):dict(n=len(v),mae=sum(v)/len(v),max=max(v)) for k,v in sorted(err.items())},rows=rr,plan=sha(D/'PLAN79.json'),source=sha(D/'late79.py'))
 (D/'LATE79.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('LATE_EXACT',out['counts'],out['errors'],flush=True)
if __name__=='__main__':main()
