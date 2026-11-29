"""Reachable near-full synthetic games, exact independent coordinate minimax.
Tests compiled frontier module, not forced continuation or additional arena games."""
from plan75 import T,D,ROOT,sha
from audit75 import W,win,orient,FULL
from functools import lru_cache
import random,subprocess,json
def legal(a,b):return [i for i in range(49) if not (a|b)&1<<i]
@lru_cache(maxsize=500000)
def exact(a,b):
 if win(b):return -1
 if a|b==FULL:return 0
 return max(-exact(b,a|1<<i) for i in legal(a,b))
def sample():
 rng=random.Random(2026112975);sets=[[],[]]
 for r in range(7):
  for c in range(7):sets[int((r+2*c)%4<2)].append(7*r+c)
 assert sorted(map(len,sets))==[24,25] and not any(win(sum(1<<i for i in v)) for v in sets)
 # Alternate from a color assignment with no winning line in the full board.
 # Each chosen prefix is reachable; order does not matter because all subsets are nonwinning.
 out=[]
 for rem in (6,7,8,9,10):
  for _ in range(12):
   t=rng.randrange(8);flip=rng.randrange(2)
   def tr(m):
    r,c=divmod(m,7)
    if t>=4:c=6-c
    for _ in range(t%4):r,c=c,6-r
    return 7*r+c
   s=[[tr(m) for m in sets[flip]],[tr(m) for m in sets[1-flip]]]
   n=49-rem;na=(n+1)//2;nb=n//2
   a=rng.sample(s[0],na);b=rng.sample(s[1],nb);h=[]
   for i in range(na):
    h.append(a[i])
    if i<nb:h.append(b[i])
   out.append(h)
 return out
def main():
 histories=sample();jobs=[]
 for h in histories:
  a,b=orient(h);assert not win(a) and not win(b)
  jobs.extend((h,a,b,m) for m in legal(a,b))
 inp=''.join(f'{a} {b} {m}\n' for h,a,b,m in jobs)
 r=subprocess.run([str(T/'frontier_oracle75')],input=inp,text=True,capture_output=True,check=True,timeout=120)
 zz=list(map(json.loads,r.stdout.splitlines()));assert len(zz)==len(jobs)
 n=0;solved=0;replies=0;resolved=0;internal=0;singleton=0;rows=[]
 for (h,a,b,m),z in zip(jobs,zz):
  a1=a|1<<m;v=-exact(b,a1)
  assert z['bound'][0]<=v<=z['bound'][1]
  solved+=z['bound'][0]==z['bound'][1];n+=1
  if win(a1) or a1|b==FULL:assert not z['replies']
  else:
   assert set(x[0] for x in z['replies'])==set(legal(a1,b))
   for rr,l,u in z['replies']:
    x=exact(a1,b|1<<rr);assert l<=x<=u;replies+=1;resolved+=l==u
  assert z['nodes']==len(z['trace'])<=192
  for phase,path,depth,kind,bd in z['trace']:
   x,y=b,a1
   for q in path:x,y=y,x|1<<q
   # after candidate the first actor is the opponent; after first reply root side.
   val=exact(x,y);assert bd[0]<=val<=bd[1],(h,m,path,bd,val)
   internal+=1;singleton+=bd[0]==bd[1]
  rows.append(dict(history=h,target=m,exact=v,bound=z['bound'],nodes=z['nodes'],replies=len(z['replies'])))
  exact.cache_clear()
 out=dict(states=len(histories),root_actions=n,root_singletons=solved,reply_checks=replies,reply_singletons=resolved,trace_checks=internal,trace_singletons=singleton,source_sha256=sha(ROOT/'src/mcts_server/frontier75.rs'),standalone_binary_sha256=sha(T/'frontier_oracle75'),rows=rows,scope='constructed reachable late 7x7 games, not independent arena roots; exact exhaustive coordinate minimax compared with compiled same frontier module')
 (T/'LATE_ORACLE.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print({k:v for k,v in out.items() if k!='rows'})
if __name__=='__main__':main()
