"""Independent exact finite game oracle and bounded interval analogue, not a native 3x3 endpoint."""
import itertools,functools,json,random
from plan75 import T
n=3;k=3;full=(1<<9)-1
W=[sum(1<<(3*r+c) for r,c in q) for q in (
 [(0,i) for i in range(3)],[(1,i) for i in range(3)],[(2,i) for i in range(3)],
 [(i,0) for i in range(3)],[(i,1) for i in range(3)],[(i,2) for i in range(3)],
 [(i,i) for i in range(3)],[(i,2-i) for i in range(3)])]
def won(a):return any(a&m==m for m in W)
def legal(a,b):return [i for i in range(9) if not (a|b)&1<<i]
@functools.lru_cache(None)
def exact(a,b):
 if won(b):return -1
 if a|b==full:return 0
 return max(-exact(b,a|1<<i) for i in legal(a,b))
def interval(a,b,d,limit):
 used=0
 def rec(a,b,d):
  nonlocal used
  if used==limit:return -1,1
  used+=1
  if won(b):return -1,-1
  if a|b==full:return 0,0
  moves=legal(a,b);own=[i for i in moves if won(a|1<<i)];opp=[i for i in moves if won(b|1<<i)]
  if own:return 1,1
  if len(opp)>1:return -1,-1
  if d==0:return -1,1
  cand=opp or moves;z=[]
  for i in cand:
   if used==limit:break
   l,u=rec(b,a|1<<i,d-1);z.append((-u,-l))
   if z[-1][0]==1:break
  z += [(-1,1)]*(len(cand)-len(z))
  return max(l for l,u in z),max(u for l,u in z)
 return rec(a,b,d)
def main():
 seen=set()
 def walk(a,b):
  if (a,b) in seen:return
  seen.add((a,b))
  if won(b) or a|b==full:return
  for i in legal(a,b):walk(b,a|1<<i)
 walk(0,0);checks=0;strict=0;singleton=0;cap1024_unresolved=0
 for a,b in sorted(seen):
  if won(b) or a|b==full:continue
  v=exact(a,b)
  for cap,d in ((1,0),(5,2),(32,3),(1024,9),(1000000,9)):
   l,u=interval(a,b,d,cap);assert l<=v<=u
   if cap==1024:cap1024_unresolved+=l!=u
   if cap==1000000:assert l==u==v
   checks+=1;strict+=(l,u)!=(-1,1);singleton+=l==u
 out=dict(reachable=len(seen),interval_checks=checks,strict=strict,singleton=singleton,oracle_states=exact.cache_info().currsize,cap1024_unresolved=cap1024_unresolved,scope='exhaustive reachable tic-tac-toe states, independent analogue; native exact seven-board checked separately')
 (T/'TINY_ORACLE.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out)
if __name__=='__main__':main()
