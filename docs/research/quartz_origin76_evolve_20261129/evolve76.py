"""Quartz adapter using the supplied MathHarness GA primitives without changing them.
Usage: PYTHONPATH=<extracted MathHarness> python evolve76.py initial|next N
Next reads FITNESS<N-1>.json from the same directory, from actual Quartz games.
"""
import json,random,sys,hashlib
from pathlib import Path
from mathharness_general.search import ga
D=Path(__file__).resolve().parent
GENES=['GAP','SUSC','JSD','GEOM','PREC','LATE','DUAL','CLIP','SHRINK','PRIOR','FISH','RESID','NOVEL','FOCUS','FRONT','RETAIN','VOTE']
BASE=[['GAP','DUAL'],['SUSC','DUAL','FISH','RETAIN'],['JSD','DUAL','PRIOR','RESID'],['GEOM','DUAL','FRONT','FOCUS'],['PREC','DUAL','SHRINK','CLIP'],['GAP','DUAL','NOVEL','VOTE'],['LATE','DUAL'],['GAP','DUAL','FOCUS','RETAIN']]
def write(name,x): (D/name).write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def read(name): return json.loads((D/name).read_text())
def key(g):return tuple(g)
def initial():
 rng=random.Random(76100);pop=[];seen=set();lineage=[]
 for g in BASE:
  pop.append(g);seen.add(key(g));lineage.append({'kind':'historical_seed','parent':None})
 while len(pop)<12:
  a=rng.choice(BASE);g=ga._mutate(a,rng,GENES,7)
  if key(g) not in seen:
   pop.append(g);seen.add(key(g));lineage.append({'kind':'mutation','parent':a})
 o=[{'id':f'G0_{i:02d}','genes':g,'lineage':l} for i,(g,l) in enumerate(zip(pop,lineage))];write('POP0.json',o);print(json.dumps(o,separators=(',',':')))
def nextgen(n):
 rng=random.Random(76100+n);archive=[];seen=set();evaluated={}
 for i in range(n):
  p=read(f'POP{i}.json');f=read(f'FITNESS{i}.json');assert set(f)=={x['id'] for x in p}
  for x in p:archive.append(x);seen.add(key(x['genes']));evaluated[x['id']]=f[x['id']]
 pop=[x['genes'] for x in archive];scores={i:evaluated[x['id']]['cases'] for i,x in enumerate(archive)};bykey={key(x['genes']):x['id'] for x in archive};new=[]
 for _ in range(10000):
  if len(new)>=8:break
  a=ga._lexicase(pop,scores,rng)
  if rng.random()<.5:
   b=ga._lexicase(pop,scores,rng);g=ga._cross(a,b,rng,7);l={'kind':'crossover','parents':[bykey[key(a)],bykey[key(b)]]}
  else:g=ga._mutate(a,rng,GENES,7);l={'kind':'mutation','parents':[bykey[key(a)]]}
  if key(g) in seen:continue
  seen.add(key(g));new.append({'id':f'G{n}_{len(new):02d}','genes':g,'lineage':l})
 assert len(new)==8
 write(f'POP{n}.json',new);print(json.dumps(new,separators=(',',':')))
if __name__=='__main__':
 print('ga.py sha256',hashlib.sha256(Path(ga.__file__).read_bytes()).hexdigest(),file=sys.stderr)
 initial() if sys.argv[1]=='initial' else nextgen(int(sys.argv[2]))
