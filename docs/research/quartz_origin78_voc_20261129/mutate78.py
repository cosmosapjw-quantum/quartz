"""Replay actual unmodified MathHarness GA, with full prior measured fitness pool."""
from pathlib import Path
import hashlib,json,random
from mathharness_general.search import ga
D=Path(__file__).resolve().parent;rec=json.loads((D/'GA78.json').read_text())
A=[]
for l in (D/'archive.txt').read_text().splitlines():
 i,g,s=l.split();A.append((i,g.split(','),list(map(float,s.split(',')))))
assert len(A)==28 and all(len(x[2])==6 for x in A)
assert hashlib.sha256((D/'archive.txt').read_bytes()).hexdigest()==rec['input_sha256']
assert hashlib.sha256(Path(ga.__file__).read_bytes()).hexdigest()==rec['ga_sha256']
GENES=['GAP','SUSC','JSD','GEOM','PREC','LATE','DUAL','CLIP','SHRINK','PRIOR','FISH','RESID','NOVEL','FOCUS','FRONT','RETAIN','VOTE']
rng=random.Random(rec['seed']);pop=[x[1] for x in A];sc={i:x[2] for i,x in enumerate(A)};ids={tuple(x[1]):x[0] for x in A};seen=set(ids)
seen.update([('GAP','JSD','DUAL','PRIOR','SUSC'),('PREC','SUSC','SHRINK','PRIOR','DUAL')])
children=[]
for low in sorted(A,key=lambda a:(sum(a[2]),a[0]))[:4]:
 for _ in range(1000):
  b=ga._lexicase(pop,sc,rng);g=ga._mutate(ga._cross(low[1],b,rng,7),rng,GENES,7)
  if tuple(g) not in seen and (set(g)&(set(low[1])-{'DUAL'})):
   seen.add(tuple(g));children.append(dict(id='M78_'+str(len(children)),genes=g,parents=[low[0],ids[tuple(b)]],op='cross+mutate'));break
 else:raise ValueError('no child')
assert children==rec['children'];print('GA78 replay PASS',children)
