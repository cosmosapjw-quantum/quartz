"""Sandbox replay with original user archive, not a replacement GA."""
import json,random,hashlib
from pathlib import Path
from mathharness_general.search import ga
D=Path(__file__).resolve().parent
rec=json.loads((D/'GA79.json').read_text());rows=json.loads((D/'GA_INPUT79.json').read_text())
inp=json.dumps(rows,separators=(',',':')).encode();assert hashlib.sha256(inp).hexdigest()==rec['input_sha256']
assert hashlib.sha256(Path(ga.__file__).read_bytes()).hexdigest()==rec['ga_sha256']
rng=random.Random(rec['seed']);pop=[r[1] for r in rows];scores={i:r[2] for i,r in enumerate(rows)};ids={tuple(r[1]):r[0] for r in rows};seen=set(ids)
pool=['GAP','SUSC','JSD','GEOM','PREC','LATE','DUAL','CLIP','SHRINK','PRIOR','FISH','RESID','NOVEL','FOCUS','FRONT','RETAIN','VOTE'];children=[]
for low in sorted(rows,key=lambda r:(sum(r[2]),r[0]))[:6]:
 for _ in range(2000):
  partner=ga._lexicase(pop,scores,rng);g=ga._mutate(ga._cross(low[1],partner,rng,7),rng,pool,7)
  if tuple(g) not in seen and set(g)&(set(low[1])-{'DUAL'}):
   seen.add(tuple(g));children.append(dict(id=f'M79_{len(children)}',parents=[low[0],ids[tuple(partner)]],genes=g));break
 else:raise RuntimeError(low[0])
assert children==rec['children'];print('GA replay',children)
